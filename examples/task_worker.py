"""Worker for one private, pre-staged task list. Embedded by run_tasks.py."""

import base64
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

if __name__ != "__main__":  # run_tasks embeds this helper in the standalone worker.
    from task_publish import publish, work_branch

REPOSITORY = "https://github.com/TakashiSasaki/kaggle-mcp-proxy.git"
# Only execute tests from this reviewed public revision.
BASE = "3e17177e4fccb4772ffb34d4d1fa4cda49350084"


def stamp():
    return time.strftime("%FT%TZ", time.gmtime())


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def unique_fields(pairs):
    row = dict(pairs)
    check(len(row) == len(pairs), "Duplicate JSON field")
    return row


def read_tasks(inputs, expected):
    files = {}
    check(1 <= len(expected) <= 32 and "tasks.jsonl" in expected, "File count or missing task list")
    for name, meta in expected.items():
        check(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}", name), "Flat input names only")
        path = inputs / name
        check(not path.is_symlink() and path.is_file() and 0 < path.stat().st_size == meta["size"] <= 65536,
              "Input size")
        data = path.read_bytes()
        check(sha(data) == meta["sha256"], "Changed input")
        files[name] = data
    tasks = []
    for line in files.pop("tasks.jsonl").decode("utf-8").splitlines():
        row = json.loads(line, object_pairs_hook=unique_fields)
        check(isinstance(row, dict) and set(row) == {"id", "source", "prompt"} and isinstance(row["id"], str) and
              re.fullmatch("[a-z0-9][a-z0-9-]{0,31}", row["id"]) and isinstance(row["prompt"], str)
              and row["prompt"].strip(), "Task format")
        check(row["id"] not in {x[0] for x in tasks}, "Duplicate task ID")
        check(row["id"] != "live" and isinstance(row["source"], str) and row["source"] in files, "Task source")
        raw = files[row["source"]]
        content = json.dumps(list(raw)) if row["source"].endswith(".bin") else raw.decode("utf-8")
        text = row["prompt"] + "\n\nInput data:\n" + content
        check(len(text.encode()) <= 2048, "Task too long")
        tasks.append((row["id"], text))
    check(1 <= len(tasks) <= 12, "Task count")
    return tasks


def inputs_for_run(cfg, report):
    base = Path("/kaggle/input")
    root = base / "datasets" / cfg["dataset"]
    if not (root / "tasks.jsonl").exists():
        manifest, = base.rglob("tasks.jsonl")
        root = manifest.parent
    tasks = read_tasks(root, cfg["files"])
    report.update(dataset=cfg["dataset"], mount=str(root), verified_inputs=cfg["files"])
    if cfg["note_digest"] is None:
        return tasks
    name = cfg["run_id"] + ".txt"
    note = Path.cwd() / name
    if not note.is_file():
        note = Path("/kaggle/working") / name
    report["live_input_verified"] = False
    if note.is_file() and note.stat().st_size <= 2048 and not note.is_symlink():
        raw = note.read_bytes()
        check(sha(raw) == cfg["note_digest"], "Changed session note")
        report["live_input_verified"] = True
        tasks.append(("live", cfg["note_instruction"] + raw.decode()))
    check(report["live_input_verified"], "Missing session input")
    return tasks


def qwen(tasks, module, report):
    import torch
    import transformers

    root = Path("/kaggle/input/models") / module["SOURCE"]
    if not root.is_dir():
        file, = Path("/kaggle/input").rglob("tokenizer_config.json")
        root = file.parent
    module["verify_model"](report, root, module["COMMON"] | module["FILES"]["0.6B"])
    torch.set_num_threads(4)
    tokenizer = transformers.AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        root, local_files_only=True, use_safetensors=True, trust_remote_code=False, dtype=torch.float32
    ).eval().to("cpu")
    check(all(p.device.type == "cpu" for p in model.parameters()), "CPU placement")
    report.update(device="cpu", transformers=transformers.__version__, torch=torch.__version__,
                  dtype="float32", model_loads=1, results=[])
    for i, (_, text) in enumerate(tasks, 1):
        print("Generating", i, flush=True)
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False)
        tokens = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        start = time.monotonic()
        with torch.inference_mode():
            output = model.generate(**tokens, do_sample=False, num_beams=1, max_new_tokens=32)
        check(output.device.type == "cpu", "CPU output")
        new = output[0, tokens.input_ids.shape[1]:].tolist()
        answer = tokenizer.decode(new, skip_special_tokens=True).strip()
        report["results"].append(dict(answer=answer, tokens=len(new),
                                      finish="length" if len(new) == 32 else "stop",
                                      seconds=round(time.monotonic() - start, 4)))
    report["generation_completed"] = True


def infer(tasks, cfg, report):
    # This is the reviewed local example source bundled by run_tasks.py.
    # Dataset content and model answers are never Python or shell commands.
    module = {"__name__": "model_example"}
    exec(cfg["model_code"], module)
    report["cpu_profile"] = module["cpu_profile"]()
    if cfg["engine"] == "qwen-cpu":
        qwen(tasks, module, report)
    else:
        module["CASES"] = [(text, set(cfg["expected"].get(key, []))) for key, text in tasks]
        module["run"](report)
        report["model_loads"] = 1
    rows = report["results"]
    check(len(rows) == len(tasks), "Missing outputs")
    for row, (key, _) in zip(rows, tasks):
        row.pop("question", None)
        row["id"] = key
        accepted = cfg["expected"].get(key)
        row["passed"] = None if not accepted else (
            row["finish"] == "stop" and row["answer"].strip().rstrip("。.").casefold()
            in {s.casefold() for s in accepted})
    report["tasks_graded"] = sum(row["passed"] is not None for row in rows)
    report["tasks_correct"] = sum(row["passed"] is True for row in rows)
    report["answers_correct"] = None
    if report["tasks_correct"] < report["tasks_graded"]:
        report["answers_correct"] = False
    elif report["tasks_graded"] == len(rows):
        report["answers_correct"] = True
    report["tasks_completed"] = len(rows)


def git_work(cfg, report, parent):
    info = report["git"] = dict(base=BASE, repository=REPOSITORY, stage="clone")
    author = cfg["author"]
    env = dict(PATH=os.environ["PATH"], HOME=str(parent), LANG="C.UTF-8",
               GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_TERMINAL_PROMPT="0",
               GIT_AUTHOR_NAME=author[0], GIT_AUTHOR_EMAIL=author[1],
               GIT_COMMITTER_NAME=author[0], GIT_COMMITTER_EMAIL=author[1])
    repo = parent / "repo"

    def run(*args, cwd=repo):
        res = subprocess.run(args, env=env, cwd=cwd, capture_output=True, text=True,
                             timeout=90, stdin=subprocess.DEVNULL)
        if res.returncode:
            info["exit_code"] = res.returncode
            text = res.stderr.lower()
            info["diagnostic"] = next((label for label in [
                "could not resolve host", "failed to connect", "certificate", "403", "404",
                "repository not found", "rpc failed", "shallow", "permission denied"
            ] if label in text), "other")
            raise RuntimeError("Git exercise failed")
        return res.stdout.strip()

    info["version"] = run("git", "--version", cwd=parent)
    run("git", "clone", "--no-checkout", "--no-tags", "--single-branch", "--branch", "main",
        REPOSITORY, "repo", cwd=parent)
    info["stage"] = "checkout"
    mode = cfg.get("submission", "bundle")
    run("git", "checkout", "-b", work_branch(cfg["run_id"]), BASE)
    check(run("git", "rev-parse", "HEAD") == BASE, "Wrong base")
    info["stage"] = "write"
    # The local commit contains only counts and input digests, no answers,
    # raw task text, credentials, account paths or notebook references.
    summary = dict(completed=report.get("tasks_completed", 0), graded=report.get("answers_correct"),
                   inputs={k: v["sha256"] for k, v in cfg["files"].items()})
    payload = (json.dumps(summary, sort_keys=True, indent=2) + "\n").encode()
    name = "kaggle-task-summary.json"
    with (repo / name).open("xb") as f:
        f.write(payload)
    info["stage"] = "test"
    run(sys.executable, "-I", "-B", "-m", "unittest", "discover", "-s", "examples", "-p", "test_glimmer_cpu.py")
    check(json.loads((repo / name).read_bytes()) == summary, "Output changed")
    info["tests_passed"] = True
    info["stage"] = "commit"
    run("git", "add", "--", name)
    paths = [name]
    if mode == "rehearse":
        # Exercise a payload much larger than the JSON report limit, offline.
        paths.append("transport-test.bin")
        with (repo / paths[-1]).open("xb") as f:
            f.write(os.urandom(2 * 1024 * 1024))
        run("git", "add", "--", paths[-1])
    run("git", "diff", "--cached", "--check")
    run("git", "commit", "--no-gpg-sign", "-m", "Record the private Kaggle task exercise")
    check(run("git", "rev-parse", "HEAD^") == BASE and
          run("git", "diff", "--name-only", BASE, "HEAD").splitlines() == paths and
          not run("git", "status", "--porcelain"), "Unexpected commit contents")
    info.update(head=run("git", "rev-parse", "HEAD"), file=name, file_sha256=sha(payload),
                stage="bundle")
    if mode != "bundle":
        publish(repo, parent, env, info, cfg["run_id"], mode)
        return
    bundle = parent / "change.bundle"
    run("git", "bundle", "create", str(bundle), "HEAD", "^" + BASE)
    run("git", "bundle", "verify", str(bundle))
    check(bundle.stat().st_size <= 16384, "Bundle too large")
    data = bundle.read_bytes()
    info.update(stage="done", bundle_sha256=sha(data), bundle_b64=base64.b64encode(data).decode())


def main(cfg):
    report = dict(run_id=cfg["run_id"], engine=cfg["engine"], started=stamp(), success=False,
                  generation_completed=False, stage="inputs")
    try:
        tasks = inputs_for_run(cfg, report)
        report["stage"] = "model"
        infer(tasks, cfg, report)
        report["stage"] = "done"
    except Exception as exc:
        report["error_type"] = type(exc).__name__
    if cfg.get("submission") in ("branch", "draft-pr") and not (
            report["stage"] == "done" and report["generation_completed"] and
            (cfg["note_digest"] is None or report.get("live_input_verified"))):
        report["git"] = dict(stage="blocked_incomplete_workflow")
    elif cfg.get("author"):
        try:
            with tempfile.TemporaryDirectory() as folder:
                git_work(cfg, report, Path(folder))
        except Exception as exc:
            report["git_error_type"] = type(exc).__name__
    report["workflow_completed"] = (report["stage"] == "done" and report["generation_completed"]
                                    and (cfg["note_digest"] is None or report.get("live_input_verified") is True) and
                                    (not cfg.get("author") or report.get("git", {}).get("stage") == "done"))
    report["success"] = report["workflow_completed"] and report.get("answers_correct") is not False
    report["finished"] = stamp()
    raw = (json.dumps(report, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n").encode()
    Path("/kaggle/working/result.json").write_bytes(raw)
    print("RESULT", cfg["run_id"], report["success"], sha(raw), len(raw), flush=True)

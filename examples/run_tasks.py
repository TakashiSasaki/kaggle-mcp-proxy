# /// script
# requires-python = ">=3.11"
# dependencies = ["requests==2.34.2", "websocket-client==1.9.2"]
# ///
"""Process a private Kaggle Dataset of short tasks with one interactive model load."""

import argparse
import base64
import json
import os
import re
import subprocess
from pathlib import Path

import run_interactive as live
import task_worker

HERE = Path(__file__).resolve().parent
DEMO = HERE / "task_inputs"
KEY = {"extract": ["14:30"], "lookup": ["Q42"], "sum": ["31"], "classify": ["refund"],
       "translate": ["Osaka"], "binary": ["255"]}
NOTE = "session code = K9Z7"
DEMO_SHA = "4904eb8d9a5b4e4067e38a45630f353086f1fe2d07f830cd783f6efb41f8a23f"


def manifest(folder):
    expected = {}
    for p in sorted(folder.iterdir()):
        if p.name == "dataset-metadata.json":
            continue
        live.require(p.is_file() and not p.is_symlink() and 0 < p.stat().st_size <= 65536)
        raw = p.read_bytes()
        expected[p.name] = dict(size=len(raw), sha256=task_worker.sha(raw))
    return expected


def git_identity():
    def field(key):
        result = subprocess.run(["git", "config", "--get", key], capture_output=True, text=True,
                                cwd=HERE, check=True).stdout.strip()
        live.require(result and not re.search(r"[\r\n<>]", result))
        return result
    return [field("user.name"), field("user.email")]


def prepare_tasks(engine, notebook, dataset, run_id, folder, expected, author=None, submission="bundle",
                  live_prompt=None, demo_note=True, withhold_key=False):
    live.require(submission in ("bundle", "rehearse", "branch", "draft-pr"))
    live.require(submission == "bundle" or author)
    live.require(not withhold_key or (not expected and submission in ("bundle", "rehearse")))
    if submission in ("branch", "draft-pr"):
        live.require(live_prompt is None)
        # Only these synthetic file names and digests may be published by this example.
        live.require(folder.resolve() == DEMO.resolve() and expected == KEY)
    live.require(re.fullmatch(r"[\w-]+/[\w-]+", dataset, re.ASCII))
    owner = dataset.split("/")[0]
    live.require(notebook is None or owner == notebook.split("/")[0])
    live.require(engine in ("glimmer-t4", "qwen-cpu"))
    workload = "glimmer-t4" if engine == "glimmer-t4" else "qwen-0.6b"
    if notebook is None:
        live.require(not author)
        job, create = live.prepare(workload, owner, run_id), {}
    else:
        job, create = live.plan(workload, notebook, run_id)
    if engine == "qwen-cpu":
        job.update(machine_shape="None", timeout_seconds=900)
        create.pop("machineShapeNullable", None)
    job.update(dataset_sources=[dataset], enable_internet=bool(author or engine == "glimmer-t4"))
    files = manifest(folder)
    if submission in ("branch", "draft-pr"):
        live.require(task_worker.sha(json.dumps(files, sort_keys=True).encode()) == DEMO_SHA)
    if notebook is None:
        live.require(live_prompt is None)
    note = live_prompt if live_prompt is not None else (NOTE if notebook and demo_note else None)
    instruction = "Return only the short code after the equals sign.\n" if live_prompt is None else ""
    if notebook:
        job["expected_files"] = files
        if note is not None:
            live.require(note.strip() and len((instruction + note).encode()) <= 2048)
            job["session_note"] = note
        create.update(enableInternetNullable=job["enable_internet"])
    tasks = task_worker.read_tasks(folder, files)
    keys = {key for key, _ in tasks}
    live.require(isinstance(expected, dict))
    if live_prompt is not None:
        live.require(not expected or set(expected) in (keys, keys | {"live"}))
    else:
        live.require(not expected or set(expected) == keys)
    live.require(all(isinstance(answers, list) and answers and all(isinstance(x, str) and x for x in answers)
                     for answers in expected.values()))
    cfg = dict(run_id=run_id, dataset=dataset, engine=engine, files=files, model_code=job["code"],
               note_digest=task_worker.sha(note.encode()) if note is not None else None,
               note_instruction=instruction,
               expected={**expected, "live": ["K9Z7"]} if note and live_prompt is None and not withhold_key else expected,
               author=author, submission=submission)
    worker = (HERE / "task_worker.py").read_text(encoding="utf-8")
    helpers = (HERE / "task_publish.py").read_text(encoding="utf-8") if author else ""
    source = helpers + "\n" + worker + "\nmain(" + repr(cfg) + ")\n"
    compile(source, "tasks.py", "exec")
    job["code"] = source
    return job, create


def recover_bundle(folder):
    report = json.loads((folder / "result.json").read_text())
    git = report.get("git", {})
    if git.get("stage") == "done" and "bundle_sha256" in git:
        raw = base64.b64decode(git["bundle_b64"], validate=True)
        live.require(len(raw) <= 16384 and task_worker.sha(raw) == git["bundle_sha256"])
        with (folder / "change.bundle").open("xb") as f:
            f.write(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=["qwen-cpu", "glimmer-t4"])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--notebook", help="Private staged interactive owner/slug")
    mode.add_argument("--prepare-batch", action="store_true",
                      help="Write local_batch_submit arguments to --output without any network calls")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--startup-seconds", type=int, default=600)
    parser.add_argument("--inputs", type=Path, default=DEMO)
    note = parser.add_mutually_exclusive_group()
    note.add_argument("--live-file", type=Path, help="Extra non-secret UTF-8 task up to 2048 bytes for this "
                      "interactive session only. Use id live in the key.")
    note.add_argument("--no-note", action="store_true", help="Skip the built-in session input probe")
    grading = parser.add_mutually_exclusive_group()
    grading.add_argument("--key", type=Path, help="JSON map of task IDs to accepted answers, sent to the worker for grading")
    grading.add_argument("--withhold-key", action="store_true",
                         help="Send no task answer key, including for the sample and live probe. "
                              "Use score_tasks.py on the host after the run.")
    parser.add_argument("--git-demo", action="store_true", help="Send configured Git name and email to the worker, "
                        "clone the public example, test and commit locally. Defaults to a private bundle.")
    parser.add_argument("--submit", default="bundle", choices=["bundle", "rehearse", "branch", "draft-pr"],
                        help="Requires --git-demo. rehearse pushes 2 MiB to a disposable local bare repo. "
                             "branch and draft-pr publish the built-in synthetic summary on GitHub using "
                             "the worker's KAGGLE_MCP_GITHUB secret. The latter opens a draft PR.")
    args = parser.parse_args()
    if args.prepare_batch and args.live_file:
        parser.error("--live-file needs an interactive notebook")
    if args.live_file and args.submit in ("branch", "draft-pr"):
        parser.error("Only the built-in public fixture can be submitted in this example")
    if args.withhold_key and args.submit in ("branch", "draft-pr"):
        parser.error("Publishing the example requires its built-in grading key")
    if args.prepare_batch and args.git_demo:
        parser.error("Git publication is limited to interactive sessions in this example")
    if args.submit != "bundle" and not args.git_demo:
        parser.error("--submit requires --git-demo")
    os.umask(0o077)
    live_prompt = None
    if args.live_file:
        live.require(not args.live_file.is_symlink() and args.live_file.is_file()
                     and args.live_file.stat().st_size <= 2048)
        live_prompt = args.live_file.read_bytes().decode("utf-8")
    key = KEY if args.inputs == DEMO and not args.withhold_key else {}
    if args.key:
        if args.key.resolve().is_relative_to(args.inputs.resolve()):
            parser.error("Keep the answer key outside the dataset input folder")
        key = json.loads(args.key.read_text(), object_pairs_hook=task_worker.unique_fields)
    job, create = prepare_tasks(args.engine, args.notebook, args.dataset, args.run_id, args.inputs,
                                key, git_identity() if args.git_demo else None, args.submit,
                                live_prompt, demo_note=not args.no_note and args.inputs == DEMO,
                                withhold_key=args.withhold_key)
    if args.prepare_batch:
        live.save(job, args.output)
        return 0
    code = live.run_prepared(job, create, args.output, args.startup_seconds)
    folder = args.output / args.run_id
    if (folder / "result.json").exists():
        recover_bundle(folder)
    return code


if __name__ == "__main__":
    raise SystemExit(main())

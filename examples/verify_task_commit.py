"""Inspect a task commit in a disposable Git object store without checking it out."""

import argparse
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

import run_tasks
import task_worker
from prepare_request import save
from run_interactive import require


def git(repo, *args, env=None, data=None):
    return subprocess.run(["git", "-c", "core.hooksPath=/dev/null", "-c", "transfer.fsckObjects=true", *args],
                          cwd=repo, env=env, input=data, check=True, capture_output=True, timeout=60).stdout


def verify(folder, inputs, repo):
    raw = (folder / "result.json").read_bytes()
    report = json.loads(raw)
    receipt, = [e for e in map(json.loads, (folder / "events.jsonl").read_text().splitlines())
                if e["stage"] == "result"]
    require(task_worker.sha(raw) == receipt["sha256"] and receipt["size"] == len(raw)
            and report["success"] is receipt["success"] and report["run_id"] == folder.name)
    files = run_tasks.manifest(inputs)
    require(files == report["verified_inputs"])
    info = report["git"]
    head, base = info["head"], task_worker.BASE
    require(info["stage"] == "done" and info["tests_passed"] is True and re.fullmatch("[0-9a-f]{40}", head)
            and info["base"] == base and info["repository"] == task_worker.REPOSITORY)
    env = dict(PATH=os.environ["PATH"], HOME=str(repo.parent), LANG="C.UTF-8",
               GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_TERMINAL_PROMPT="0")
    objects = git(run_tasks.HERE, "rev-parse", "--path-format=absolute", "--git-path", "objects", env=env)
    git(repo.parent, "init", "--bare", "--template=", "--initial-branch=main", str(repo), env=env)
    env["GIT_ALTERNATE_OBJECT_DIRECTORIES"] = os.fsdecode(objects.strip())

    def inspect(*args):
        return git(repo, *args, env=env)

    bundle = folder / "change.bundle"
    require(not bundle.is_symlink() and bundle.stat().st_size <= 16384
            and task_worker.sha(bundle.read_bytes()) == info["bundle_sha256"])
    inspect("bundle", "verify", str(bundle))
    require(inspect("bundle", "list-heads", str(bundle)).splitlines() == [(head + " HEAD").encode()])
    inspect("bundle", "unbundle", str(bundle))
    author, email = run_tasks.git_identity()
    meta = inspect("show", "-s", "--format=%H%n%P%n%an%n%ae%n%cn%n%ce%n%B", head).decode().strip()
    require(meta.splitlines() == [head, base, author, email, author, email, "Record the private Kaggle task exercise"])
    name = "kaggle-task-summary.json"
    require(info["file"] == name and inspect("diff", "--name-status", "--no-renames", base, head)
            == ("A\t" + name + "\n").encode())
    require(inspect("ls-tree", head, "--", name).startswith(b"100644 blob "))
    payload = inspect("cat-file", "blob", head + ":" + name)
    expected = dict(completed=report["tasks_completed"], graded=report["answers_correct"],
                    inputs={k: v["sha256"] for k, v in files.items()})
    require(task_worker.sha(payload) == info["file_sha256"] and
            payload == (json.dumps(expected, indent=2, sort_keys=True) + "\n").encode())
    return dict(base=base, head=head, file=name, file_sha256=info["file_sha256"],
                verified_identity=True, result_sha256=receipt["sha256"], completed=expected["completed"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Private run directory in the same checkout as the pinned base")
    parser.add_argument("--inputs", type=Path, default=run_tasks.DEMO)
    parser.add_argument("--output", type=Path, help="New file for the verification receipt")
    args = parser.parse_args()
    os.umask(0o077)
    with tempfile.TemporaryDirectory() as temp:
        receipt = verify(args.folder.resolve(), args.inputs, Path(temp) / "audit.git")
    if args.output:
        save(receipt, args.output)
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()

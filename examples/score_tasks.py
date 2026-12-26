"""Regrade a completed run_tasks.py experiment offline. Never execute a saved script."""

import argparse
import json
import os
from pathlib import Path

from prepare_request import save
from run_interactive import LIMIT, require
from run_tasks import DEMO, DEMO_SHA, KEY, NOTE, manifest
from task_worker import read_tasks, sha, unique_fields


def parse(raw):
    return json.loads(raw, object_pairs_hook=unique_fields)


def interactive(folder):
    job = parse((folder / "request.json").read_bytes())
    require(job["run_id"] == folder.name)
    events = [parse(line) for line in (folder / "events.jsonl").read_bytes().splitlines()]

    def one(stage):
        match, = [e for e in events if e["stage"] == stage]
        return match

    require(one("creating_session")["source_sha256"] == sha(job["code"].encode()))
    receipt = one("result")
    raw = (folder / "result.json").read_bytes()
    require(len(raw) == receipt["size"] <= LIMIT and sha(raw) == receipt["sha256"])
    report = parse(raw)
    require(report["success"] is receipt["success"])
    if "session_note" in job:
        upload = one("note_upload")
        note = job["session_note"].encode()
        require(upload["http"] == 201 and upload["bytes"] == len(note) and upload["sha256"] == sha(note))
        require(report["live_input_verified"] is True)
    require(one("kernel_delete")["http"] == 204)
    one("cancel_accepted")
    return job, report, sha(raw)


def batch(request, history):
    job = parse(request.read_bytes())
    row = None
    with history.open("rb") as source:
        for line in source:
            sample = parse(line)
            if sample["run_id"] == job["run_id"]:
                row = sample
    require(row is not None and type(row["exit_code"]) is int and row["exit_code"] in (0, 1))
    rec, obs, detail = row["receipt"], row["observation"], row["detail"]
    require(rec["run_id"] == job["run_id"] == detail["run_id"] and rec["state"] == "submitted")
    require(sha(job["code"].encode()) == row["source_sha256"] == rec["source_sha256"])
    require(detail["source_sha256_checked"] is True and detail["metadata_verified"] is True)
    require(obs["kernel"] == detail["kernel"] == f"{rec['notebook']}/{rec['version_number']}")
    require(obs["scheduler_status"] == detail["scheduler_status"] == "COMPLETE" and obs["terminal"] is True)
    require(all(obs[field] is True for field in ("metadata_verified", "inputs_match", "settings_match", "source_match")))
    require(detail["digest_source"] == "log")
    report = detail["untrusted_report"]
    # Reconstruct only the exact result serialization used by task_worker.py.
    raw = (json.dumps(report, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n").encode()
    require(len(raw) <= LIMIT and sha(raw) == detail["sha256"])
    require(report["success"] is detail["report_success"] and report["success"] is (row["exit_code"] == 0))
    return job, report, sha(raw)


def score(record, inputs, key=None):
    job, report, digest = record
    require(report["run_id"] == job["run_id"] and [report["dataset"]] == job["dataset_sources"])
    require(report["workflow_completed"] is True and report["generation_completed"] is True)
    require(type(report["success"]) is bool and type(report["model_loads"]) is int and report["model_loads"] == 1)
    files = manifest(inputs)
    require(report["verified_inputs"] == files == job.get("expected_files", files))
    ids = [item[0] for item in read_tasks(inputs, files)]
    if "session_note" in job:
        ids.append("live")
    rows = report["results"]
    require(ids == [row["id"] for row in rows] and type(report["tasks_completed"]) is int
            and report["tasks_completed"] == len(ids))
    if key is None:
        require(sha(json.dumps(files, sort_keys=True).encode()) == DEMO_SHA)
        answers = dict(KEY)
    else:
        require(not key.resolve().is_relative_to(inputs.resolve()))
        answers = parse(key.read_bytes())
    require(isinstance(answers, dict))
    if job.get("session_note") == NOTE and "live" not in answers:
        answers["live"] = ["K9Z7"]
    require(set(answers) == set(ids))
    outcomes = []
    for row in rows:
        choices = answers[row["id"]]
        require(isinstance(choices, list) and choices and all(isinstance(x, str) and x.strip() for x in choices))
        require(isinstance(row["answer"], str) and isinstance(row["finish"], str))
        require(row["passed"] is None or type(row["passed"]) is bool)
        normalized = row["answer"].strip().rstrip("。.").casefold()
        correct = row["finish"] == "stop" and normalized in {s.casefold() for s in choices}
        outcomes.append(dict(id=row["id"], passed=correct, worker_passed=row["passed"],
                             reason="non_stop" if row["finish"] != "stop" else ("match" if correct else "mismatch")))
    graded = sum(x["worker_passed"] is not None for x in outcomes)
    passed = sum(x["worker_passed"] is True for x in outcomes)
    for field, count in (("tasks_graded", graded), ("tasks_correct", passed)):
        if field in report:
            require(type(report[field]) is int and report[field] == count)
    worker_verdict = False if passed < graded else (True if graded == len(ids) else None)
    require(report["answers_correct"] is worker_verdict and report["success"] is (worker_verdict is not False))
    correct = sum(x["passed"] for x in outcomes)
    return dict(result_sha256=digest, source_sha256=sha(job["code"].encode()), completed=len(ids),
                worker_graded=graded, worker_correct=passed, worker_success=report["success"],
                worker_disagreements=sum(x["worker_passed"] is not None and x["worker_passed"] != x["passed"]
                                         for x in outcomes),
                key_sha256=sha(json.dumps(answers, sort_keys=True).encode()),
                host_correct=correct, host_passed=correct == len(ids), tasks=outcomes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--interactive", type=Path, help="Private directory containing request, events and result")
    mode.add_argument("--batch", type=Path, help="Private batch request saved before submission")
    parser.add_argument("--history", type=Path, help="record_runs.py JSONL for --batch")
    parser.add_argument("--inputs", type=Path, default=DEMO)
    parser.add_argument("--key", type=Path, help="Full host answer key outside the dataset, defaults to sample key")
    parser.add_argument("--output", type=Path, required=True, help="New private JSON file with per-task grades")
    args = parser.parse_args()
    if bool(args.batch) != bool(args.history):
        parser.error("Use --history only together with --batch")
    os.umask(0o077)
    try:
        record = interactive(args.interactive) if args.interactive else batch(args.batch, args.history)
        result = score(record, args.inputs, args.key)
        save(result, args.output)
    except (OSError, KeyError, TypeError, ValueError, RecursionError):
        print("Inconclusive. Check private receipts, cleanup, input hashes, task IDs, grading key and output path.")
        return 2
    print(json.dumps({k: result[k] for k in ("completed", "worker_graded", "worker_disagreements", "host_correct")}))
    return 0 if result["host_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

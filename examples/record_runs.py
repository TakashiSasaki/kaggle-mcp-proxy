"""Read private example requests, append scheduler observations and retain final reports."""

import argparse
import asyncio
import hashlib
import http.client
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import check_run


async def call(name, **arguments):
    if name not in {"local_batch_lookup", "local_kernel_status", "local_kernel_logs", "local_kernel_result"}:
        raise check_run.Inconclusive("Unexpected tool")
    payload = dict(jsonrpc="2.0", id=1, method="tools/call",
                   params=dict(name=name, arguments=arguments))
    client = http.client.HTTPConnection("127.0.0.1", 8791, timeout=90)
    try:
        client.request("POST", "/mcp", json.dumps(payload), {
            "Content-Type": "application/json", "Accept": "application/json, text/event-stream"})
        response = client.getresponse()
        data = json.load(response)["result"]
        if data.get("isError"):
            raise check_run.Inconclusive(name + " failed")
        return data["structuredContent"]
    finally:
        client.close()


async def observe(request, read=call):
    run_id = request["run_id"]
    expected = hashlib.sha256(request["code"].encode()).hexdigest()
    record = dict(run_id=run_id, observed_at=datetime.now(timezone.utc).isoformat(),
                  source_sha256=expected)

    async def capture(name, **args):
        result = await read(name, **args)
        if name == "local_batch_lookup":
            record["receipt"] = result["receipt"]
            record["observation"] = result["observation"]
        return result

    try:
        code, detail = await check_run.inspect(capture, run_id, source_sha256=expected, show_report=True)
        record.update(exit_code=code, detail=detail)
    except Exception as exc:
        # Never include a transport exception, signed URL or raw log.
        record.update(exit_code=2, error_type=type(exc).__name__)
    return record


async def poll(request, checkpoints, read=call):
    """Use a verified in-memory version only while the exact job stays queued."""
    rid = request["run_id"]
    digest = hashlib.sha256(request["code"].encode()).hexdigest()
    previous = checkpoints.pop(rid, None)
    if previous and previous["source_sha256"] == digest:
        kernel = previous["kernel"]
        try:
            status = await read("local_kernel_status", kernel=kernel)
        except Exception as exc:
            # No transport details or cached proof. The next check starts from the receipt.
            return dict(run_id=rid, observed_at=datetime.now(timezone.utc).isoformat(),
                        source_sha256=digest, exit_code=2, error_type=type(exc).__name__)
        if (isinstance(status, dict) and status.get("kernel") == kernel and
                status.get("scheduler_status") == "QUEUED" and status.get("terminal") is False):
            now = datetime.now(timezone.utc)
            obs = dict(kernel=kernel, scheduler_status="QUEUED", terminal=False, metadata_verified=None)
            detail = dict(**obs, run_id=rid, last_metadata_check_at=previous["verified_at"],
                          timing=check_run.timing("QUEUED", now, previous["acknowledged_at"], "receipt"))
            checkpoints[rid] = previous
            return dict(run_id=rid, observed_at=now.isoformat(), source_sha256=digest, exit_code=3,
                        status_only=True, observation=obs, detail=detail)

    # Recheck the submission, source, settings and inputs on every transition.
    # A status-only read can never produce a terminal verdict or select an output.
    row = await observe(request, read)
    obs, rec = row.get("observation", {}), row.get("receipt", {})
    if (row["exit_code"] == 3 and rec.get("state") == "submitted" and obs.get("scheduler_status") == "QUEUED"
            and obs.get("terminal") is False and row["detail"].get("metadata_verified") is True
            and obs.get("inputs_match") is True and rec.get("version_number") is not None):
        checkpoints[rid] = dict(kernel=obs["kernel"], source_sha256=digest, acknowledged_at=rec.get("updated_at"),
                                verified_at=row["detail"]["timing"]["observed_at"])
    return row


def save(path, record):
    line = json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
    with open(path, "a", encoding="utf-8", opener=lambda p, f: os.open(p, f, 0o600)) as out:
        out.write(line)
        out.flush()
        os.fsync(out.fileno())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("requests", nargs="+", type=Path)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--interval", type=int, default=120)
    parser.add_argument("--watch-seconds", type=int, default=0)
    parser.add_argument("--queue-status-only", action="store_true",
                        help="After full verification, poll only the exact version while QUEUED. "
                             "Check the full receipt again on changes and before reading outputs.")
    args = parser.parse_args()
    if args.interval < 15 or args.watch_seconds < 0:
        parser.error("Use interval >= 15 and watch-seconds >= 0")
    pending = [json.loads(p.read_text()) for p in args.requests]
    deadline = time.monotonic() + args.watch_seconds
    codes, checkpoints = {}, {}
    while pending:
        for request in pending.copy():
            row = asyncio.run(poll(request, checkpoints) if args.queue_status_only else observe(request))
            save(args.history, row)
            code = row["exit_code"]
            codes[row["run_id"]] = code
            print(row["observed_at"], row["run_id"], row.get("observation", {}).get("scheduler_status"),
                  code, flush=True)
            if code in (0, 1):
                pending.remove(request)
        if not pending or time.monotonic() + args.interval > deadline:
            break
        time.sleep(args.interval)
    return max(codes.values())


if __name__ == "__main__":
    raise SystemExit(main())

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
    if name not in {"local_batch_lookup", "local_kernel_logs", "local_kernel_result"}:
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
    args = parser.parse_args()
    if args.interval < 15 or args.watch_seconds < 0:
        parser.error("Use interval >= 15 and watch-seconds >= 0")
    pending = [json.loads(p.read_text()) for p in args.requests]
    deadline = time.monotonic() + args.watch_seconds
    codes = {}
    while pending:
        for request in pending.copy():
            row = asyncio.run(observe(request))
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

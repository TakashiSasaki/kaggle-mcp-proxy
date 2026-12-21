# /// script
# requires-python = ">=3.11"
# dependencies = ["mcp==2.3.0"]
# ///
"""Read one Kaggle experiment through the loopback MCP proxy. Never submits."""

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path

URL = "http://127.0.0.1:8791/mcp"
PENDING = {"QUEUED", "NEW_SCRIPT", "RUNNING", "CANCEL_REQUESTED"}
VERSION = re.compile(r"[\w-]+/[\w-]+/[1-9][0-9]*", re.ASCII)


class Inconclusive(Exception):
    pass


def logged_digest(run_id, logs):
    # Only accept an unambiguous RESULT line from the examples. Both the log
    # and the output come from the same workload. A match checks consistency.
    pattern = r"\bRESULT " + re.escape(run_id) + r" (True|False) ([0-9a-f]{64}) ([0-9]+)\b"
    matches = set(re.findall(pattern, logs))
    if len(matches) != 1:
        raise Inconclusive("No unique RESULT line. Check the log or supply --sha256.")
    verdict, digest, size = matches.pop()
    return verdict == "True", digest, int(size)


def check_inputs(report, paths, unversioned):
    """Compare declared mounts to local summaries. Never open a notebook-supplied path."""
    paired = "e5" in report
    if len(report.keys() & {"e5", "inputs"}) != 1:
        raise Inconclusive("Expected one e5 record or one inputs object.")
    mounts = {"e5": report["e5"]} if paired else report["inputs"]
    if not isinstance(mounts, dict) or len(mounts) != len(paths):
        raise Inconclusive("Provide one input record for every reported mount.")

    expected = {}
    for path in paths:
        try:
            record = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise Inconclusive("Cannot read an input record.") from exc
        if (not isinstance(record, dict) or record.get("scheduler_status") != "COMPLETE"
                or not isinstance(record.get("kernel"), str) or not VERSION.fullmatch(record["kernel"])
                or not isinstance(record.get("run_id"), str) or not record["run_id"]
                or not isinstance(record.get("sha256"), str) or not re.fullmatch("[a-f0-9]{64}", record["sha256"])
                or type(record.get("report_success")) is not bool):
            raise Inconclusive("Expected a completed check_run.py JSON summary for each input.")
        notebook = record["kernel"].rsplit("/", 1)[0]
        if notebook in expected:
            raise Inconclusive("Cannot distinguish two mounts of the same notebook.")
        expected[notebook] = record
    if not set(unversioned) <= expected.keys():
        raise Inconclusive("A saved notebook input has no matching record.")

    # The mount path has no version. Only the caller's file identifies which
    # version was used to obtain the expected digest. Never infer the version.
    by_path = {f"/kaggle/input/notebooks/{k}/result.json": v for k, v in expected.items()}
    for mount in mounts.values():
        if not isinstance(mount, dict) or not isinstance(mount.get("path"), str):
            raise Inconclusive("Missing notebook input path.")
        item = by_path.pop(mount["path"], None)
        # The Qwen example accepts only a successful E5 run. Aggregate
        # reports can intentionally include unsuccessful model trials.
        verdict = mount.get("success", True if paired else None)
        if (not item or mount.get("run_id") != item["run_id"] or mount.get("sha256") != item["sha256"]
                or verdict is not item["report_success"] or (paired and verdict is not True)):
            raise Inconclusive("Reported input path, run ID, digest or verdict differs from its record.")


async def inspect(call, run_id, kernel=None, sha256=None, show_report=False, input_records=None):
    detail = {"run_id": run_id}
    if kernel is None:
        result = await call("local_batch_lookup", run_id=run_id)
        obs = result["observation"]
        if (result["receipt"]["run_id"] != run_id or obs.get("source_match") is not True
                or "settings_match" not in obs):
            raise Inconclusive("Cannot match the saved source to this run.")
        kernel = obs["kernel"]
        rec = result["receipt"]
        if kernel != f"{rec['notebook']}/{rec.get('version_number', 1)}":
            raise Inconclusive("Version differs from the receipt.")
        detail["metadata_verified"] = obs.get("metadata_verified") is True
        if not detail["metadata_verified"]:
            detail["review"] = obs.get("uncertainty")
            detail["unversioned_inputs"] = obs.get("kernel_sources_without_version", [])
            if obs.get("inputs_match_without_kernel_versions") is True:
                detail["inputs_match_without_kernel_versions"] = True
        if result["receipt"]["state"] != "submitted":
            detail["submission_state"] = result["receipt"]["state"]
    else:
        if not VERSION.fullmatch(kernel):
            raise Inconclusive("Expected owner/notebook/version.")
        obs = await call("local_kernel_status", kernel=kernel)
        detail["metadata_verified"] = None  # No local receipt for an explicit reference.
    if obs.get("kernel") != kernel or not VERSION.fullmatch(kernel):
        raise Inconclusive("Expected an exact notebook version.")
    status = obs.get("scheduler_status")
    detail.update(kernel=kernel, scheduler_status=status)
    if status in PENDING:
        return 3, detail
    if status in {"ERROR", "CANCEL_ACKNOWLEDGED"}:
        return 1, detail
    if status != "COMPLETE" or obs.get("terminal") is not True:
        return 2, detail
    from_log = sha256 is None
    if from_log:
        logs = await call("local_kernel_logs", kernel=kernel, mode="persisted", max_bytes=32768)
        log_success, sha256, size = logged_digest(run_id, logs["logs"])
    output = await call("local_kernel_result", kernel=kernel, expected_run_id=run_id,
                        expected_sha256=sha256)
    report = output["report"]
    success = report.get("success")
    if (output.get("kernel") != kernel or output.get("run_id_checked") is not True or
            output.get("sha256_checked") is not True or output["sha256"] != sha256.lower() or
            report.get("run_id") != run_id or type(success) is not bool):
        raise Inconclusive("Result identity, checks or verdict missing.")
    if from_log and (log_success != success or size != output["bytes"]):
        raise Inconclusive("Log verdict or size differs from the report.")
    detail.update(sha256=output["sha256"], digest_source="log" if from_log else "caller",
                  report_success=success, device=report.get("device"))
    if input_records:
        try:
            check_inputs(report, input_records, obs.get("kernel_sources_without_version", []))
        except Inconclusive as exc:
            return 2, dict(detail, input_records_match=False, error=str(exc))
        detail.update(input_records_match=True, input_record_count=len(input_records))
    if show_report:
        detail["untrusted_report"] = report
    if not success:
        return 1, detail
    if detail["metadata_verified"] is False or "submission_state" in detail:
        return 2, detail
    return 0, detail


async def run(args):
    from mcp import Client

    async with Client(URL, read_timeout_seconds=60) as client:
        available = {t.name for t in (await client.list_tools()).tools}

        async def call(name, **kwargs):
            if name not in available:
                raise Inconclusive(f"Missing MCP tool {name}")
            reply = await client.call_tool(name, kwargs)
            if reply.is_error:
                error = json.loads(reply.content[0].text)
                raise Inconclusive(f"{name} failed ({error.get('error_kind', 'unknown')})")
            return reply.structured_content

        # Preserve understandable local diagnostics before the SDK's task
        # group would wrap them in a transport ExceptionGroup.
        try:
            return await inspect(call, **vars(args))
        except Inconclusive as exc:
            return 2, {"error": str(exc)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id", help="The run_id embedded in result.json")
    parser.add_argument("--kernel", help="Explicit owner/slug/version for jobs without a receipt")
    parser.add_argument("--sha256", help="File digest if the log lacks the example RESULT line")
    parser.add_argument("--input-record", action="append", dest="input_records", metavar="FILE",
                        help="Compare a saved check_run.py summary with a reported input. Repeat for each input.")
    parser.add_argument("--show-report", action="store_true", help="Include untrusted notebook JSON")
    args = parser.parse_args()
    try:
        status, data = asyncio.run(run(args))
    except Exception as exc:
        # Transport exceptions can contain URLs. Avoid printing the raw exception.
        status, data = 2, {"error": "MCP read failed", "type": type(exc).__name__}
    print(json.dumps(data, ensure_ascii=False, allow_nan=False))
    return status


if __name__ == "__main__":
    sys.exit(main())

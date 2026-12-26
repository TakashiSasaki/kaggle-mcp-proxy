# /// script
# requires-python = ">=3.11"
# dependencies = ["requests==2.34.2", "websocket-client==1.9.2"]
# ///
"""Run one reviewed example on an existing private Kaggle script via MCP and Jupyter."""

import argparse
import base64
import contextlib
import hashlib
import json
import os
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from check_run import URL, logged_digest
from prepare_request import prepare, save

WORKLOADS = ("glimmer-t4", "e5-t4", "e5-tpu", "qwen-0.6b", "qwen-1.7b")
PROGRESS = re.compile(r"Copied MiB \d+|Staging GGUF|Verifying GGUF|Generating (?:[1-9]|1[0-3])|"
                      r"Waiting for llama-server \d+ seconds, resident MiB \d+")
LIMIT = 65536


def now():
    return datetime.now(timezone.utc).isoformat()


def require(condition):
    # Exceptions may contain credentials or untrusted output. Print only
    # locally chosen stage names and exception types, never exception text.
    if not condition:
        raise ValueError("Unexpected response")


def call(name, **arguments):
    import requests

    body = dict(jsonrpc="2.0", method="tools/call", id=1, params=dict(name=name, arguments=arguments))
    with requests.Session() as client:
        client.trust_env = False
        response = client.post(URL, json=body, headers={"Accept": "application/json, text/event-stream"},
                               timeout=90, allow_redirects=False)
        require(response.status_code == 200)
        raw = response.content.decode("utf-8")
    reply = json.loads(next((x[5:] for x in raw.splitlines() if x.startswith("data:")), raw))["result"]
    data = reply.get("structuredContent")
    if data is None:
        data = json.loads(reply["content"][0]["text"])
    if name == "local_batch_lookup" and reply.get("isError") and data.get("error_kind") == "run_id_not_found":
        return None
    require(isinstance(data, dict) and not reply.get("isError") and not data.get("error"))
    return data


def plan(workload, notebook, run_id):
    require(workload in WORKLOADS and re.fullmatch(r"[\w-]+/[\w-]+", notebook, re.ASCII))
    job = prepare(workload, notebook.split("/")[0], run_id)
    create = dict(slug=notebook, machineShapeNullable=job["machine_shape"],
                  enableInternetNullable=job["enable_internet"], kernelTypeNullable="script",
                  languageNullable="python")
    return job, create


def verify_dataset(ref, files, read=None):
    read = call if read is None else read
    owner, slug = ref.split("/")
    request = dict(ownerSlug=owner, datasetSlug=slug)
    require(read("get_dataset_status", request=request)["status"] == "READY")
    info = read("get_dataset_info", request=request)
    require(info["ref"] == ref and info["is_private"] is True and info["current_version_number"] == 1)
    page = read("list_dataset_files", request=dict(request, datasetVersionNumber=1, pageSize=32))
    items = page["dataset_files"]
    require(not page.get("next_page_token") and len(items) == len(files) and
            {row["name"]: int(row["total_bytes"]) for row in items} ==
            {name: data["size"] for name, data in files.items()})


def verify_notebook(job, create):
    metadata = call("local_kernel_metadata", kernel=create["slug"])
    require(metadata["id"] == create["slug"] and metadata["is_private"] is True
            and metadata["kernel_type"] == "script" and metadata["language"] == "python")
    # CLI uses Gguf / Transformers while model_sources uses lowercase.
    def canonical(ref):
        owner, model, framework, variation, version = ref.split("/")
        return owner, model, framework.lower(), variation, version

    require([canonical(x) for x in metadata["model_sources"]] == [canonical(x) for x in job["model_sources"]])
    require(not any(metadata.get(k) for k in ("kernel_sources", "competition_sources")))
    require((metadata.get("dataset_sources") or []) == job.get("dataset_sources", []))
    return metadata


def preflight(job, create):
    require(call("local_batch_lookup", run_id=job["run_id"], refresh=False) is None)
    verify_notebook(job, create)
    for ref in job.get("dataset_sources", []):
        verify_dataset(ref, job["expected_files"])
    if job["machine_shape"] == "None":
        return None
    seconds = read_quota(job)
    require(seconds["time_used"] + seconds["time_reserved"] < seconds["total_time_allowed"])
    return seconds


def read_quota(job):
    quota = call("get_accelerator_quota", request={})
    group = quota["tpu_quota" if job["machine_shape"].startswith("Tpu") else "gpu_quota"]

    def seconds(key):
        value = group[key]
        require(re.fullmatch(r"\d+(?:\.\d+)?s", value))
        return float(value[:-1])

    return {key: seconds(key) for key in ("time_used", "time_reserved", "total_time_allowed")}


def credentials(connection):
    base = urlsplit(connection["jupyterUrl"])
    signed = urlsplit(connection["tokenizedJupyterUrl"])
    require(base.scheme == signed.scheme == "https" and base.netloc == signed.netloc
            and re.fullmatch(r"[A-Za-z0-9.-]+\.kaggle\.net(?::443)?", base.netloc)
            and base.path.startswith("/") and not base.query and not base.fragment)
    token, = parse_qs(signed.query)["token"]
    require(re.fullmatch(r"[!-~]+", token))
    return base.geturl().rstrip("/") + "/api/kernels", "https://" + base.netloc, token


def upload_note(client, base, job, event):
    """Optional small, non-secret input, sent only to this interactive session."""
    raw = job["session_note"].encode("utf-8")
    require(0 < len(raw) <= LIMIT and re.fullmatch("[a-z0-9-]{8,48}", job["run_id"]))
    endpoint = base.removesuffix("/kernels") + "/contents/" + job["run_id"] + ".txt"
    # Never replace an existing worker file.
    response = client.get(endpoint, params={"content": "0"}, timeout=15, allow_redirects=False)
    if response.status_code != 404:
        event("note_skipped", http=response.status_code)
        raise ValueError("Cannot confirm a new file")
    data = dict(type="file", format="base64", content=base64.b64encode(raw).decode())
    response = client.put(endpoint, json=data, timeout=20, allow_redirects=False)
    event("note_upload", http=response.status_code, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
    require(response.status_code == 201)


def execute(ws, session, job, event):
    import websocket

    # Run only the locally generated script. Leave the kernel's history off.
    code = ("exec(" + repr(job["code"]) + ", {'__name__':'__main__'})\n"
            "import base64, pathlib\n"
            "with pathlib.Path('/kaggle/working/result.json').open('rb') as f:\n"
            "    data=f.read(65537)\n"
            "print('REPORT:'+base64.b64encode(data).decode(), flush=True)")
    key = uuid.uuid4().hex
    header = dict(msg_id=key, username="research", session=session, date=now(),
                  msg_type="execute_request", version="5.3")
    content = dict(code=code, silent=False, store_history=False, user_expressions={},
                   allow_stdin=False, stop_on_error=True)
    ws.send(json.dumps(dict(header=header, parent_header={}, channel="shell", metadata={},
                            content=content, buffers=[])))
    end = time.monotonic() + job["timeout_seconds"]
    text = ""
    while time.monotonic() < end:
        try:
            reply = json.loads(ws.recv())
        except websocket.WebSocketTimeoutException:
            continue
        if reply.get("parent_header", {}).get("msg_id") != key:
            continue
        kind, data = reply["header"]["msg_type"], reply["content"]
        if kind == "stream":
            chunk = data["text"]
            require(len(text) + len(chunk) <= 4 * LIMIT)
            text += chunk
            for line in chunk.splitlines():
                if PROGRESS.fullmatch(line):
                    event("progress", message=line)
        elif kind == "error" or (kind == "execute_reply" and data.get("status") != "ok"):
            raise RuntimeError("Worker exception")
        elif kind == "status" and data.get("execution_state") == "idle":
            return verify(text, job["run_id"])
    raise TimeoutError()


def verify(text, run_id):
    encoded, = [line[7:] for line in text.splitlines() if line.startswith("REPORT:")]
    raw = base64.b64decode(encoded, validate=True)
    verdict, digest, size = logged_digest(run_id, text)
    require(len(raw) == size <= LIMIT and hashlib.sha256(raw).hexdigest() == digest)
    report = json.loads(raw.decode("utf-8"))
    require(report["run_id"] == run_id and report["success"] is verdict)
    return raw, verdict, digest


def jupyter(connection, job, out, event):
    import requests
    import websocket

    base, origin, token = credentials(connection)
    auth = "token " + token
    with requests.Session() as client:
        client.trust_env = False
        client.headers["Authorization"] = auth
        if "session_note" in job:
            upload_note(client, base, job, event)
        event("creating_kernel")
        response = client.post(base, json={"name": "python3"}, timeout=60, allow_redirects=False)
        require(response.status_code == 201)
        kid = response.json()["id"]
        require(re.fullmatch(r"[a-fA-F0-9-]{32,40}", kid))
        endpoint = base + "/" + kid
        try:
            event("connecting")
            session = uuid.uuid4().hex
            ws = websocket.create_connection(
                "wss" + endpoint[5:] + "/channels?session_id=" + session,
                header=["Authorization: " + auth], origin=origin, timeout=30, redirect_limit=0)
            try:
                ws.settimeout(8)
                event("executing")
                raw, verdict, digest = execute(ws, session, job, event)
                with (out / "result.json").open("xb") as f:
                    f.write(raw)
                event("result", sha256=digest, size=len(raw), success=verdict)
                return verdict
            finally:
                with contextlib.suppress(Exception):
                    ws.close(timeout=3)
        finally:
            response = client.delete(endpoint, timeout=20, allow_redirects=False)
            event("kernel_delete", http=response.status_code)
            require(response.status_code == 204)


def session_id(created):
    meta = created["metadata"]
    sid = str(meta.get("kernelSessionId", meta.get("kernel_session_id")))
    require(re.fullmatch("[1-9][0-9]*", sid) and created["name"] == "operations/create-kernel-session/" + sid)
    return int(sid)


def run(job, create, out, event, startup_seconds=600):
    require(startup_seconds > 0)
    event("preflight")
    quota = preflight(job, create)
    event("creating_session", seconds=quota, request=create,
          source_sha256=hashlib.sha256(job["code"].encode()).hexdigest())
    created = call("create_notebook_session", request=create)
    sid = session_id(created)
    try:
        event("accepted", session_id=sid)
        record, = [s for s in call("local_sessions_list")["sessions"] if
                   s.get("operation") == created["name"] and s["notebook"] == create["slug"]
                   and s["session_id"] == str(sid) and s["state"] == "submitted"]
        event("waiting_for_worker", record_id=record["record_id"])
        start = time.monotonic()
        end = start + startup_seconds
        next_update = start + 60
        while time.monotonic() < end:
            info = call("local_session_recover", record_id=record["record_id"], include_connection=True)
            require(info["operation"] == created["name"] and info["session_id"] == str(sid)
                    and info.get("local_state", "submitted") == "submitted"
                    and "operation_error" not in info)
            if info["done"] is True:
                event("worker_ready")
                return jupyter(info["connection"], job, out, event)
            current = time.monotonic()
            if current >= next_update:
                event("pending", elapsed_seconds=round(current - start, 1))
                next_update = current + 60
            time.sleep(min(7 if current - start < 60 else 15, max(0, end - current)))
        raise TimeoutError()
    finally:
        call("cancel_notebook_session", request=dict(kernelSessionId=sid))
        event("cancel_accepted")
        if job["machine_shape"] != "None":
            try:
                after = read_quota(job)
            except Exception as exc:
                event("quota_unavailable", error_type=type(exc).__name__)
            else:
                event("quota_observed", seconds=after)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", choices=WORKLOADS)
    parser.add_argument("--notebook", required=True, help="existing private owner/script with exact model input")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", type=Path, required=True, help="existing private parent directory")
    parser.add_argument("--startup-seconds", type=int, default=600,
                        help="polling budget for session creation, separate from code execution")
    args = parser.parse_args()
    if args.startup_seconds <= 0:
        parser.error("--startup-seconds must be positive")
    os.umask(0o077)
    job, create = plan(args.workload, args.notebook, args.run_id)
    return run_prepared(job, create, args.output, args.startup_seconds)


def run_prepared(job, create, parent, startup_seconds):
    out = parent / job["run_id"]
    out.mkdir(mode=0o700)
    save(job, out / "request.json")

    def event(stage, **fields):
        stamp = now()
        with (out / "events.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(dict(time=stamp, stage=stage, **fields)) + "\n")
            f.flush()
            os.fsync(f.fileno())
        print(stamp, stage, fields.get("message", ""), flush=True)

    try:
        return 0 if run(job, create, out, event, startup_seconds) else 1
    except (Exception, KeyboardInterrupt) as exc:
        event("inconclusive", error_type=type(exc).__name__)
        print("Inspect the private events and local_sessions_list before any retry. Verify cleanup.")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

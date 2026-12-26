# /// script
# requires-python = ">=3.11"
# dependencies = ["requests==2.34.2"]
# ///
"""Stage an input dataset and one new private QuickSave script. Does not start a model."""

import argparse
import base64
import json
import os
import re
import secrets
import time
from pathlib import Path

import run_interactive as live
import run_tasks
import task_worker
from prepare_request import prepare, save


def upload_args(owner, upload_id, folder, files):
    live.require(re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", upload_id) and 8 <= len(upload_id) <= 48)
    live.require(sum(meta["size"] for meta in files.values()) <= 1048576)
    # Only upload files referenced by tasks, never an entire working tree.
    rows = (folder / "tasks.jsonl").read_text(encoding="utf-8").splitlines()
    live.require(set(files) == {"tasks.jsonl"} | {json.loads(row)["source"] for row in rows})
    items = []
    for name, meta in files.items():
        path = folder / name
        live.require(path.is_file() and not path.is_symlink())
        data = path.read_bytes()
        live.require(task_worker.sha(data) == meta["sha256"])
        items.append(dict(name=name, encoding="base64", content=base64.b64encode(data).decode(),
                          sha256=meta["sha256"]))
    return dict(owner=owner, upload_id=upload_id, file_count=len(items), files=items)


def verify_receipt(owner, upload_id, receipt, files):
    lines = sorted(meta["sha256"] + "  " + name + "\n" for name, meta in files.items())
    live.require(receipt["upload_id"] == upload_id and receipt["state"] == "submitted"
                 and receipt["file_count"] == len(files)
                 and receipt["input_bytes"] == sum(m["size"] for m in files.values())
                 and receipt["manifest_sha256"] == task_worker.sha("".join(lines).encode())
                 and receipt["dataset"] == owner + "/mcp-inputs-" +
                 task_worker.sha((owner + "/" + upload_id).encode())[:24])
    return receipt["dataset"]


def script_request(owner, dataset, engine, suffix=None):
    suffix = secrets.token_hex(8) if suffix is None else suffix
    live.require(re.fullmatch("[0-9a-f]{16}", suffix))
    slug = "mcp-tasks-" + engine + "-" + suffix
    workload = "glimmer-t4" if engine == "glimmer-t4" else "qwen-0.6b"
    models = prepare(workload, owner, "staging-" + suffix)["model_sources"]
    return dict(slugNullable=owner + "/" + slug, newTitleNullable=slug.replace("-", " "),
                languageNullable="python", kernelTypeNullable="script",
                textNullable='print("Staging only. No model was loaded.")\n',
                kernelExecutionTypeNullable="QuickSave", isPrivateNullable=True,
                enableGpuNullable=False, enableTpuNullable=False,
                enableInternetNullable=engine == "glimmer-t4",
                modelDataSources=models, datasetDataSources=[dataset])


def check_ready(ref, files, event):
    """Only poll reads. Never repeat a create or QuickSave on an ambiguous result."""
    class UnconfirmedRead(Exception):
        pass

    def read(name, **args):
        live.require(name in {"get_dataset_status", "get_dataset_info", "list_dataset_files"})
        try:
            result = live.call(name, **args)
        except (ValueError, KeyError, IndexError, OSError, TypeError) as exc:
            event(name, error_type=type(exc).__name__)
            raise UnconfirmedRead() from None
        if not result:
            event(name, empty=True)
            raise UnconfirmedRead()
        if name == "get_dataset_status":
            state = result.get("status")
            if state in ("FAILED", "ERROR"):
                raise ValueError("Dataset processing failed")
            if state != "READY":
                event(name, ready=False)
                raise UnconfirmedRead()
        return result

    for delay in (0, 2, 4, 8, 16, 30):
        if delay:
            time.sleep(delay)
        try:
            live.verify_dataset(ref, files, read=read)
        except UnconfirmedRead:
            continue
        event("dataset_verified")
        return
    raise TimeoutError("The dataset is not confirmed ready")


def confirm_script(script):
    slug = script["slugNullable"]
    owner, name = slug.split("/")
    saved = live.call("get_notebook_info", request=dict(userName=owner, kernelSlug=name, versionLabel="v1"))
    details = saved["metadata"]
    live.require(details["ref"] == slug and details["current_version_number"] == 1 and
                 details["is_private"] is True and saved["blob"]["source"] == script["textNullable"])
    meta = live.verify_notebook(dict(model_sources=script["modelDataSources"],
                                     dataset_sources=script["datasetDataSources"]), dict(slug=slug))
    live.require(not meta["enable_gpu"] and not meta["enable_tpu"] and
                 meta["enable_internet"] is script["enableInternetNullable"])


def stage(owner, engine, folder, output, dataset=None, upload_id=None, resume=False):
    live.require(engine in ("qwen-cpu", "glimmer-t4") and bool(dataset) != bool(upload_id))
    live.require(re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_-]*", owner))
    live.require(not output.resolve().is_relative_to(folder.resolve()) and not output.is_symlink())
    files = run_tasks.manifest(folder)
    task_worker.read_tasks(folder, files)
    intent = dict(owner=owner, upload_id=upload_id, dataset=dataset, engine=engine, files=files)
    if resume:
        live.require(json.loads((output / "intent.json").read_text()) == intent)
    else:
        output.mkdir(mode=0o700)
        save(intent, output / "intent.json")

    def event(action, **fields):
        with (output / "events.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(dict(time=live.now(), action=action, **fields)) + "\n")
            log.flush()
            os.fsync(log.fileno())

    if upload_id:
        if not resume:
            args = upload_args(owner, upload_id, folder, files)
            event("local_dataset_create")
            try:
                response = live.call("local_dataset_create", **args)
            except (ValueError, OSError, KeyError, TypeError, IndexError) as exc:
                event("upload_reply_unknown", error_type=type(exc).__name__)
            else:
                save(response, output / "upload.json")
        event("local_dataset_lookup")
        receipt = live.call("local_dataset_lookup", upload_id=upload_id)["receipt"]
        if (output / "upload.json").exists():
            live.require(json.loads((output / "upload.json").read_text())["receipt"] == receipt)
        dataset = verify_receipt(owner, upload_id, receipt, files)
    live.require(re.fullmatch(re.escape(owner) + r"/[a-zA-Z0-9_-]+", dataset))
    check_ready(dataset, files, event)
    planned = output / "script.json"
    workspace = output / "workspace.json"
    if resume and planned.exists():
        script = json.loads(planned.read_bytes())["request"]
        suffix = script["slugNullable"].rsplit("-", 1)[-1]
        live.require(script == script_request(owner, dataset, engine, suffix))
    else:
        # Saving the exclusive intent must precede the one write. When an
        # existing intent is present, recovery reads the exact version only.
        events = (output / "events.jsonl").read_text().splitlines()
        live.require(not workspace.exists() and not any(json.loads(e)["action"] == "save_notebook"
                                                        for e in events))
        script = script_request(owner, dataset, engine)
        save(dict(request=script), planned)
        event("save_notebook")
        created = live.call("save_notebook", request=script)
        live.require(created.get("ref", "").removeprefix("/code/") == script["slugNullable"] and
                     created.get("version_number", created.get("versionNumber")) == 1)
    event("confirm_script")
    confirm_script(script)
    result = dict(notebook=script["slugNullable"], dataset=dataset, file_count=len(files), version=1, engine=engine)
    if workspace.exists():
        live.require(json.loads(workspace.read_text()) == result)
    else:
        save(result, workspace)
    event("workspace_verified")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=["qwen-cpu", "glimmer-t4"])
    parser.add_argument("--owner", required=True, help="Authenticated Kaggle username")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset", help="Existing private owner/dataset version 1. No upload.")
    source.add_argument("--upload-id", help="Create a private dataset from the given non-secret task files")
    parser.add_argument("--inputs", type=Path, default=run_tasks.DEMO)
    parser.add_argument("--output", type=Path, required=True, help="Private staging directory, new unless --resume")
    parser.add_argument("--resume", action="store_true", help="Verify a previous intent. Never redispatch uploads "
                        "or a saved script request. Can create the script if its preparation never started.")
    args = parser.parse_args()
    os.umask(0o077)
    try:
        result = stage(args.owner, args.engine, args.inputs, args.output, args.dataset, args.upload_id, args.resume)
    except (Exception, KeyboardInterrupt) as exc:
        print("Staging inconclusive.", type(exc).__name__,
              "Inspect the intent, local_dataset_lookup and the saved script slug before any retry.")
        return 2
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Run two short text probes on a Kaggle CPU worker with internet enabled."""

import concurrent.futures
import os
import shutil
import hashlib
import json
import subprocess
import tempfile
import time
from pathlib import Path

RUN_ID = "replace-with-unique-id"
LOAD_MODE = "direct"
SOURCE = "dangkhoa2016/bartowski-muse-glimmer-30b-gguf/gguf/q4-k-m/1"
MODEL = "Muse-Glimmer-30B-Q4_K_M.gguf"
ARCHIVE = "https://github.com/ggml-org/llama.cpp/releases/download/b13718/llama-b13718-bin-ubuntu-x64.tar.gz"
SHA256 = "0aeb71e7a2227da4e52ce64b9af50a5eb7d232730f846cd3d586392cbd50e0ff"
CASES = [
    ("日本の首都はどこですか。都市名だけを日本語で答えてください。", {"東京", "東京都"}),
    ("What is 17 + 25? Answer with the number only.", {"42"}),
]


def generate(url, question, accepted):
    import requests

    response = requests.post(url + "/v1/chat/completions", json={
        "messages": [{"role": "user", "content": question}],
        "temperature": 0, "max_tokens": 96, "chat_template_kwargs": {"reasoning_strength": "low"},
    }, timeout=300)
    response.raise_for_status()
    data = response.json()
    choice = data["choices"][0]
    answer = (choice["message"]["content"] or "").strip()
    return dict(question=question, answer=answer, finish=choice["finish_reason"],
                passed=choice["finish_reason"] == "stop" and answer.rstrip("。.") in accepted,
                usage=data["usage"], timings=data.get("timings"))


def stage_model(model, target, size):
    if shutil.disk_usage(target.parent).free < size + (1 << 30):
        raise RuntimeError("Insufficient temporary storage")
    block = 8 << 20
    with model.open("rb") as src, target.open("xb") as dst:
        def copy(offset):
            length = min(block, size - offset)
            data = os.pread(src.fileno(), length, offset)
            if len(data) != length or os.pwrite(dst.fileno(), data, offset) != length:
                raise IOError("Incomplete model block")
            return length

        written = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            for count, length in enumerate(pool.map(copy, range(0, size, block)), 1):
                written += length
                if count % 128 == 0:
                    print("Copied MiB", written >> 20, flush=True)
        if written != size or target.stat().st_size != size:
            raise IOError("Incomplete model copy")


def run(report):
    import psutil
    import requests

    start = time.monotonic()
    model, = Path("/kaggle/input").rglob(MODEL)
    report.update(model=str(model), size=model.stat().st_size, runtime_sha256=SHA256)
    if report["size"] != 17306324000:
        raise ValueError("Unexpected GGUF size")
    print("Downloading llama.cpp b13718", flush=True)
    response = requests.get(ARCHIVE, timeout=60)
    response.raise_for_status()
    if hashlib.sha256(response.content).hexdigest() != SHA256:
        raise ValueError("Unexpected runtime digest")
    with tempfile.TemporaryDirectory() as directory:
        subprocess.run(["tar", "xzf", "-"], input=response.content, cwd=directory, check=True)
        local = model
        report["load_mode"] = LOAD_MODE
        if LOAD_MODE == "staged":
            local = Path(directory) / MODEL
            print("Staging GGUF", flush=True)
            copy_start = time.monotonic()
            stage_model(model, local, report["size"])
            report["copy_seconds"] = round(time.monotonic() - copy_start, 2)
            print("Staged in", report["copy_seconds"], "seconds", flush=True)
        elif LOAD_MODE != "direct":
            raise ValueError("Unknown load mode")
        url = "http://127.0.0.1:8182"
        cmd = ["./llama-b13718/llama-server", "-m", str(local), "-c", "1024", "-np", "1",
               "-t", "4", "-ngl", "0", "--load-mode", "mmap" if LOAD_MODE == "staged" else "none", "--no-warmup",
               "--port", "8182", "--reasoning-budget", "48"]
        print("Loading", MODEL, flush=True)
        with (Path(directory) / "server.log").open("w") as log:
            server = subprocess.Popen(cmd, cwd=directory, stdout=log, stderr=subprocess.STDOUT)
            try:
                next_update = time.monotonic() + 30
                while time.monotonic() - start < 750:
                    if server.poll() is not None:
                        raise RuntimeError(f"llama-server exited with {server.returncode}")
                    try:
                        if requests.get(url + "/health", timeout=2).ok:
                            break
                    except requests.RequestException:
                        pass
                    if time.monotonic() >= next_update:
                        rss = psutil.Process(server.pid).memory_info().rss
                        print("Waiting for llama-server", round(time.monotonic() - start),
                              "seconds, resident MiB", rss // (1 << 20), flush=True)
                        next_update = time.monotonic() + 30
                    time.sleep(1)
                else:
                    raise TimeoutError("Model load timeout")
                report.update(device="cpu", ready_seconds=round(time.monotonic() - start, 2),
                              rss_bytes=psutil.Process(server.pid).memory_info().rss, results=[])
                for question, accepted in CASES:
                    print("Generating", len(report["results"]) + 1, flush=True)
                    report["results"].append(generate(url, question, accepted))
                report["success"] = all(row["passed"] for row in report["results"])
            finally:
                server.terminate()
                try:
                    server.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


def main():
    if RUN_ID == "replace-with-unique-id":
        raise ValueError("Set a unique run ID")
    report = dict(run_id=RUN_ID, success=False, started=time.strftime("%FT%TZ", time.gmtime()))
    try:
        run(report)
    except Exception as exc:
        report["success"] = False
        report["error"] = type(exc).__name__
        if isinstance(exc, (RuntimeError, TimeoutError, ValueError)):
            report["error"] += " " + str(exc)[:200]
    report["finished"] = time.strftime("%FT%TZ", time.gmtime())
    raw = (json.dumps(report, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n").encode()
    Path("/kaggle/working/result.json").write_bytes(raw)
    print("RESULT", RUN_ID, report["success"], hashlib.sha256(raw).hexdigest(), len(raw), flush=True)


if __name__ == "__main__":
    main()

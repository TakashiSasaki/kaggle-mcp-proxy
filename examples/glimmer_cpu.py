"""Run two short text probes on a Kaggle CPU or T4 worker with internet enabled."""

import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections import deque
from pathlib import Path

RUN_ID = "replace-with-unique-id"
LOAD_MODE = "direct"
TARGET = "None"
WEIGHTS_SHA256 = "0d3fc85f61d10fdc84072f0bba6005d61c1ac5605a2627b0fd5ea4ff8194c384"
CUDA_BUILD = "llama-b13718-bin-ubuntu-cuda-12.8-x64"
CUDA_ARCHIVES = {
    CUDA_BUILD: "6b957dfd604038f21d3173ef71cf99f723b7f87168b056dab8a62518e65ee7f7",
    "cudart-" + CUDA_BUILD: "b6ed884abfb3e0633dfce4ee9fe3c7ec37faa0664b7b5277a007f95b971b7c95",
}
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


def stage_model(model, target, size, digest=None):
    if shutil.disk_usage(target.parent).free < size + (1 << 30):
        raise RuntimeError("Insufficient temporary storage")
    block = 8 << 20
    with model.open("rb") as src, target.open("xb") as dst:
        def copy(offset):
            length = min(block, size - offset)
            data = os.pread(src.fileno(), length, offset)
            if len(data) != length or os.pwrite(dst.fileno(), data, offset) != length:
                raise IOError("Incomplete model block")
            return data if digest is not None else length

        written = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            # Bound buffered data even on Python versions where map submits
            # everything eagerly. Hash the ordered source bytes being copied.
            offsets = iter(range(0, size, block))
            pending = deque()
            count = 0
            while written < size:
                while len(pending) < 32:
                    offset = next(offsets, None)
                    if offset is None:
                        break
                    pending.append(pool.submit(copy, offset))
                part = pending.popleft().result()
                if digest is not None:
                    digest.update(part)
                    written += len(part)
                else:
                    written += part
                count += 1
                if count % 128 == 0:
                    print("Copied MiB", written >> 20, flush=True)
        if written != size or target.stat().st_size != size:
            raise IOError("Incomplete model copy")


def install_runtime(directory, url, expected):
    import requests

    print("Downloading", url.split("/")[-1], flush=True)
    response = requests.get(url, timeout=120)
    response.raise_for_status()
    if hashlib.sha256(response.content).hexdigest() != expected:
        raise ValueError("Unexpected runtime digest")
    subprocess.run(["tar", "xzf", "-"], input=response.content, cwd=directory, check=True)


def gpu_options(report):
    info = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,name,compute_cap,memory.total,driver_version",
        "--format=csv,noheader,nounits"], text=True, timeout=20).splitlines()
    report["gpu_inventory"] = info
    if len(info) not in (1, 2) or any(
            not re.fullmatch(rf"{i},\s*(?:NVIDIA |Tesla )?T4,\s*7\.5,\s*\d+,\s*[\d.]+", line)
            for i, line in enumerate(info)):
        raise RuntimeError("Expected Tesla T4")
    if len(info) == 1:
        return ["-ngl", "auto", "--fit", "on"]
    return ["-ngl", "all", "--split-mode", "layer", "--tensor-split", "1,1",
            "--device", "CUDA0,CUDA1"]


def gpu_evidence(report, log, samples):
    layers = re.findall(r"offloaded (\d+)/(\d+) layers to GPU", log)
    buffers = re.findall(r"(CUDA\d+)\s+model buffer size\s*=\s*([\d.]+) MiB", log)
    report["offloaded_layers"] = [int(x) for x in layers[-1]] if layers else []
    report["model_buffers_mib"] = {name: float(size) for name, size in buffers}
    peaks = {}
    for line in samples.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if len(fields) == 3 and all(part.isdecimal() for part in fields):
            index, memory, busy = map(int, fields)
            row = peaks.setdefault(str(index), dict(memory_mib=0, utilization_percent=0, samples=0))
            row.update(memory_mib=max(memory, row["memory_mib"]),
                       utilization_percent=max(busy, row["utilization_percent"]), samples=row["samples"] + 1)
    report["generation_peaks"] = peaks
    active = {index for index, row in peaks.items()
              if row["utilization_percent"] > 0 and row["memory_mib"] > 0}
    required = {str(i) for i in range(len(report["gpu_inventory"]))}
    report["active_gpu_indices"] = sorted(active)
    report["gpu_activity"] = bool(required and required <= active)
    report["gpu_placement_verified"] = bool(
        layers and int(layers[-1][0]) > 0 and
        (len(required) == 1 or int(layers[-1][0]) == int(layers[-1][1])) and
        required and all(report["model_buffers_mib"].get("CUDA" + i, 0) > 0 for i in required))


def stop_process(proc):
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def run(report):
    import psutil
    import requests

    start = time.monotonic()
    model, = Path("/kaggle/input").rglob(MODEL)
    report.update(model=str(model), size=model.stat().st_size, target=TARGET)
    if report["size"] != 17306324000:
        raise ValueError("Unexpected GGUF size")
    gpu = TARGET == "NvidiaTeslaT4"
    options = gpu_options(report) if gpu else ["-ngl", "0"]
    env = os.environ.copy()
    with tempfile.TemporaryDirectory() as directory:
        if gpu:
            for name, digest in CUDA_ARCHIVES.items():
                install_runtime(directory, ARCHIVE.rsplit("/", 1)[0] + "/" + name + ".tar.gz", digest)
            report["cuda_archive_sha256"] = CUDA_ARCHIVES
            env["LD_LIBRARY_PATH"] = os.pathsep.join([
                str(Path(directory) / ("cudart-" + CUDA_BUILD)), str(Path(directory) / "llama-b13718"),
                env.get("LD_LIBRARY_PATH", "")])
        else:
            install_runtime(directory, ARCHIVE, SHA256)
            report["runtime_sha256"] = SHA256
        report["runtime_seconds"] = round(time.monotonic() - start, 2)
        digest = hashlib.sha256() if gpu else None
        local = model
        report["load_mode"] = LOAD_MODE
        if LOAD_MODE == "staged":
            local = Path(directory) / MODEL
            print("Staging GGUF", flush=True)
            copy_start = time.monotonic()
            stage_model(model, local, report["size"], digest)
            report["copy_seconds"] = round(time.monotonic() - copy_start, 2)
            print("Staged in", report["copy_seconds"], "seconds", flush=True)
        elif LOAD_MODE != "direct":
            raise ValueError("Unknown load mode")
        if gpu:
            print("Verifying GGUF", flush=True)
            if LOAD_MODE == "direct":
                with local.open("rb") as f:
                    digest = hashlib.file_digest(f, "sha256")
            report["model_sha256"] = digest.hexdigest()
            report["digest_source"] = "copy_stream" if LOAD_MODE == "staged" else "input"
            if report["model_sha256"] != WEIGHTS_SHA256:
                raise ValueError("Unexpected GGUF digest")
            # b13718 maps GGML_LOG_LEVEL_INFO to LOG_LEVEL_TRACE.
            options.extend(["--log-verbosity", "4", "--log-colors", "off"])
        url = "http://127.0.0.1:8182"
        cmd = ["./llama-b13718/llama-server", "-m", str(local), "-c", "1024", "-np", "1",
               "-t", "4", *options, "--load-mode", "mmap" if LOAD_MODE == "staged" else "none", "--no-warmup",
               "--port", "8182", "--reasoning-budget", "48"]
        report["options"] = cmd[3:]
        print("Loading", MODEL, options, flush=True)
        with (Path(directory) / "server.log").open("w") as log:
            server = subprocess.Popen(cmd, cwd=directory, env=env, stdout=log, stderr=subprocess.STDOUT)
            try:
                next_update = time.monotonic() + 30
                while time.monotonic() - start < (1050 if gpu else 750):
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
                report.update(ready_seconds=round(time.monotonic() - start, 2),
                              rss_bytes=psutil.Process(server.pid).memory_info().rss, results=[])
                samples = Path(directory) / "samples.csv"
                with samples.open("w") as output:
                    monitor = subprocess.Popen([
                        "nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
                        "--format=csv,noheader,nounits", "-lms", "250"], stdout=output) if gpu else None
                    try:
                        for question, accepted in CASES:
                            print("Generating", len(report["results"]) + 1, flush=True)
                            report["results"].append(generate(url, question, accepted))
                    finally:
                        if monitor:
                            stop_process(monitor)
                report["generation_completed"] = True
                report["answers_correct"] = all(row["passed"] for row in report["results"])
                if gpu:
                    gpu_evidence(report, Path(log.name).read_text(errors="replace"), samples.read_text())
                    if not (report["gpu_activity"] and report["gpu_placement_verified"]):
                        raise RuntimeError("Missing GPU activity or layer placement evidence")
                report.update(device="cuda" if gpu else "cpu", success=report["answers_correct"])
            finally:
                stop_process(server)
                if gpu:
                    lines = Path(log.name).read_text(errors="replace").splitlines()
                    report["diagnostics"] = [line[:250] for line in lines if any(
                        text in line.lower() for text in ("model buffer size", "offloaded ", "failed", "error:"))][-16:]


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

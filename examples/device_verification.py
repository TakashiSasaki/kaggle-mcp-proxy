#!/usr/bin/env python3
"""Practical Kaggle accelerator verification and structured reporting example.

Distinguishes three separate facts that must never be conflated:
1. requested: The requested accelerator configuration (never proof of hardware).
2. detected: Hardware nodes, driver output, and framework-visible devices.
3. computation: Actual tensor computation executed on the target accelerator.

Also distinguishes Kaggle scheduler COMPLETE from application_status: a notebook
that catches an error and exits 0 reaches scheduler COMPLETE while reporting
application_status="failed".
"""

from __future__ import annotations

import argparse
import glob
import importlib
import importlib.metadata
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
import traceback
from typing import Any


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def log_stage(stage: str, detail: str = "") -> None:
    suffix = f" {detail}" if detail else ""
    print(f"{utc_now()} STAGE {stage}{suffix}", flush=True)


def infer_requested_kind(requested_accelerator: str) -> str:
    norm = (requested_accelerator or "").strip().lower()
    if not norm or norm in {"unspecified", "unknown"}:
        return "unspecified"
    if any(tok in norm for tok in ("tpu", "v5e", "v3-8", "v2-8")):
        return "tpu"
    if any(tok in norm for tok in ("gpu", "nvidia", "tesla", "t4", "p100", "l4", "a100", "h100", "cuda")):
        return "gpu"
    if norm in {"cpu", "none"}:
        return "cpu"
    return "unspecified"


def probe_packages(names: list[str]) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def probe_nvidia_smi() -> dict[str, Any]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {"available": False, "gpus": [], "error": "nvidia-smi not found"}
    try:
        proc = subprocess.run(
            [
                exe,
                "--query-gpu=name,compute_cap,driver_version,memory.total",
                "--format=csv,noheader",
            ],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if proc.returncode != 0:
            return {
                "available": False,
                "gpus": [],
                "returncode": proc.returncode,
                "error": (proc.stderr or proc.stdout).strip(),
            }
        gpus = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
        return {"available": len(gpus) > 0, "gpus": gpus}
    except Exception as exc:
        return {"available": False, "gpus": [], "error": str(exc)}


def probe_devices() -> dict[str, Any]:
    device_nodes = sorted(
        glob.glob("/dev/nvidia*")
        + glob.glob("/dev/accel*")
        + glob.glob("/dev/tpu*")
        + glob.glob("/dev/vfio/*")
    )
    packages = probe_packages(["torch", "torch_xla", "jax", "jaxlib", "libtpu"])
    nvidia_smi = probe_nvidia_smi()
    probe_errors: dict[str, str] = {}

    cuda_info: dict[str, Any] = {"available": False, "device_count": 0, "devices": []}
    try:
        torch = importlib.import_module("torch")
        avail = bool(torch.cuda.is_available())
        count = int(torch.cuda.device_count()) if avail else 0
        cuda_info = {
            "available": avail,
            "device_count": count,
            "devices": [str(torch.cuda.get_device_name(i)) for i in range(count)],
        }
    except Exception as exc:
        probe_errors["torch_cuda"] = f"{type(exc).__name__}: {exc}"

    jax_info: dict[str, Any] = {"available": False, "devices": [], "platforms": []}
    try:
        jax = importlib.import_module("jax")
        devs = jax.devices()
        jax_info = {
            "available": len(devs) > 0,
            "devices": [str(d) for d in devs],
            "platforms": sorted({str(getattr(d, "platform", "unknown")) for d in devs}),
        }
    except Exception as exc:
        probe_errors["jax"] = f"{type(exc).__name__}: {exc}"

    detected_kinds: list[str] = []
    if cuda_info["available"] or nvidia_smi.get("available"):
        detected_kinds.append("gpu")
    if "tpu" in jax_info.get("platforms", []) or any("/dev/accel" in p or "/dev/tpu" in p for p in device_nodes):
        detected_kinds.append("tpu")
    if "cpu" in jax_info.get("platforms", []) or not detected_kinds:
        detected_kinds.append("cpu")

    return {
        "device_nodes": device_nodes,
        "packages": packages,
        "nvidia_smi": nvidia_smi,
        "cuda": cuda_info,
        "jax": jax_info,
        "detected_kinds": detected_kinds,
        "probe_errors": probe_errors,
        "proven_computation": False,
    }


def verify_gpu_computation() -> dict[str, Any]:
    try:
        torch = importlib.import_module("torch")
        if not torch.cuda.is_available():
            return {"attempted": False, "verified": False, "error": "torch.cuda.is_available() is False"}
        dev = torch.device("cuda:0")
        a = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=dev)
        b = torch.tensor([[1.0, 0.0], [0.0, 2.0]], device=dev)
        c = torch.matmul(a, b)
        torch.cuda.synchronize(dev)
        total = float(c.sum().cpu().item())
        device_type = str(c.device.type)
        verified = device_type == "cuda" and abs(total - 16.0) < 1e-4
        return {
            "attempted": True,
            "verified": verified,
            "device_used": str(c.device),
            "checksum": total,
            "expected": 16.0,
        }
    except Exception:
        return {"attempted": True, "verified": False, "error": traceback.format_exc()}


def verify_tpu_computation() -> dict[str, Any]:
    try:
        jax = importlib.import_module("jax")
        jnp = importlib.import_module("jax.numpy")
        tpu_devices = [d for d in jax.devices() if getattr(d, "platform", None) == "tpu"]
        if not tpu_devices:
            return {"attempted": False, "verified": False, "error": "no JAX TPU devices detected"}
        target = tpu_devices[0]
        a = jax.device_put(jnp.array([[1.0, 2.0], [3.0, 4.0]]), target)
        b = jax.device_put(jnp.array([[1.0, 0.0], [0.0, 2.0]]), target)
        c = jnp.matmul(a, b)
        placed_platform = str(getattr(c.device, "platform", "unknown")) if hasattr(c, "device") else "unknown"
        total = float(jax.device_get(c.sum()))
        verified = placed_platform == "tpu" and abs(total - 16.0) < 1e-4
        return {
            "attempted": True,
            "verified": verified,
            "device_used": str(target),
            "placed_platform": placed_platform,
            "checksum": total,
            "expected": 16.0,
        }
    except Exception:
        return {"attempted": True, "verified": False, "error": traceback.format_exc()}


def verify_cpu_computation() -> dict[str, Any]:
    a = [[1.0, 2.0], [3.0, 4.0]]
    b = [[1.0, 0.0], [0.0, 2.0]]
    total = sum(a[i][k] * b[k][j] for i in range(2) for j in range(2) for k in range(2))
    return {
        "attempted": True,
        "verified": abs(total - 16.0) < 1e-9,
        "device_used": "cpu",
        "checksum": total,
        "expected": 16.0,
    }


def evaluate_report(
    requested_accelerator: str,
    detected: dict[str, Any],
    computation: dict[str, Any],
) -> tuple[str, str]:
    kind = infer_requested_kind(requested_accelerator)
    if kind == "gpu":
        if computation["gpu"].get("verified"):
            return "success", "CUDA GPU device was detected and verified via actual tensor computation."
        return (
            "failed",
            "Requested GPU accelerator was not verified by actual CUDA computation; do not treat scheduler COMPLETE or CPU fallback as GPU success.",
        )
    if kind == "tpu":
        if computation["tpu"].get("verified"):
            return "success", "TPU device was detected and verified via actual JAX computation."
        return (
            "failed",
            "Requested TPU accelerator was not verified by actual TPU computation; do not treat scheduler COMPLETE or CPU fallback as TPU success.",
        )
    if kind == "cpu":
        if computation["cpu"].get("verified"):
            return "success", "CPU-only baseline computation verified; no GPU/TPU execution claimed."
        return "failed", "CPU computation verification failed."
    return (
        "unknown",
        "Requested accelerator was unspecified; detected hardware and computation records are reported without claiming expectation match.",
    )


def build_verification_report(requested_accelerator: str) -> dict[str, Any]:
    started = utc_now()
    log_stage("start", f"requested={requested_accelerator}")

    log_stage("probe_devices")
    detected = probe_devices()

    log_stage("verify_computation")
    computation = {
        "gpu": verify_gpu_computation(),
        "tpu": verify_tpu_computation(),
        "cpu": verify_cpu_computation(),
    }

    app_status, summary = evaluate_report(requested_accelerator, detected, computation)
    finished = utc_now()
    log_stage("finished", f"application_status={app_status}")

    return {
        "started_utc": started,
        "finished_utc": finished,
        "requested": {
            "accelerator": requested_accelerator,
            "kind": infer_requested_kind(requested_accelerator),
            "proven_by_request": False,
        },
        "detected": detected,
        "computation": computation,
        "application_status": app_status,
        "summary": summary,
        "scheduler_note": "Process exit and Kaggle scheduler COMPLETE do not verify application_status or accelerator usage; inspect this report directly.",
    }


def default_output_path() -> pathlib.Path:
    kaggle_working = pathlib.Path("/kaggle/working")
    if kaggle_working.is_dir():
        return kaggle_working / "device_verification.json"
    return pathlib.Path("device_verification.json")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify requested, detected, and actually computed Kaggle accelerator devices.")
    parser.add_argument(
        "--requested-accelerator",
        default=os.environ.get("REQUESTED_ACCELERATOR", "unspecified"),
        help="Requested accelerator / machineShape (e.g. NvidiaTeslaT4, TpuV5E8, cpu, unspecified).",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=default_output_path(),
        help="Output JSON report path.",
    )
    parser.add_argument(
        "--fail-exit",
        action="store_true",
        help="Exit non-zero (1) when application_status == 'failed'.",
    )
    args = parser.parse_args(argv)

    report = build_verification_report(args.requested_accelerator)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("RESULT", json.dumps(report, ensure_ascii=False), flush=True)

    if args.fail_exit and report["application_status"] == "failed":
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

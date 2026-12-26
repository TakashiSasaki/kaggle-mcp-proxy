"""Prepare private local_batch_submit arguments offline. Makes no MCP calls."""

import argparse
import hashlib
import inspect
import json
import os
import re
from pathlib import Path

import cpu_profile
import e5_retrieval
import glimmer_cpu
import model_mount
import qwen_generation

T4 = "NvidiaTeslaT4"
# Script, shape, session timeout, replacement constants, Kaggle Models inputs.
WORKLOADS = {
    "glimmer-t4": (glimmer_cpu, T4, 1500, {"LOAD_MODE": "staged", "TARGET": T4}, [glimmer_cpu.SOURCE]),
    "glimmer-cpu": (glimmer_cpu, "None", 1500, {}, [glimmer_cpu.SOURCE]),
    "glimmer-staged": (glimmer_cpu, "None", 1500, {"LOAD_MODE": "staged"}, [glimmer_cpu.SOURCE]),
    "cpu-profile": (cpu_profile, "None", 180, {}, []),
    "e5-cpu": (e5_retrieval, "None", 300, {"TARGET": "None"}, [e5_retrieval.SOURCE]),
    "e5-t4": (e5_retrieval, T4, 300, {"TARGET": T4}, [e5_retrieval.SOURCE]),
    "e5-tpu": (e5_retrieval, "TpuV5E8", 300, {"TARGET": "TpuV5E8"}, [e5_retrieval.SOURCE]),
    "qwen-0.6b": (qwen_generation, T4, 300, {"MODEL_SIZE": "0.6B"}, [model_mount.QWEN]),
    "qwen-1.7b": (qwen_generation, T4, 300, {"MODEL_SIZE": "1.7B"},
                  ["qwen-lm/qwen-3/transformers/1.7b/1"]),
    "mount-qwen": (model_mount, "None", 600, {"INFERENCE_MODEL": "qwen"},
                   [model_mount.QWEN, model_mount.GEMMA]),
    "mount-gemma": (model_mount, "None", 1200, {"INFERENCE_MODEL": "gemma"}, [model_mount.GEMMA]),
}


def with_profile(source):
    # The notebook runs a single Python file. Bundle only the measurement
    # helpers, excluding the diagnostic script's RUN_ID and entry point.
    helpers = (cpu_profile.text, cpu_profile.fields, cpu_profile.cpu_records,
               cpu_profile.limits, cpu_profile.mhz, cpu_profile.cpu_profile)
    support = "import os\nimport platform\nimport re\nfrom pathlib import Path\n\n"
    support += "\n".join(inspect.getsource(f) for f in helpers)
    header, main, body = source.partition("\ndef main():\n")
    report, start, tail = body.partition("\n    try:\n")
    if not main or not start or "report = dict(" not in report:
        raise ValueError("The example entry point changed. Review the profile hook.")
    capture = """
    try:
        report["cpu_profile"] = cpu_profile()
    except Exception as profile_error:
        report["cpu_profile_error"] = type(profile_error).__name__"""
    return header + "\n" + support + main + report + capture + start + tail


def prepare(workload, owner, run_id):
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_-]*", owner):
        raise ValueError("Expected a Kaggle account name")
    if run_id == cpu_profile.RUN_ID:
        raise ValueError("Set a unique run ID")
    if not (8 <= len(run_id) <= 48 and re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", run_id)):
        raise ValueError("Expected 8 to 48 lowercase letters and digits with optional single hyphens")
    module, shape, timeout, constants, models = WORKLOADS[workload]
    source = Path(module.__file__).read_text(encoding="utf-8")
    for name, value in {"RUN_ID": run_id, **constants}.items():
        expected = f"{name} = {json.dumps(getattr(module, name))}"
        if source.splitlines().count(expected) != 1:
            raise ValueError(f"Expected one {name} assignment")
        source = re.sub("^" + re.escape(expected) + "$", f"{name} = {json.dumps(value)}",
                        source, flags=re.MULTILINE)
    if module is not cpu_profile:
        source = with_profile(source)
    compile(source, "run.py", "exec")
    request = dict(run_id=run_id, owner=owner, code=source, machine_shape=shape,
                   timeout_seconds=timeout, enable_internet=module is glimmer_cpu)
    if models:
        request["model_sources"] = list(models)
    return request


def save(request, output):
    # Protect requests containing notebook code and retain prior run identities.
    with open(output, "x", encoding="utf-8", opener=lambda p, flags: os.open(p, flags, 0o600)) as f:
        json.dump(request, f, ensure_ascii=False, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", choices=WORKLOADS)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        request = prepare(args.workload, args.owner, args.run_id)
        save(request, args.output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(dict(run_id=args.run_id, machine_shape=request["machine_shape"],
                          source_sha256=hashlib.sha256(request["code"].encode()).hexdigest(),
                          submitted=False)))


if __name__ == "__main__":
    main()

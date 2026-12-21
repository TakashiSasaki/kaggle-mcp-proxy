"""Record visible CPU, memory and cgroup limits on the Kaggle worker."""

import hashlib
import json
import os
import platform
import re
import time
from pathlib import Path

RUN_ID = "replace-with-unique-id"


def text(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return ""


def fields(data):
    return {k.strip(): v.strip() for line in data.splitlines() if ":" in line
            for k, v in [line.split(":", 1)]}


def cpu_records():
    records = [fields(part) for part in text("/proc/cpuinfo").split("\n\n")]
    return [r for r in records if "processor" in r]


def limits(read=text):
    # Do not infer a cgroup cap from the size of /proc/meminfo.
    mem = read("/sys/fs/cgroup/memory.max") or read("/sys/fs/cgroup/memory/memory.limit_in_bytes")
    raw = read("/sys/fs/cgroup/cpu.max")
    if not raw:
        for name in ("cpu", "cpu,cpuacct", "cpuacct,cpu"):
            prefix = f"/sys/fs/cgroup/{name}/cpu.cfs_"
            quota = read(prefix + "quota_us")
            period = read(prefix + "period_us")
            if quota and period:
                raw = f"{quota} {period}"
                break
    parts = raw.split()
    cores = None
    if len(parts) == 2 and all(x.isdecimal() and int(x) > 0 for x in parts):
        cores = int(parts[0]) / int(parts[1])
    return dict(memory_limit_raw=mem or None,
                memory_limit_bytes=int(mem) if mem.isdecimal() and 0 < int(mem) < 2**60 else None,
                cpu_limit_raw=raw or None, quota_cpu_equivalents=cores)


def mhz(records):
    return [float(r["cpu MHz"]) for r in records if re.fullmatch(r"\d+(?:\.\d+)?", r.get("cpu MHz", ""))]


def cpu_profile():
    records = cpu_records()
    try:
        allowed = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        allowed = None
    names = ("vendor_id", "model name", "cpu family", "model", "stepping",
             "cpu cores", "siblings", "Hardware")
    identity = {key: sorted({r[key] for r in records if key in r}) for key in names}
    pairs = {(r["physical id"], r["core id"]) for r in records if "physical id" in r and "core id" in r}
    mem = fields(text("/proc/meminfo")).get("MemTotal", "").split()
    total = int(mem[0]) * 1024 if len(mem) == 2 and mem[0].isdecimal() and mem[1] == "kB" else None
    return dict(arch=platform.machine(), python=platform.python_version(),
                os_cpu_count=os.cpu_count(), affinity_cpu_ids=allowed, visible_cores=len(pairs) or None,
                cpu_info=identity, cpu_mhz_samples=mhz(records),
                memory_total_bytes=total, **limits())


def main():
    if RUN_ID == "replace-with-unique-id":
        raise ValueError("Set a unique run ID")
    report = dict(run_id=RUN_ID, success=False, started=time.strftime("%FT%TZ", time.gmtime()))
    try:
        stats = cpu_profile()
        report["cpu_profile"] = stats
        probe = sum(i * i for i in range(10000))
        report["sum_of_squares"] = probe
        report["cpu_mhz_after"] = mhz(cpu_records())
        report["device"] = "cpu"
        report["success"] = bool(probe == 333283335000 and stats["arch"] and stats["os_cpu_count"]
                                 and stats["memory_total_bytes"])
    except Exception as exc:
        report["error"] = type(exc).__name__
    report["finished"] = time.strftime("%FT%TZ", time.gmtime())
    raw = (json.dumps(report, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n").encode()
    Path("/kaggle/working/result.json").write_bytes(raw)
    print("RESULT", RUN_ID, report["success"], hashlib.sha256(raw).hexdigest(), len(raw), flush=True)


if __name__ == "__main__":
    main()

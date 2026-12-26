import hashlib
import json
import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cpu_profile
import prepare_request as builder


class ProfileTests(unittest.TestCase):
    def test_v2_fractional_cpu_and_memory_cap(self):
        data = {"/sys/fs/cgroup/cpu.max": "150000 100000",
                "/sys/fs/cgroup/memory.max": "32212254720"}
        info = cpu_profile.limits(lambda name: data.get(name, ""))
        self.assertEqual(info["quota_cpu_equivalents"], 1.5)
        self.assertEqual(info["memory_limit_bytes"], 30 * 1024**3)

    def test_v1_uses_a_matching_controller_pair(self):
        data = {"/sys/fs/cgroup/cpu/cpu.cfs_quota_us": "200000",
                "/sys/fs/cgroup/cpu,cpuacct/cpu.cfs_quota_us": "400000",
                "/sys/fs/cgroup/cpu,cpuacct/cpu.cfs_period_us": "100000",
                "/sys/fs/cgroup/memory/memory.limit_in_bytes": "1024"}
        info = cpu_profile.limits(lambda name: data.get(name, ""))
        self.assertEqual(info["quota_cpu_equivalents"], 4.0)
        self.assertEqual(info["memory_limit_bytes"], 1024)

    def test_unknown_caps_are_not_zero_or_host_totals(self):
        for cpu, mem in [("", ""), ("max 100000", "max"), ("-1 100000", str(2**63 - 4096)),
                         ("bad data", "not recorded"), ("400000 0", "0")]:
            data = {"/sys/fs/cgroup/cpu.max": cpu, "/sys/fs/cgroup/memory.max": mem}
            info = cpu_profile.limits(lambda name: data.get(name, ""))
            self.assertIsNone(info["quota_cpu_equivalents"])
            self.assertIsNone(info["memory_limit_bytes"])

    def test_guest_topology_mhz_affinity_and_memory_are_distinct(self):
        entry = "processor: {}\nphysical id: 0\ncore id: 0\nmodel name: CPU: mock\ncpu MHz: {}"
        data = {"/proc/cpuinfo": entry.format(0, "2199.998") + "\n\n" + entry.format(1, "-"),
                "/proc/meminfo": "MemTotal: 4096 kB\n"}
        with mock.patch.object(cpu_profile, "text", side_effect=lambda p: data.get(p, "")), \
                mock.patch.object(os, "sched_getaffinity", create=True, side_effect=OSError()), \
                mock.patch.object(cpu_profile, "limits", return_value={"memory_limit_bytes": 1024}):
            report = cpu_profile.cpu_profile()
        self.assertIsNone(report["affinity_cpu_ids"])
        self.assertEqual(report["cpu_mhz_samples"], [2199.998])
        self.assertEqual(report["visible_cores"], 1)
        self.assertEqual(report["cpu_info"]["model name"], ["CPU: mock"])
        self.assertEqual(report["memory_limit_bytes"], 1024)
        self.assertEqual(report["memory_total_bytes"], 4096 * 1024)


class PrepareTests(unittest.TestCase):
    run_id = "test-run-20261221"

    def test_private_file_is_never_replaced(self):
        args = builder.prepare("e5-t4", "owner", self.run_id)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "request.json")
            builder.save(args, path)
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            with self.assertRaises(FileExistsError):
                builder.save({}, path)
            self.assertEqual(json.loads(path.read_text()), args)

    def test_reject_invalid_names_placeholders_or_changed_entry_points(self):
        for run_id in ("short", "a" * 49, "test--run", "invalid\n", "UPPERCASE", cpu_profile.RUN_ID):
            with self.assertRaises(ValueError):
                builder.prepare("cpu-profile", "owner", run_id)
        for owner in ("", "-username", "test/owner", "bad\nname"):
            with self.assertRaises(ValueError):
                builder.prepare("cpu-profile", owner, self.run_id)
        with self.assertRaises(ValueError):
            builder.with_profile("def main():\n    pass\n")
        with mock.patch.object(Path, "read_text", return_value="pass\n"), self.assertRaises(ValueError):
            builder.prepare("cpu-profile", "owner", self.run_id)

    def test_every_payload_records_the_worker_before_model_failure(self):
        shapes = {"glimmer-t4": "NvidiaTeslaT4", "glimmer-cpu": "None", "glimmer-staged": "None",
                  "cpu-profile": "None", "e5-cpu": "None", "mount-gemma": "None",
                  "mount-qwen": "None", "qwen-0.6b": "NvidiaTeslaT4", "qwen-1.7b": "NvidiaTeslaT4",
                  "e5-tpu": "TpuV5E8", "e5-t4": "NvidiaTeslaT4"}
        self.assertEqual(set(builder.WORKLOADS), set(shapes))
        for key, shape in shapes.items():
            with self.subTest(key=key):
                args = builder.prepare(key, "owner", self.run_id)
                self.assertEqual(args["machine_shape"], shape)
                self.assertIs(args["enable_internet"], key.startswith("glimmer-"))
                self.assertEqual(args["run_id"], self.run_id)
                scope = {"__name__": "fixture"}
                # Only trusted local repository templates, never content from a notebook.
                exec(args["code"], scope)
                self.assertEqual(scope["RUN_ID"], self.run_id)
                if key.startswith("glimmer-"):
                    self.assertEqual(scope["TARGET"], shape)
                    self.assertEqual(scope["LOAD_MODE"], "direct" if key == "glimmer-cpu" else "staged")
                    self.assertEqual(args["model_sources"], [scope["SOURCE"]])
                elif key.startswith("e5-"):
                    self.assertEqual(scope["TARGET"], shape)
                    self.assertEqual(args["model_sources"], [scope["SOURCE"]])
                elif key.startswith("qwen-"):
                    self.assertEqual(scope["MODEL_SIZE"].lower(), key[5:])
                    self.assertEqual(scope["E5_RUN_ID"], "")
                    self.assertEqual(args["model_sources"], [scope["SOURCE"]])
                elif key.startswith("mount-"):
                    self.assertEqual(scope["INFERENCE_MODEL"], key[6:])
                    sources = [scope["QWEN"]] if key == "mount-qwen" else []
                    self.assertEqual(args["model_sources"], sources + [scope["GEMMA"]])
                else:
                    self.assertNotIn("model_sources", args)
                for fn in ("run", "cuda", "jax_encoder", "generate"):
                    scope[fn] = mock.Mock(side_effect=RuntimeError("simulated worker error"))
                scope["text"] = lambda p: "MemTotal: 10 kB" if p == "/proc/meminfo" else ""
                with mock.patch.object(os, "cpu_count", return_value=4), \
                        mock.patch.object(scope["platform"], "machine", return_value="fixture"), \
                        mock.patch.object(Path, "write_bytes") as write, mock.patch("builtins.print") as output:
                    scope["main"]()
                raw = write.call_args.args[0]
                result = json.loads(raw)
                self.assertEqual(result["run_id"], self.run_id)
                self.assertEqual(result["cpu_profile"]["arch"], "fixture")
                self.assertEqual(result["cpu_profile"]["memory_total_bytes"], 10240)
                self.assertIs(result["success"], key == "cpu-profile")
                if key == "cpu-profile":
                    self.assertEqual(result["sum_of_squares"], 333283335000)
                else:
                    self.assertIn("simulated worker error", result["error"])
                self.assertEqual(output.call_args.args, ("RESULT", self.run_id, result["success"],
                                                         hashlib.sha256(raw).hexdigest(), len(raw)))

    def test_profile_error_does_not_prevent_model_execution(self):
        scope = {"__name__": "fixture"}
        exec(builder.prepare("mount-gemma", "owner", self.run_id)["code"], scope)
        scope["cpu_profile"] = mock.Mock(side_effect=OSError("private detail"))
        scope["run"] = mock.Mock(side_effect=lambda report: report.update(success=True))
        with mock.patch.object(Path, "write_bytes") as write, mock.patch("builtins.print"):
            scope["main"]()
        report = json.loads(write.call_args.args[0])
        self.assertIs(report["success"], True)
        self.assertEqual(report["cpu_profile_error"], "OSError")
        self.assertNotIn("private detail", str(report))


if __name__ == "__main__":
    unittest.main()

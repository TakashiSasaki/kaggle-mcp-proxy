import json
import pathlib
import sys
import tempfile
import types
import unittest
from unittest import mock

EXAMPLES_DIR = pathlib.Path(__file__).resolve().parent
if str(EXAMPLES_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLES_DIR))

import device_verification as dv  # noqa: E402


class DeviceVerificationTests(unittest.TestCase):
    def test_requested_tpu_with_cpu_only_reports_failed_not_success(self):
        detected = {
            "device_nodes": [],
            "packages": {"torch": "2.11.0+cpu", "jax": "0.11.1", "libtpu": None},
            "nvidia_smi": {"available": False, "gpus": []},
            "cuda": {"available": False, "device_count": 0, "devices": []},
            "jax": {"available": True, "devices": ["TFRT_CPU_0"], "platforms": ["cpu"]},
            "detected_kinds": ["cpu"],
            "probe_errors": {},
            "proven_computation": False,
        }
        computation = {
            "gpu": {"attempted": False, "verified": False, "error": "no cuda"},
            "tpu": {"attempted": False, "verified": False, "error": "no JAX TPU devices detected"},
            "cpu": {"attempted": True, "verified": True, "device_used": "cpu", "checksum": 16.0, "expected": 16.0},
        }
        status, summary = dv.evaluate_report("TpuV5E8", detected, computation)
        self.assertEqual(status, "failed")
        self.assertIn("TPU", summary)

    def test_requested_gpu_detected_without_verified_computation_fails(self):
        detected = {
            "device_nodes": ["/dev/nvidia0"],
            "nvidia_smi": {"available": True, "gpus": ["Tesla T4, 7.5, 550.54, 15360 MiB"]},
            "cuda": {"available": True, "device_count": 1, "devices": ["Tesla T4"]},
            "jax": {"available": False, "devices": [], "platforms": []},
            "detected_kinds": ["gpu"],
            "probe_errors": {},
            "proven_computation": False,
        }
        computation = {
            "gpu": {"attempted": True, "verified": False, "error": "CUDA driver error"},
            "tpu": {"attempted": False, "verified": False},
            "cpu": {"attempted": True, "verified": True, "device_used": "cpu", "checksum": 16.0, "expected": 16.0},
        }
        status, _ = dv.evaluate_report("NvidiaTeslaT4", detected, computation)
        self.assertEqual(status, "failed")

    def test_requested_gpu_verified_computation_succeeds(self):
        detected = {
            "device_nodes": ["/dev/nvidia0"],
            "nvidia_smi": {"available": True, "gpus": ["Tesla T4, 7.5, 550.54, 15360 MiB"]},
            "cuda": {"available": True, "device_count": 1, "devices": ["Tesla T4"]},
            "jax": {"available": False, "devices": [], "platforms": []},
            "detected_kinds": ["gpu"],
            "probe_errors": {},
            "proven_computation": False,
        }
        computation = {
            "gpu": {"attempted": True, "verified": True, "device_used": "cuda:0", "checksum": 16.0, "expected": 16.0},
            "tpu": {"attempted": False, "verified": False},
            "cpu": {"attempted": True, "verified": True, "device_used": "cpu", "checksum": 16.0, "expected": 16.0},
        }
        status, _ = dv.evaluate_report("NvidiaTeslaT4", detected, computation)
        self.assertEqual(status, "success")

    def test_unspecified_request_reports_unknown(self):
        detected = {"detected_kinds": ["cpu"]}
        computation = {
            "gpu": {"attempted": False, "verified": False},
            "tpu": {"attempted": False, "verified": False},
            "cpu": {"attempted": True, "verified": True},
        }
        status, _ = dv.evaluate_report("unspecified", detected, computation)
        self.assertEqual(status, "unknown")

    def test_main_writes_report_for_completed_but_failed_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_path = pathlib.Path(tmp) / "report.json"
            fake_report = {
                "requested": {"accelerator": "NvidiaTeslaT4", "kind": "gpu", "proven_by_request": False},
                "detected": {"detected_kinds": ["cpu"], "proven_computation": False},
                "computation": {
                    "gpu": {"attempted": False, "verified": False},
                    "tpu": {"attempted": False, "verified": False},
                    "cpu": {"attempted": True, "verified": True},
                },
                "application_status": "failed",
                "summary": "GPU missing",
            }
            with mock.patch.object(dv, "build_verification_report", return_value=fake_report):
                # Default exit 0 simulates Kaggle notebook catching failure and reaching scheduler COMPLETE
                rc = dv.main(["--requested-accelerator", "NvidiaTeslaT4", "--output", str(out_path)])
            self.assertEqual(rc, 0)
            saved = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["application_status"], "failed")
            self.assertFalse(saved["requested"]["proven_by_request"])

    def test_tpu_computation_with_mock_jax(self):
        class FakeDevice:
            def __init__(self, platform: str, label: str):
                self.platform = platform
                self._label = label

            def __str__(self) -> str:
                return self._label

        class FakeArray:
            def __init__(self, data, device):
                self.data = data
                self.device = device

            def sum(self):
                return FakeArray(sum(sum(row) for row in self.data), self.device)

        tpu_dev = FakeDevice("tpu", "TPU_0(process=0,(0,0,0,0))")
        fake_jax = types.ModuleType("jax")
        fake_jax.devices = lambda: [tpu_dev]
        fake_jax.device_put = lambda arr, dev: FakeArray(arr.data, dev)
        fake_jax.device_get = lambda arr: arr.data

        fake_jnp = types.ModuleType("jax.numpy")
        fake_jnp.array = lambda data: FakeArray(data, None)
        fake_jnp.matmul = lambda a, b: FakeArray([[1.0, 4.0], [3.0, 8.0]], a.device)

        def fake_import(name: str):
            if name == "jax":
                return fake_jax
            if name == "jax.numpy":
                return fake_jnp
            raise ImportError(name)

        with mock.patch.object(dv.importlib, "import_module", side_effect=fake_import):
            res = dv.verify_tpu_computation()
        self.assertTrue(res["verified"])
        self.assertEqual(res["placed_platform"], "tpu")
        self.assertEqual(res["checksum"], 16.0)


if __name__ == "__main__":
    unittest.main()

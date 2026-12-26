import hashlib
import subprocess
import sys
import unittest
from unittest import mock

import glimmer_cpu as glimmer


class TestGlimmer(unittest.TestCase):
    def test_grade_final_answer_only(self):
        for answer, finish, expected in [
            ("東京。", "stop", True), ("東京都", "stop", True),
            ("京都", "stop", False), ("東京", "length", False), (None, "stop", False),
        ]:
            with self.subTest(answer=answer, finish=finish):
                client = mock.Mock()
                client.post.return_value.json.return_value = {
                    "choices": [{"message": {"content": answer, "reasoning_content": "private"},
                                 "finish_reason": finish}], "usage": {},
                }
                with mock.patch.dict(sys.modules, requests=client):
                    row = glimmer.generate("http://localhost", *glimmer.CASES[0])
                self.assertIs(row["passed"], expected)
                self.assertNotIn("private", str(row))

    def test_reject_changed_runtime_before_extracting(self):
        model = mock.Mock()
        model.stat.return_value.st_size = 17306324000
        client = mock.Mock()
        client.get.return_value.content = b"unexpected archive"
        with mock.patch.dict(sys.modules, requests=client, psutil=mock.Mock()), \
                mock.patch.object(glimmer.Path, "rglob", return_value=[model]), \
                mock.patch.object(glimmer.subprocess, "run") as extract:
            with self.assertRaisesRegex(ValueError, "runtime digest"):
                glimmer.run({})
            extract.assert_not_called()

    def test_staging_copies_tail_and_rejects_short_source(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = b"test" * (2 << 20) + b"tail"
            model = root / "model"
            model.write_bytes(data)
            with mock.patch.object(glimmer.shutil, "disk_usage", return_value=mock.Mock(free=2 << 30)):
                glimmer.stage_model(model, root / "target", len(data))
                self.assertEqual((root / "target").read_bytes(), data)
                digest = hashlib.sha256()
                glimmer.stage_model(model, root / "copy", len(data), digest)
                self.assertEqual(digest.digest(), hashlib.sha256(data).digest())
                with self.assertRaises(IOError):
                    glimmer.stage_model(model, root / "short", len(data) + 1)

    def test_t4_split_and_non_t4_rejection(self):
        t4 = "Tesla T4, 7.5, 15360, 580.178.04"
        with mock.patch.object(glimmer.subprocess, "check_output") as smi:
            smi.return_value = "0, " + t4
            self.assertEqual(glimmer.gpu_options({}), ["-ngl", "auto", "--fit", "on"])
            smi.return_value += "\n1, " + t4
            options = glimmer.gpu_options({})
            self.assertEqual(options[options.index("--tensor-split") + 1], "1,1")
            self.assertEqual(options[options.index("--device") + 1], "CUDA0,CUDA1")
            for rows in ("", "0, A100, 8.0, 40960, 580.178.04", "1, " + t4, "0, T4"):
                smi.return_value = rows
                with self.assertRaises(RuntimeError):
                    glimmer.gpu_options({})

    def test_offload_and_generation_activity_on_matching_device(self):
        log = ("load_tensors: offloaded 44/44 layers to GPU\n"
               "load_tensors:        CUDA0 model buffer size =  8123.75 MiB\n"
               "load_tensors:        CUDA1 model buffer size =  8300.00 MiB\n")
        samples = "0, 8500, 0\n0, 8520, 73\n1, 8765, 49\n1, N/A, N/A\n"
        report = {"gpu_inventory": ["T4", "T4"]}
        glimmer.gpu_evidence(report, log, samples)
        self.assertEqual(report["offloaded_layers"], [44, 44])
        self.assertEqual(report["model_buffers_mib"], {"CUDA0": 8123.75, "CUDA1": 8300.0})
        self.assertEqual(report["generation_peaks"]["0"],
                         dict(memory_mib=8520, utilization_percent=73, samples=2))
        self.assertTrue(report["gpu_activity"])
        self.assertTrue(report["gpu_placement_verified"])
        self.assertEqual(report["active_gpu_indices"], ["0", "1"])
        glimmer.gpu_evidence(report, "", samples)
        self.assertTrue(report["gpu_activity"])
        self.assertFalse(report["gpu_placement_verified"])
        for detail, rows in [(log, ""), ("", samples), (log, "2, 1234, 54"),
                             (log, "1, 2000, 0"), (log.replace("44/", "0/"), samples),
                             (log, "1, 1234, 60"), (log.replace("44/", "43/"), samples),
                             (log.replace("CUDA1", "CUDA2"), samples)]:
            glimmer.gpu_evidence(report, detail, rows)
            self.assertFalse(report["gpu_activity"] and report["gpu_placement_verified"])
        report["gpu_inventory"] = ["T4"]
        glimmer.gpu_evidence(report, log.replace("44/", "38/"), "0, 1234, 60")
        self.assertTrue(report["gpu_activity"] and report["gpu_placement_verified"])

    def test_cleanup_after_timeout(self):
        proc = mock.Mock()
        proc.wait.side_effect = [subprocess.TimeoutExpired("server", 15), 0]
        glimmer.stop_process(proc)
        proc.terminate.assert_called_once()
        proc.kill.assert_called_once()
        self.assertEqual(proc.wait.call_count, 2)

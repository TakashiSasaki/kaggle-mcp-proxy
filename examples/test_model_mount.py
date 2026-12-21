import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import model_mount


class MountTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "config.json").write_text('{"model_type":"fixture"}')
        (self.root / "tokenizer.json").write_text("{}")
        self.file = self.root / model_mount.WEIGHTS
        self.blocks = b"a" * 4096 + b"b" * 4096 + b"c" * 4096
        header = json.dumps({"x": {"data_offsets": [0, len(self.blocks)]}, "__metadata__": {}}).encode()
        self.data = len(header).to_bytes(8, "little") + header + self.blocks
        self.file.write_bytes(self.data)

    def test_samples_and_header(self):
        result = model_mount.probe(self.root, len(self.data))
        self.assertEqual(result["tensors"], 1)
        self.assertEqual(result["weight_bytes"], len(self.data))
        self.assertEqual(result["sample_sha256"], hashlib.sha256(self.blocks).hexdigest())
        self.assertNotIn("weight_sha256", result)

    def test_wrong_size_or_short_file(self):
        with self.assertRaisesRegex(ValueError, "size"):
            model_mount.probe(self.root, len(self.data) + 1)
        self.file.write_bytes(self.data[:-1])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            model_mount.probe(self.root, len(self.data) - 1)
        self.file.write_bytes(b"\xff" * 8192)
        with self.assertRaisesRegex(ValueError, "header"):
            model_mount.probe(self.root, 8192)

    def test_full_digest_includes_the_header(self):
        actual = model_mount.file_digest(self.file)
        self.assertEqual(actual, hashlib.sha256(self.data).hexdigest())
        self.assertNotEqual(actual, model_mount.probe(self.root, len(self.data))["sample_sha256"])

    def test_require_explicit_known_model(self):
        with mock.patch.dict(os.environ), mock.patch.object(model_mount, "INFERENCE_MODEL", "other"):
            with self.assertRaisesRegex(ValueError, "Choose"):
                model_mount.run({})

    def test_read_only_the_requested_mounts_before_imports(self):
        for model, count in [("qwen", 2), ("gemma", 1)]:
            with mock.patch.dict(os.environ), mock.patch.object(model_mount, "INFERENCE_MODEL", model), \
                    mock.patch.object(model_mount, "probe", side_effect=[{}] * (count - 1) + [OSError()]) as probe, \
                    mock.patch("builtins.print"):
                with self.assertRaises(OSError):
                    model_mount.run({"seconds": {}})
                self.assertEqual(probe.call_count, count)
                self.assertEqual(probe.call_args.args[0], Path("/kaggle/input/models") / model_mount.GEMMA)
                self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")

    def test_report_captures_failure_stage(self):
        def fail(report):
            with model_mount.timed(report, "test_probe"):
                raise ValueError("file not mounted")
        with mock.patch.object(model_mount, "RUN_ID", "sample-run"), \
                mock.patch.object(model_mount, "run", fail), \
                mock.patch("builtins.print") as out, mock.patch.object(Path, "write_bytes") as write:
            model_mount.main()
        raw = write.call_args.args[0]
        report = json.loads(raw)
        self.assertIs(report["success"], False)
        self.assertIs(report["gemma_inference"], False)
        self.assertEqual(report["stage"], "test_probe")
        self.assertIn("test_probe", report["seconds"])
        out.assert_called_with("RESULT", "sample-run", False, hashlib.sha256(raw).hexdigest(),
                               len(raw), flush=True)


if __name__ == "__main__":
    unittest.main()

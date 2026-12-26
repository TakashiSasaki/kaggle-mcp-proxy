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
                with self.assertRaises(IOError):
                    glimmer.stage_model(model, root / "short", len(data) + 1)

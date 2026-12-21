import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import e5_retrieval as e5
import qwen_generation as qwen


class ExperimentTests(unittest.TestCase):
    def test_tokens_and_mask(self):
        ids, mask = e5.batch()
        self.assertEqual(len(ids), len(e5.TEXTS))
        self.assertEqual(len(ids), len(mask))
        self.assertEqual(len({len(row) for row in ids}), 1)
        for x, m, tokens in zip(ids, mask, e5.TOKENS, strict=True):
            self.assertEqual(len(x), len(m))
            self.assertEqual(x[:sum(m)], tokens)
            self.assertTrue(all(t == 1 for t in x[sum(m):]))
            self.assertEqual(m, sorted(m, reverse=True))

    def test_retrieval_scores(self):
        scores = [[float(i == j) for i in range(4)] for j in (2, 0, 1)]
        self.assertEqual(e5.evaluate(scores), e5.EXPECTED)
        for bad in [[], scores[:1], [[math.nan] * 4] * 3, [[1.5] * 4] * 3]:
            with self.assertRaises(ValueError):
                e5.evaluate(bad)

    def test_scripts_write_failure_reports_without_a_run_id(self):
        for example in [qwen, e5]:
            with mock.patch("pathlib.Path.write_bytes") as write, mock.patch("builtins.print"):
                example.main()
                report = write.call_args.args[0].decode()
                self.assertIn('"success": false', report)
                self.assertIn('"error":', report)
                self.assertIn('"run_id":', report)

    def test_qwen_exact_answer(self):
        for answer in ["東京", "東京都。"]:
            self.assertTrue(qwen.correct(answer))
        for answer in ["京都", "東京ではない", "東京都と京都", "日本の首都は「東京」です。", ""]:
            self.assertFalse(qwen.correct(answer))

    def test_progress_for_slow_weight_reads(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch("builtins.print") as logged:
            path = Path(folder) / "demo.safetensors"
            data = b"w" * ((8 << 20) + 10)
            path.write_bytes(data)
            with mock.patch("time.monotonic", side_effect=[0, 16, 16, 17]):
                self.assertEqual(qwen.file_digest(path), hashlib.sha256(data).hexdigest())
            self.assertEqual(logged.call_count, 1)
            self.assertIn(8 << 20, logged.call_args.args)

    def test_jax_cpu_control_requires_explicit_selection(self):
        for target, backend in [("TpuV5E8", "tpu"), ("None", "cpu")]:
            with mock.patch.multiple(e5, RUN_ID="example-run", TARGET=target), \
                    mock.patch.object(e5, "jax_encoder", side_effect=RuntimeError("no driver")) as run, \
                    mock.patch("pathlib.Path.write_bytes") as write, mock.patch("builtins.print"):
                e5.main()
            self.assertEqual(run.call_count, 1)
            self.assertEqual(run.call_args.args[1], backend)
            self.assertIs(json.loads(write.call_args.args[0])["success"], False)

    def test_weight_shards_and_template(self):
        self.assertEqual(qwen.FILES.keys(), qwen.REVISIONS.keys())
        for size, count in [("0.6B", 7), ("1.7B", 9)]:
            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                expected = {}
                for name in qwen.COMMON | qwen.FILES[size]:
                    data = name.encode()
                    (root / name).write_bytes(data)
                    expected[name] = hashlib.sha256(data).hexdigest()
                self.assertEqual(len(expected), count)
                report = {}
                qwen.verify_model(report, root, expected)
                self.assertEqual(report["sha256"], expected)
                extra = root / "extra.safetensors"
                extra.write_bytes(b"extra")
                with self.assertRaisesRegex(ValueError, "Unexpected weight files"):
                    qwen.verify_model({}, root, expected)
                extra.unlink()
                (root / "tokenizer_config.json").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "tokenizer_config"):
                    qwen.verify_model({}, root, expected)

    def test_qwen_uses_verified_e5_ranking(self):
        result = dict(run_id="demo", success=True, texts=e5.TEXTS,
                      top=[2], scores=[[0.25, 0.1, 0.75, 0.5]])
        data = json.dumps(result).encode()
        with tempfile.TemporaryDirectory() as folder, mock.patch.multiple(
                qwen, E5_RUN_ID="demo", E5_SHA256=hashlib.sha256(data).hexdigest()):
            root = Path(folder)
            with self.assertRaisesRegex(ValueError, "one E5 result"):
                qwen.evidence({}, root)
            path = root / "result.json"
            path.write_bytes(data)
            report = {}
            prompts = qwen.evidence(report, root)
            self.assertIn("Tokyo", prompts["highest"])
            self.assertIn("Mars", prompts["lowest"])
            self.assertEqual(report["e5"]["best"], 2)
            with mock.patch.object(qwen, "E5_RUN_ID", "other"):
                with self.assertRaisesRegex(ValueError, "Unexpected E5 run"):
                    qwen.evidence({}, root)
            path.write_bytes(data + b" ")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                qwen.evidence({}, root)
            result["top"] = [0]
            broken = json.dumps(result).encode()
            path.write_bytes(broken)
            with mock.patch.object(qwen, "E5_SHA256", hashlib.sha256(broken).hexdigest()):
                with self.assertRaisesRegex(ValueError, "ranking"):
                    qwen.evidence({}, root)


if __name__ == "__main__":
    unittest.main()

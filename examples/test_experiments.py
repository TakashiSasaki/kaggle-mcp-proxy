import math
import unittest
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


if __name__ == "__main__":
    unittest.main()

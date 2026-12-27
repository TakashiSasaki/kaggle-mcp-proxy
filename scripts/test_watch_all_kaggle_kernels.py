import json
import unittest

from watch_all_kaggle_kernels import parse_json_list


class ParseJsonListTests(unittest.TestCase):
    def test_clean_json_list(self):
        payload = [{"ref": "user/nb-1"}]
        self.assertEqual(parse_json_list(json.dumps(payload)), payload)

    def test_strips_leading_warning_lines(self):
        stdout = (
            "Warning: Looks like you're using an outdated `kaggle` version "
            "(installed: 2.2.5), please consider upgrading to the latest version (2.2.6)\n"
            "\n"
            "Warning: Another notice\n"
            '[{"ref": "user/nb-2"}]\n'
        )
        self.assertEqual(parse_json_list(stdout), [{"ref": "user/nb-2"}])

    def test_rejects_invalid_or_non_list_output(self):
        with self.assertRaises(json.JSONDecodeError):
            parse_json_list("Warning: outdated\nnot json at all")
        with self.assertRaises(json.JSONDecodeError):
            parse_json_list("random error text")
        with self.assertRaises(ValueError):
            parse_json_list('{"error": "bad"}')


if __name__ == "__main__":
    unittest.main()

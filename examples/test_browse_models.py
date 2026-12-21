import contextlib
import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import browse_models as client


class BrowseModels(unittest.TestCase):
    def test_one_page_arguments(self):
        self.assertEqual(client.arguments([]), {})
        self.assertEqual(client.arguments(["--owner", "qwen-lm", "--search", "Qwen",
                                           "--sort-by", "DownloadCount", "--page-size", "4"]),
                         dict(owner="qwen-lm", search="Qwen", sort_by="DownloadCount", page_size=4))
        self.assertEqual(client.arguments(["--model-source", "a/b/transformers/v/1",
                                           "--page-token", "next"]),
                         dict(model_source="a/b/transformers/v/1", page_token="next"))

    def test_structured_reply_appears_once(self):
        for field in ("models", "variations", "files"):
            data = {field: [], "has_more": False}
            reply = SimpleNamespace(structured_content=data, is_error=False, content=[])
            code, text = client.parse_reply(reply)
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(text), data)

    def test_error_exit_codes(self):
        for kind, code in (("model_consent_required", 4), ("model_not_found", 2),
                           ("invalid_arguments", 2), ("upstream_unavailable", 2)):
            data = {"error_kind": kind, "error": "check input"}
            for structured in (data, None, {"error_code": "generic"}):
                reply = SimpleNamespace(structured_content=structured, is_error=True,
                                        content=[SimpleNamespace(text=json.dumps(data))])
                rc, text = client.parse_reply(reply)
                self.assertEqual(rc, code)
                self.assertEqual(json.loads(text), data)

    def test_unexpected_or_large(self):
        for data in ({"opaque": 1}, {"files": ["x" * 8192]}, {"models": ["語" * 4096]}):
            with self.assertRaises(ValueError):
                client.parse_reply(SimpleNamespace(structured_content=data, is_error=False))

    def test_transport_failure_is_bounded(self):
        buf = io.StringIO()
        with patch.object(client, "read_page", AsyncMock(side_effect=OSError("private-marker"))) as read:
            with contextlib.redirect_stdout(buf):
                self.assertEqual(client.main(["--model", "a/b"]), 2)
            read.assert_awaited_once_with({"model": "a/b"})
        self.assertEqual(json.loads(buf.getvalue())["error_kind"], "catalog_unavailable")
        self.assertNotIn("private-marker", buf.getvalue())

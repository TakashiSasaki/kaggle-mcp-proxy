import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import record_runs


class RecordTests(unittest.IsolatedAsyncioTestCase):
    async def test_queue_record_and_source_mismatch(self):
        request = dict(run_id="example-1", code="print(1)")
        calls = []

        async def read(name, **args):
            calls.append(name)
            return dict(receipt=dict(run_id="example-1", notebook="owner/slug", version_number=1,
                                     state="submitted", source_sha256=hashlib.sha256(b"print(1)").hexdigest()),
                        observation=dict(kernel="owner/slug/1", scheduler_status="QUEUED",
                                         source_match=True, settings_match=True, metadata_verified=True))

        row = await record_runs.observe(request, read)
        self.assertEqual(row["exit_code"], 3)
        request["code"] = "print(2)"
        other = await record_runs.observe(request, read)
        self.assertEqual(other["exit_code"], 2)
        self.assertEqual(calls, ["local_batch_lookup"] * 2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "history.jsonl"
            for item in (row, other):
                record_runs.save(path, item)
            self.assertEqual(path.stat().st_mode & 0o077, 0)
            self.assertEqual([json.loads(x) for x in path.read_text().splitlines()], [row, other])

    async def test_no_transport_detail(self):
        async def fail(*args, **kwargs):
            raise RuntimeError("private-link")
        row = await record_runs.observe(dict(run_id="example-1", code="pass"), fail)
        self.assertEqual(row["exit_code"], 2)
        self.assertNotIn("private-link", str(row))

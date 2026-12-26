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

    async def test_polls_only_an_exact_verified_queue_and_rechecks_transitions(self):
        job = dict(run_id="example-1", code="print(1)")
        kernel = "owner/slug/1"
        state = "QUEUED"
        version = kernel
        verified = True
        calls, checkpoints = [], {}

        async def read(name, **args):
            calls.append(name)
            if name == "local_kernel_status":
                self.assertEqual(args, dict(kernel=kernel))
                return dict(kernel=version, scheduler_status=state, terminal=state == "ERROR",
                            raw_output="private-output", stderr="private-stderr")
            self.assertEqual(name, "local_batch_lookup")
            return dict(receipt=dict(run_id=job["run_id"], notebook="owner/slug", version_number=1,
                                     state="submitted", source_sha256=hashlib.sha256(job["code"].encode()).hexdigest(),
                                     updated_at="2026-01-01T00:00:00Z"),
                        observation=dict(kernel=kernel, scheduler_status=state, inputs_match=verified,
                                         terminal=state == "ERROR", metadata_verified=verified,
                                         source_match=True, settings_match=True))

        first = await record_runs.poll(job, checkpoints, read)
        self.assertTrue(first["detail"]["metadata_verified"])
        for _ in range(2):
            row = await record_runs.poll(job, checkpoints, read)
            self.assertTrue(row["status_only"])
            self.assertEqual(row["exit_code"], 3)
            self.assertIsNone(row["observation"]["metadata_verified"])
            self.assertEqual(row["detail"]["last_metadata_check_at"], first["detail"]["timing"]["observed_at"])
            self.assertNotIn("private-", json.dumps(row))
        self.assertEqual(calls, ["local_batch_lookup", "local_kernel_status", "local_kernel_status"])
        version = "owner/slug/2"
        await record_runs.poll(job, checkpoints, read)
        self.assertEqual(calls[-2:], ["local_kernel_status", "local_batch_lookup"])
        version = kernel
        state = "RUNNING"
        self.assertEqual((await record_runs.poll(job, checkpoints, read))["exit_code"], 3)
        self.assertEqual(calls[-2:], ["local_kernel_status", "local_batch_lookup"])
        self.assertFalse(checkpoints)
        state, verified = "QUEUED", False
        await record_runs.poll(job, checkpoints, read)
        self.assertFalse(checkpoints)
        verified = True
        await record_runs.poll(job, checkpoints, read)
        state = "ERROR"
        self.assertEqual((await record_runs.poll(job, checkpoints, read))["exit_code"], 1)
        self.assertEqual(calls[-2:], ["local_kernel_status", "local_batch_lookup"])
        self.assertFalse(checkpoints)

    async def test_status_exception_forgets_checkpoint_and_changed_script_forces_lookup(self):
        job = dict(run_id="example-1", code="pass")
        prior = dict(kernel="owner/test/1", source_sha256=hashlib.sha256(b"pass").hexdigest())
        checkpoints = {job["run_id"]: prior}
        calls = []

        async def fail(name, **args):
            calls.append(name)
            raise TimeoutError("private-endpoint")

        result = await record_runs.poll(job, checkpoints, fail)
        self.assertEqual(result["exit_code"], 2)
        self.assertNotIn("private-endpoint", str(result))
        self.assertFalse(checkpoints)
        await record_runs.poll(job, checkpoints, fail)
        checkpoints[job["run_id"]] = prior
        await record_runs.poll(dict(job, code="changed"), checkpoints, fail)
        self.assertEqual(calls, ["local_kernel_status", "local_batch_lookup", "local_batch_lookup"])
        self.assertFalse(checkpoints)

    async def test_status_complete_cannot_bypass_reverification(self):
        job = dict(run_id="example-1", code="pass")
        kernel, rid = "owner/slug/1", job["run_id"]
        digest = hashlib.sha256(b"pass").hexdigest()
        prior = dict(kernel=kernel, source_sha256=digest)
        calls = []

        async def read(name, **args):
            calls.append(name)
            if name == "local_kernel_status":
                return dict(kernel=kernel, scheduler_status="COMPLETE", terminal=True)
            if name == "local_batch_lookup":
                return dict(receipt=dict(run_id=rid, state="submitted", notebook="owner/slug",
                                         version_number=1, source_sha256=digest),
                            observation=dict(source_match=matches, settings_match=True, inputs_match=True,
                                             metadata_verified=matches, kernel=kernel,
                                             scheduler_status="COMPLETE", terminal=True))
            if name == "local_kernel_logs":
                return dict(kernel=kernel, logs=f"RESULT {rid} True {'a' * 64} 143")
            self.assertEqual(name, "local_kernel_result")
            self.assertEqual(args["expected_sha256"], "a" * 64)
            return dict(kernel=kernel, run_id_checked=True, sha256_checked=True, bytes=143, sha256="a" * 64,
                        report=dict(run_id=rid, success=True))

        for matches in (True, False):
            calls.clear()
            checkpoints = {rid: prior}
            row = await record_runs.poll(job, checkpoints, read)
            self.assertFalse(checkpoints)
            self.assertEqual(row["exit_code"], 0 if matches else 2)
            self.assertEqual(calls, ["local_kernel_status", "local_batch_lookup"] +
                             (["local_kernel_logs", "local_kernel_result"] if matches else []))

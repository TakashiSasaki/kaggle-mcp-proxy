import unittest

from check_run import Inconclusive, inspect, logged_digest


class CheckRunTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.seen = []
        self.digest = "c" * 64
        self.kernel = "owner/experiment/1"
        self.obs = dict(kernel=self.kernel, source_match=True, settings_match=True, metadata_verified=True,
                        scheduler_status="COMPLETE", terminal=True)
        self.receipt = dict(run_id="job-2026", state="submitted", notebook="owner/experiment", version_number=1)
        self.output = dict(kernel=self.kernel, sha256=self.digest, bytes=207, run_id_checked=True,
                           sha256_checked=True, report=dict(run_id="job-2026", success=True))
        self.logs = f"RESULT job-2026 True {self.digest} 207\\n"

    async def read(self, name, **args):
        self.seen.append(name)
        if name == "local_batch_lookup":
            return dict(observation=self.obs, receipt=self.receipt)
        self.assertEqual(args["kernel"], self.kernel)
        if name == "local_kernel_status":
            return self.obs
        if name == "local_kernel_logs":
            self.assertEqual(args["mode"], "persisted")
            return dict(logs=self.logs)
        if name == "local_kernel_result":
            self.assertEqual(args["expected_run_id"], "job-2026")
            self.assertEqual(args["expected_sha256"], self.digest)
            return self.output
        self.fail("Unexpected tool " + name)

    async def test_verify_from_logs(self):
        status, detail = await inspect(self.read, "job-2026")
        self.assertEqual(status, 0)
        self.assertTrue(detail["report_success"])
        self.assertNotIn("untrusted_report", detail)
        self.assertEqual(self.seen, ["local_batch_lookup", "local_kernel_logs", "local_kernel_result"])

    async def test_explicit_reference_and_digest(self):
        status, detail = await inspect(self.read, "job-2026", self.kernel, self.digest, True)
        self.assertEqual(status, 0)
        self.assertIsNone(detail["metadata_verified"])
        self.assertEqual(detail["untrusted_report"], self.output["report"])
        self.assertEqual(self.seen, ["local_kernel_status", "local_kernel_result"])

    async def test_only_read_output_when_complete(self):
        for state, code in [("QUEUED", 3), ("RUNNING", 3), ("UNKNOWN", 2), ("ERROR", 1),
                            ("CANCEL_REQUESTED", 3), ("CANCEL_ACKNOWLEDGED", 1)]:
            self.obs.update(scheduler_status=state, terminal=(code == 1))
            self.assertEqual((await inspect(self.read, "job-2026"))[0], code)
        self.assertEqual(set(self.seen), {"local_batch_lookup"})

    async def test_exact_reference_required(self):
        with self.assertRaises(Inconclusive):
            await inspect(self.read, "job-2026", "owner/experiment")
        self.assertFalse(self.seen)
        self.receipt["version_number"] = 2
        with self.assertRaises(Inconclusive):
            await inspect(self.read, "job-2026")
        self.assertEqual(self.seen, ["local_batch_lookup"])

    async def test_no_false_positive_on_verdict_or_metadata(self):
        self.obs["source_match"] = False
        with self.assertRaises(Inconclusive):
            await inspect(self.read, "job-2026")
        self.obs.update(source_match=True, metadata_verified=False)
        self.assertEqual((await inspect(self.read, "job-2026"))[0], 2)
        self.obs.update(metadata_verified=True)
        self.receipt["state"] = "outcome_unknown"
        self.assertEqual((await inspect(self.read, "job-2026"))[0], 2)
        self.receipt["state"] = "submitted"
        self.output["report"]["success"] = False
        with self.assertRaises(Inconclusive):
            await inspect(self.read, "job-2026")
        self.logs = self.logs.replace("True", "False")
        self.assertEqual((await inspect(self.read, "job-2026"))[0], 1)
        self.output["run_id_checked"] = False
        with self.assertRaises(Inconclusive):
            await inspect(self.read, "job-2026")

    def test_reject_missing_or_ambiguous_log_line(self):
        for logs in ["", self.logs.replace("job-2026", "job-20260"),
                     self.logs + " " + self.logs.replace("207", "208")]:
            with self.assertRaises(Inconclusive):
                logged_digest("job-2026", logs)

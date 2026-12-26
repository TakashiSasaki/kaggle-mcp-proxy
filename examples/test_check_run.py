import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from check_run import Inconclusive, inspect, logged_digest, timing


class CheckRunTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.seen = []
        self.digest = "c" * 64
        self.kernel = "owner/experiment/1"
        self.log_kernel = self.kernel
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
            return dict(kernel=self.log_kernel, logs=self.logs)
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

    async def test_reject_another_log_version_before_reading_result(self):
        self.log_kernel = "owner/experiment/2"
        with self.assertRaisesRegex(Inconclusive, "Log version"):
            await inspect(self.read, "job-2026")
        self.assertEqual(self.seen, ["local_batch_lookup", "local_kernel_logs"])

    async def test_script_hash_is_separate_from_result_hash(self):
        self.receipt["source_sha256"] = "b" * 64
        with self.assertRaisesRegex(Inconclusive, "Script hash"):
            await inspect(self.read, "job-2026", source_sha256=self.digest)
        self.assertEqual(self.seen, ["local_batch_lookup"])
        self.obs.update(settings_match=False)
        code, data = await inspect(self.read, "job-2026", source_sha256="B" * 64)
        self.assertEqual(code, 2)
        self.assertTrue(data["source_sha256_checked"])
        self.assertFalse(data["metadata_verified"])

    def test_observed_queued_and_script_start_are_different_measurements(self):
        ack = "2025-12-21T08:48:24+09:00"
        now = datetime(2025, 12, 21, 3, 58, 41, tzinfo=timezone.utc)
        q = timing("QUEUED", now, ack, "caller")
        self.assertEqual(q["seconds_at_queued_observation"], 15017)
        self.assertNotIn("seconds_to_script_start", q)
        for state in ("RUNNING", "ERROR", "COMPLETE", "CANCEL_REQUESTED"):
            data = timing(state, now, ack, "caller")
            self.assertNotIn("seconds_to_script_start", data)
            self.assertNotIn("seconds_at_queued_observation", data)
        data = timing("COMPLETE", now, ack, "caller", "2025-12-20T23:48:27.250Z")
        self.assertEqual(data["seconds_to_script_start"], 3.25)
        self.assertNotIn("seconds_at_queued_observation", data)

    async def test_receipt_or_caller_timing_and_no_inference_from_an_intent(self):
        ack = "2020-12-20T23:48:24.283123456Z"
        self.receipt.update(updated_at=ack)
        self.output["report"]["started"] = "2020-12-20T23:48:27Z"
        for args, source in [({}, "receipt"), (dict(kernel=self.kernel, acknowledged_at=ack), "caller")]:
            code, data = await inspect(self.read, "job-2026", **args)
            self.assertEqual(code, 0)
            self.assertEqual(data["timing"]["acknowledgement_source"], source)
            self.assertEqual(data["timing"]["seconds_to_script_start"], 2.717)
        self.receipt["state"] = "outcome_unknown"
        code, data = await inspect(self.read, "job-2026")
        self.assertEqual(code, 2)
        self.assertNotIn("acknowledged_at", data["timing"])
        self.assertNotIn("seconds_to_script_start", data["timing"])

    def test_invalid_or_reversed_times_never_imply_a_duration(self):
        now = datetime(2025, 12, 31, tzinfo=timezone.utc)
        ack = "2025-12-21T23:48:24Z"
        for started in ["2025-12-20T16:00:00Z", "2026-01-01T00:00:00Z"]:
            result = timing("COMPLETE", now, ack, "caller", started)
            self.assertTrue(result["clock_order_inconsistent"])
            self.assertNotIn("seconds_to_script_start", result)
        for invalid in [None, 42, {}, "secret", "2025-02-30T12:14:21Z", "2025-12-21T23:48:24",
                        "2025-12-21T23:48:24+00:60", "2025-12-21T23:48:24+25:00"]:
            result = timing("COMPLETE", now, ack, "caller", invalid)
            self.assertNotIn("script_started_at", result)
            self.assertNotIn("seconds_to_script_start", result)

    async def test_invalid_request_checks_do_not_contact_the_server(self):
        ack = "2025-01-01T00:00:00Z"
        for args in [dict(acknowledged_at=ack), dict(acknowledged_at="yesterday", kernel=self.kernel),
                     dict(source_sha256="bad"), dict(source_sha256="a"*64, kernel=self.kernel)]:
            with self.assertRaises(Inconclusive):
                await inspect(self.read, "job-2026", **args)
        self.assertEqual(self.seen, [])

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

    def input_file(self, directory, label, success):
        summary = dict(kernel=f"owner/{label}/2", run_id=f"parent-{label}", sha256=label * 64,
                       scheduler_status="COMPLETE", report_success=success)
        file = Path(directory) / f"{label}.json"
        file.write_text(json.dumps(summary))
        mount = dict(path=f"/kaggle/input/notebooks/owner/{label}/result.json",
                     run_id=summary["run_id"], sha256=summary["sha256"], success=success)
        return file, mount

    async def test_paired_check_never_promotes_the_version(self):
        with tempfile.TemporaryDirectory() as folder:
            file, parent = self.input_file(folder, "a", True)
            del parent["success"]
            self.output["report"]["e5"] = parent
            self.obs.update(metadata_verified=False, kernel_sources_without_version=["owner/a"],
                            inputs_match_without_kernel_versions=True)
            code, result = await inspect(self.read, "job-2026", input_records=[file])
            self.assertEqual(code, 2)
            self.assertTrue(result["input_records_match"])
            self.assertFalse(result["metadata_verified"])
            self.assertEqual(self.seen, ["local_batch_lookup", "local_kernel_logs", "local_kernel_result"])
            self.obs["kernel_sources_without_version"] = ["owner/extra"]
            code, result = await inspect(self.read, "job-2026", input_records=[file])
            self.assertEqual(code, 2)
            self.assertFalse(result["input_records_match"])

    async def test_aggregate_includes_unsuccessful_model_outputs(self):
        with tempfile.TemporaryDirectory() as folder:
            a, first = self.input_file(folder, "a", True)
            b, second = self.input_file(folder, "b", False)
            self.output["report"]["inputs"] = {"first": first, "second": second}
            code, result = await inspect(self.read, "job-2026", input_records=[b, a])
            self.assertEqual(code, 0)
            self.assertEqual(result["input_record_count"], 2)
            for records in [[a], [a, a], [a, Path(folder) / "absent"]]:
                code, result = await inspect(self.read, "job-2026", input_records=records)
                self.assertEqual(code, 2)
                self.assertFalse(result["input_records_match"])
            for change in [dict(path=first["path"]), dict(path=str(b)), dict(run_id="wrong"),
                           dict(sha256="c" * 64), dict(success=0), dict(success=True)]:
                self.output["report"]["inputs"]["second"] = second | change
                code, result = await inspect(self.read, "job-2026", input_records=[a, b])
                self.assertEqual(code, 2)
                self.assertFalse(result["input_records_match"])
                self.assertTrue(result["report_success"])

    async def test_invalid_parent_record_or_ambiguous_report(self):
        with tempfile.TemporaryDirectory() as folder:
            path, parent = self.input_file(folder, "a", False)
            self.output["report"]["e5"] = parent
            source = json.loads(path.read_text())
            for change in [{}, dict(report_success=True, kernel="owner/a"),
                           dict(report_success=True, scheduler_status="QUEUED")]:
                path.write_text(json.dumps(source | change))
                code, result = await inspect(self.read, "job-2026", input_records=[path])
                self.assertEqual(code, 2)
                self.assertFalse(result["input_records_match"])
            path.write_text(json.dumps(source | dict(report_success=True)))
            self.output["report"]["inputs"] = {}
            code, result = await inspect(self.read, "job-2026", input_records=[path])
            self.assertEqual(code, 2)
            self.assertFalse(result["input_records_match"])

    def test_reject_missing_or_ambiguous_log_line(self):
        for logs in ["", self.logs.replace("job-2026", "job-20260"),
                     self.logs + " " + self.logs.replace("207", "208")]:
            with self.assertRaises(Inconclusive):
                logged_digest("job-2026", logs)

    async def test_worker_duration_is_separate_from_receipt_age(self):
        self.receipt["updated_at"] = "2020-12-20T23:48:24Z"
        self.output["report"].update(started="2020-12-22T15:25:35+09:00", finished="2020-12-22T06:26:26Z")
        code, detail = await inspect(self.read, "job-2026")
        self.assertEqual(code, 0)
        self.assertEqual(detail["timing"]["seconds_to_script_start"], 110231)
        self.assertEqual(detail["timing"]["script_seconds"], 51)
        _, direct = await inspect(self.read, "job-2026", kernel=self.kernel)
        self.assertNotIn("seconds_to_script_start", direct["timing"])
        self.assertEqual(direct["timing"]["script_seconds"], 51)
        self.output["report"]["finished"] = "2020-12-20T01:02:03Z"
        _, reversed_time = await inspect(self.read, "job-2026")
        self.assertTrue(reversed_time["timing"]["clock_order_inconsistent"])
        self.assertNotIn("script_seconds", reversed_time["timing"])
        self.assertNotIn("seconds_to_script_start", reversed_time["timing"])

import ast
import base64
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import run_interactive as live
import run_tasks as tasks
import stage_tasks as stage
import task_worker as worker

RUN = "demo-run-012345"
SLUG = "example/my-private-script"
DATASET = "example/my-inputs"
AUTHOR = ["Test User", "test@example.com"]


def config(job):
    return ast.literal_eval(ast.parse(job["code"]).body[-1].value.args[0])


class TaskTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.inputs = self.root / "inputs"
        shutil.copytree(tasks.DEMO, self.inputs)
        self.files = tasks.manifest(self.inputs)

    def test_task_data_matched_before_inference(self):
        jobs = dict(worker.read_tasks(self.inputs, self.files))
        self.assertEqual(set(jobs), set(tasks.KEY))
        self.assertIn("Q42,19", jobs["sum"])
        self.assertIn("255", jobs["binary"])
        self.assertEqual(worker.sha(json.dumps(self.files, sort_keys=True).encode()), tasks.DEMO_SHA)
        path = self.inputs / "levels.bin"
        path.write_bytes(bytes(8))
        with self.assertRaisesRegex(ValueError, "Changed input"):
            worker.read_tasks(self.inputs, self.files)
        path.unlink()
        path.symlink_to(tasks.DEMO / "levels.bin")
        with self.assertRaises(ValueError):
            tasks.manifest(self.inputs)
        with self.assertRaisesRegex(ValueError, "Input size"):
            worker.read_tasks(self.inputs, self.files)

    def test_ambiguous_untrusted_input_rejected(self):
        path = self.inputs / "tasks.jsonl"
        row = path.read_text().splitlines()[0]
        for invalid in [row + "\n" + row, row.replace("extract", "live"), row.replace("extract", "--cmd"),
                        row.replace("brief.txt", "../outside"), row.replace("brief.txt", "tasks.jsonl"),
                        '{"id":"other",' + row[1:], row.replace("prompt", "command"),
                        row.replace("brief.txt", "unknown"), "", row.replace("会議", "x" * 2050)]:
            path.write_text(invalid or "\n")
            with self.subTest(invalid=invalid[:50]), self.assertRaises(ValueError):
                worker.read_tasks(self.inputs, tasks.manifest(self.inputs))

    def test_prepare_batch_and_interactive_shapes(self):
        for engine, shape in [("qwen-cpu", "None"), ("glimmer-t4", "NvidiaTeslaT4")]:
            job, create = tasks.prepare_tasks(engine, SLUG, DATASET, RUN, tasks.DEMO, tasks.KEY)
            self.assertEqual(job["machine_shape"], shape)
            self.assertEqual(job["enable_internet"], engine == "glimmer-t4")
            self.assertEqual(job["expected_files"], self.files)
            self.assertEqual(job["session_note"], tasks.NOTE)
            self.assertEqual(create.get("machineShapeNullable", "None"), shape)
            self.assertIsNotNone(config(job)["note_digest"])
            self.assertNotIn("KAGGLE_MCP_GITHUB", job["code"])
            job, create = tasks.prepare_tasks(engine, None, DATASET, RUN, self.inputs, {})
            self.assertFalse(create)
            self.assertIsNone(config(job)["note_digest"])
            self.assertEqual(set(job), {"run_id", "owner", "code", "machine_shape", "timeout_seconds",
                                        "model_sources", "dataset_sources", "enable_internet"})
            self.assertEqual(job["dataset_sources"], [DATASET])
            self.assertEqual(job["owner"], "example")
            self.assertEqual(job["machine_shape"], shape)

    def test_withhold_task_key_including_demo_and_live_probe(self):
        for notebook in [None, SLUG]:
            job, _ = tasks.prepare_tasks("qwen-cpu", notebook, DATASET, RUN, tasks.DEMO, {}, withhold_key=True)
            self.assertEqual(config(job)["expected"], {})
            self.assertNotIn("K9Z7", job["code"])
            self.assertNotIn("Q42", job["code"])
            if notebook:
                self.assertEqual(job["session_note"], tasks.NOTE)
        with self.assertRaises(ValueError):
            tasks.prepare_tasks("qwen-cpu", SLUG, DATASET, RUN, tasks.DEMO, tasks.KEY, withhold_key=True)

    def test_separate_live_prompt_and_no_secret_in_request(self):
        text = "What is the time in this note? 17:30"
        job, _ = tasks.prepare_tasks("qwen-cpu", SLUG, DATASET, RUN, self.inputs, {}, live_prompt=text)
        self.assertNotIn(text, job["code"])
        self.assertEqual(config(job)["note_digest"], worker.sha(text.encode()))
        self.assertEqual(job["session_note"], text)
        job, _ = tasks.prepare_tasks("qwen-cpu", SLUG, DATASET, RUN, self.inputs, {}, demo_note=False)
        self.assertNotIn("session_note", job)
        with self.assertRaises(ValueError):
            tasks.prepare_tasks("qwen-cpu", SLUG, DATASET, RUN, self.inputs, {}, live_prompt="a" * 2049)
        for mode in ["branch", "draft-pr"]:
            with self.assertRaises(ValueError):
                tasks.prepare_tasks("qwen-cpu", SLUG, DATASET, RUN, self.inputs, tasks.KEY, AUTHOR, mode)
            with self.assertRaises(ValueError):
                tasks.prepare_tasks("qwen-cpu", SLUG, DATASET, RUN, tasks.DEMO, tasks.KEY, AUTHOR, mode, text)
            job, _ = tasks.prepare_tasks("qwen-cpu", SLUG, DATASET, RUN, tasks.DEMO, tasks.KEY, AUTHOR, mode)
            self.assertEqual(config(job)["submission"], mode)
            self.assertTrue(job["enable_internet"])
            self.assertIn("KAGGLE_MCP_GITHUB", job["code"])

    def test_dataset_privacy_metadata_and_cpu_quota(self):
        job, create = tasks.prepare_tasks("qwen-cpu", SLUG, DATASET, RUN, self.inputs, {})
        meta = dict(id=SLUG, is_private=True, kernel_type="script", language="python",
                    model_sources=job["model_sources"], dataset_sources=[DATASET])
        info = dict(ref=DATASET, is_private=True, current_version_number=1)
        files = dict(dataset_files=[dict(name=n, total_bytes=str(v["size"])) for n, v in self.files.items()])
        with mock.patch.object(live, "call") as rpc:
            rpc.side_effect = [None, meta, {"status": "READY"}, info, files]
            self.assertIsNone(live.preflight(job, create))
            self.assertFalse(any(c.args[0] == "get_accelerator_quota" for c in rpc.call_args_list))
            for items in [[dict(meta, dataset_sources=[])], [meta, {"status": "PROCESSING"}],
                          [meta, {"status": "READY"}, dict(info, is_private=False)],
                          [meta, {"status": "READY"}, dict(info, current_version_number=2)],
                          [meta, {"status": "READY"}, info, dict(files, next_page_token="more")],
                          [meta, {"status": "READY"}, info, {"dataset_files": files["dataset_files"][:-1]}]]:
                rpc.side_effect = [None, *items]
                with self.assertRaises(ValueError):
                    live.preflight(job, create)

    def test_jupyter_new_file_only(self):
        client = mock.Mock()
        event = mock.Mock()
        base = "https://test.kaggle.net/x/api/kernels"
        job = dict(session_note=tasks.NOTE, run_id=RUN)
        client.get.return_value.status_code = 200
        with self.assertRaises(ValueError):
            live.upload_note(client, base, job, event)
        client.put.assert_not_called()
        client.get.return_value.status_code = 404
        client.put.return_value.status_code = 201
        live.upload_note(client, base, job, event)
        args, kw = client.put.call_args
        self.assertEqual(args[0], "https://test.kaggle.net/x/api/contents/" + RUN + ".txt")
        self.assertEqual(base64.b64decode(kw["json"]["content"]).decode(), tasks.NOTE)
        self.assertIs(kw["allow_redirects"], False)
        self.assertNotIn(tasks.NOTE, str(event.mock_calls))
        client.put.return_value.status_code = 302
        with self.assertRaises(ValueError):
            live.upload_note(client, base, job, event)

    def test_grades_are_independent_of_generation_and_use_only_final_answers(self):
        for final, finish, expected, verdict in [
                ("OSAKA。", "stop", {"a": ["Osaka"]}, True),
                ("Osaka", "length", {"a": ["Osaka"]}, False),
                ("Osaka city", "stop", {"a": ["Osaka"]}, False),
                ("ungraded", "stop", {}, None)]:
            def one_run(_, __, report):
                report.update(model_loads=1, generation_completed=True,
                              results=[dict(question="private", answer=final, finish=finish)])

            report = {}
            cfg = dict(engine="qwen-cpu", model_code="def cpu_profile(): return {}", expected=expected)
            with mock.patch.object(worker, "qwen", side_effect=one_run):
                worker.infer([("a", "private")], cfg, report)
            self.assertTrue(report["generation_completed"])
            self.assertIs(report["answers_correct"], verdict)
            self.assertNotIn("question", report["results"][0])
            self.assertEqual(report["tasks_graded"], len(expected))

    def test_preflight_and_upload_cover_exactly_referenced_files(self):
        args = stage.upload_args("example", RUN, self.inputs, self.files)
        self.assertEqual(args["file_count"], 5)
        for item in args["files"]:
            self.assertEqual(base64.b64decode(item["content"]), (self.inputs / item["name"]).read_bytes())
        lines = sorted(f["sha256"] + "  " + f["name"] + "\n" for f in args["files"])
        ref = "example/mcp-inputs-" + worker.sha(("example/" + RUN).encode())[:24]
        receipt = dict(upload_id=RUN, file_count=5, input_bytes=1002, state="submitted", dataset=ref,
                       manifest_sha256=worker.sha("".join(lines).encode()))
        self.assertEqual(stage.verify_receipt("example", RUN, receipt, self.files), ref)
        with self.assertRaises(ValueError):
            stage.verify_receipt("example", RUN, dict(receipt, file_count=4), self.files)
        (self.inputs / "unrelated.txt").write_text("exclude this file")
        with self.assertRaises(ValueError):
            stage.upload_args("example", RUN, self.inputs, tasks.manifest(self.inputs))

    def test_temporary_visibility_failure_only_repeats_verification_reads(self):
        files = dict(dataset_files=[dict(name=n, total_bytes=str(v["size"])) for n, v in self.files.items()])
        info = dict(ref=DATASET, is_private=True, current_version_number=1)
        event = mock.Mock()
        with mock.patch.object(live, "call") as rpc, mock.patch.object(stage.time, "sleep") as delay:
            rpc.side_effect = [json.JSONDecodeError("private-detail", "private-detail", 0),
                               {}, dict(status="PROCESSING"), dict(status="READY"), info, files]
            stage.check_ready(DATASET, self.files, event)
            self.assertEqual(delay.call_args_list, [mock.call(2), mock.call(4), mock.call(8)])
            self.assertEqual([c.args[0] for c in rpc.call_args_list],
                             ["get_dataset_status"] * 4 + ["get_dataset_info", "list_dataset_files"])
            self.assertNotIn("private-detail", str(event.mock_calls))
            rpc.side_effect = [dict(status="READY"), dict(info, is_private=False)]
            with self.assertRaises(ValueError):
                stage.check_ready(DATASET, self.files, event)
            rpc.side_effect = [dict(status="FAILED")]
            with self.assertRaises(ValueError):
                stage.check_ready(DATASET, self.files, event)
            rpc.side_effect = [dict(status="PROCESSING")] * 6
            with self.assertRaises(TimeoutError):
                stage.check_ready(DATASET, self.files, event)

    def test_stage_quicksave_and_lost_reply(self):
        output = self.root / "staged"
        def ready(ref, files, event):
            event("dataset_verified")
        with mock.patch.object(stage, "check_ready", side_effect=ready), mock.patch.object(live, "call") as rpc:
            rpc.side_effect = [TimeoutError()]
            with self.assertRaises(TimeoutError):
                stage.stage("example", "qwen-cpu", self.inputs, output, DATASET)
            script = json.loads((output / "script.json").read_bytes())["request"]
            self.assertEqual(script["kernelExecutionTypeNullable"], "QuickSave")
            self.assertEqual(script["datasetDataSources"], [DATASET])
            self.assertTrue(script["isPrivateNullable"])
            self.assertFalse(script["enableInternetNullable"])
            self.assertEqual([c.args[0] for c in rpc.call_args_list], ["save_notebook"])
            with self.assertRaises(FileExistsError):
                stage.stage("example", "qwen-cpu", self.inputs, output, DATASET)
            self.assertEqual(rpc.call_count, 1)
            self.assertEqual((output / "script.json").stat().st_mode & 0o777, 0o600)
            with mock.patch.object(stage, "confirm_script") as confirm:
                result = stage.stage("example", "qwen-cpu", self.inputs, output, DATASET, resume=True)
                confirm.assert_called_once_with(script)
                self.assertEqual(result["notebook"], script["slugNullable"])
                self.assertEqual(rpc.call_count, 1)
                with self.assertRaises(ValueError):
                    stage.stage("example", "glimmer-t4", self.inputs, output, DATASET, resume=True)
            (output / "script.json").unlink()
            with self.assertRaises(ValueError):
                stage.stage("example", "qwen-cpu", self.inputs, output, DATASET, resume=True)
            self.assertEqual(rpc.call_count, 1)

    def test_lost_upload_reply_resolved_without_duplicate_create(self):
        args = stage.upload_args("example", RUN, self.inputs, self.files)
        lines = sorted(f["sha256"] + "  " + f["name"] + "\n" for f in args["files"])
        ref = "example/mcp-inputs-" + worker.sha(("example/" + RUN).encode())[:24]
        receipt = dict(upload_id=RUN, file_count=5, input_bytes=1002, state="submitted", dataset=ref,
                       manifest_sha256=worker.sha("".join(lines).encode()))
        output = self.root / "new"
        writes = []

        def rpc(name, **kw):
            if name == "local_dataset_create":
                writes.append(name)
                raise TimeoutError("ambiguous upload")
            if name == "local_dataset_lookup":
                self.assertEqual(kw, {"upload_id": RUN})
                return dict(receipt=receipt)
            if name == "save_notebook":
                writes.append(name)
                return dict(version_number=1, ref="/code/" + kw["request"]["slugNullable"])
            raise AssertionError(name)

        def ready(dataset, files, event):
            self.assertEqual(dataset, ref)
            event("dataset_verified")

        with mock.patch.object(live, "call", side_effect=rpc), \
                mock.patch.object(stage, "check_ready", side_effect=ready), \
                mock.patch.object(stage, "confirm_script"):
            first = stage.stage("example", "glimmer-t4", self.inputs, output, upload_id=RUN)
            again = stage.stage("example", "glimmer-t4", self.inputs, output, upload_id=RUN, resume=True)
            self.assertEqual(first, again)
        self.assertEqual(writes, ["local_dataset_create", "save_notebook"])
        self.assertNotIn("ambiguous upload", (output / "events.jsonl").read_text())

    def test_recovery_requires_matching_source_and_private_metadata(self):
        script = stage.script_request("example", DATASET, "qwen-cpu")
        slug = script["slugNullable"]
        metadata = dict(ref=slug, current_version_number=1, is_private=True)
        details = dict(metadata=metadata, blob=dict(source=script["textNullable"]))
        verified = dict(enable_gpu=False, enable_tpu=False, enable_internet=False)
        with mock.patch.object(live, "call") as rpc, mock.patch.object(live, "verify_notebook") as verify:
            rpc.return_value = details
            verify.return_value = verified
            stage.confirm_script(script)
            self.assertEqual(rpc.call_args.kwargs["request"]["versionLabel"], "v1")
            for bad in [dict(details, blob=dict(source="changed")),
                        dict(details, metadata=dict(metadata, is_private=False)),
                        dict(details, metadata=dict(metadata, current_version_number=2)),
                        dict(details, metadata=dict(metadata, ref="somebody/else"))]:
                rpc.return_value = bad
                with self.assertRaises(ValueError):
                    stage.confirm_script(script)
            rpc.return_value = details
            verify.return_value = dict(verified, enable_gpu=True)
            with self.assertRaises(ValueError):
                stage.confirm_script(script)

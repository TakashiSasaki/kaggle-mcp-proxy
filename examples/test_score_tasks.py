import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import run_tasks as tasks
import score_tasks as score
from task_worker import sha


class TestOfflineGrades(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.folder = self.base / "offline-example"
        self.folder.mkdir()
        self.job = dict(run_id=self.folder.name, code="raise AssertionError('do not run saved code')",
                        dataset_sources=["owner/private-input"])
        self.rows = [dict(id=k, answer=v[0], finish="stop", passed=None) for k, v in tasks.KEY.items()]
        self.report = dict(run_id=self.folder.name, dataset="owner/private-input", success=True, model_loads=1,
                           workflow_completed=True, generation_completed=True, answers_correct=None,
                           tasks_completed=len(self.rows), verified_inputs=tasks.manifest(tasks.DEMO), results=self.rows)
        self.digest = sha(self.job["code"].encode())

    def grade(self, key=None):
        return score.score((self.job, self.report, "digest"), tasks.DEMO, key)

    def test_grade_only_final_answers_on_normal_stop(self):
        self.rows[4]["answer"] = "  OSAKA。  "
        result = self.grade()
        self.assertEqual((result["host_correct"], result["worker_graded"]), (6, 0))
        self.assertTrue(result["host_passed"])
        self.rows[1].update(answer="Explanation: Q42")
        self.rows[2].update(finish="length")
        result = self.grade()
        self.assertEqual(result["host_correct"], 4)
        self.assertEqual([x["reason"] for x in result["tasks"][1:3]], ["mismatch", "non_stop"])
        self.assertNotIn("Q42", json.dumps(result))
        self.assertNotIn("private-input", json.dumps(result))
        self.rows[1]["passed"] = True
        self.assertEqual(self.grade()["worker_disagreements"], 1)

    def test_wrong_manifest_missing_tasks_bad_counts_and_non_boolean_grade(self):
        for edit in (dict(dataset="owner/other"), dict(verified_inputs={}), dict(results=self.rows[:-1]),
                     dict(results=list(reversed(self.rows))), dict(tasks_correct=2), dict(tasks_graded=False),
                     dict(results=[dict(self.rows[0], passed=1), *self.rows[1:]]), dict(generation_completed=False),
                     dict(answers_correct=True), dict(model_loads=2), dict(workflow_completed=False)):
            with self.subTest(keys=list(edit)), self.assertRaises(ValueError):
                score.score((self.job, dict(self.report, **edit), "digest"), tasks.DEMO)

    def test_key_ids_and_live_input(self):
        self.job["session_note"] = "custom"
        self.rows.append(dict(id="live", answer="ABC", finish="stop", passed=None))
        self.report["tasks_completed"] += 1
        key = self.base / "answers.json"
        for body in ('{"a":[],"a":[]}', json.dumps(tasks.KEY), json.dumps(dict(tasks.KEY, live=[""]))):
            key.write_text(body)
            with self.assertRaises(ValueError):
                self.grade(key)
        key.write_text(json.dumps(dict(tasks.KEY, live=["ABC"])))
        self.assertEqual(self.grade(key)["host_correct"], 7)
        self.job["session_note"] = tasks.NOTE
        self.assertEqual(self.grade()["host_correct"], 6)

    def test_interactive_rejects_wrong_input_and_missing_cleanup(self):
        job = dict(self.job, session_note=tasks.NOTE)
        raw = json.dumps(dict(self.report, live_input_verified=True)).encode()
        (self.folder / "request.json").write_text(json.dumps(job))
        (self.folder / "result.json").write_bytes(raw)
        note = tasks.NOTE.encode()
        events = [dict(stage="creating_session", source_sha256=self.digest),
                  dict(stage="note_upload", http=201, bytes=len(note), sha256=sha(note)),
                  dict(stage="result", sha256=sha(raw), size=len(raw), success=True),
                  dict(stage="kernel_delete", http=204), dict(stage="cancel_accepted")]

        def write(rows):
            (self.folder / "events.jsonl").write_text("\n".join(map(json.dumps, rows)))

        write(events)
        self.assertEqual(score.interactive(self.folder)[2], sha(raw))
        for rows in (events[:-1], events + events, [events[0], dict(events[1], sha256="bad"), *events[2:]],
                     [*events[:3], dict(events[3], http=404), events[-1]]):
            write(rows)
            with self.assertRaises(ValueError):
                score.interactive(self.folder)
        write(events)
        (self.folder / "result.json").write_bytes(raw + b" ")
        with self.assertRaises(ValueError):
            score.interactive(self.folder)

    def test_saved_batch_requires_exact_source_version_and_log_digest(self):
        raw = (json.dumps(self.report, sort_keys=True) + "\n").encode()
        kernel = "owner/example/1"
        rid = self.job["run_id"]
        row = dict(run_id=rid, source_sha256=self.digest, exit_code=0,
                   receipt=dict(run_id=rid, state="submitted", notebook="owner/example",
                                version_number=1, source_sha256=self.digest),
                   observation=dict(kernel=kernel, metadata_verified=True, settings_match=True, inputs_match=True,
                                    source_match=True, scheduler_status="COMPLETE", terminal=True),
                   detail=dict(run_id=rid, kernel=kernel, metadata_verified=True, source_sha256_checked=True,
                               scheduler_status="COMPLETE", report_success=True, sha256=sha(raw),
                               digest_source="log", untrusted_report=self.report))
        request, history = self.base / "request.json", self.base / "history.jsonl"
        request.write_text(json.dumps(self.job))

        def read(data):
            history.write_text(json.dumps(dict(run_id="another-run")) + "\n" + json.dumps(data) + "\n")
            return score.batch(request, history)

        self.assertEqual(read(row)[2], sha(raw))
        for group, field, value in (("receipt", "version_number", 2), ("receipt", "source_sha256", "bad"),
                                    ("detail", "sha256", "bad"), ("detail", "digest_source", "caller"),
                                    ("observation", "inputs_match", False), ("observation", "terminal", False)):
            changed = copy.deepcopy(row)
            changed[group][field] = value
            with self.assertRaises(ValueError):
                read(changed)
        read(row)
        out = self.base / "scores.json"
        with mock.patch("sys.argv", ["score", "--batch", str(request), "--history", str(history), "--output", str(out)]), \
                mock.patch("score_tasks.os.umask"), mock.patch("builtins.print"):
            self.assertEqual(score.main(), 0)
            self.assertEqual(out.stat().st_mode & 0o777, 0o600)
            self.assertEqual(score.main(), 2)

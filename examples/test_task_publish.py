import base64
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import run_tasks
import task_publish as submit
import task_worker as worker
import verify_task_commit as audit

RUN = "private-test-123"
HEAD = "2" * 40
TEST_TOKEN = "github_pat_mock"
REF = "refs/heads/kaggle/" + RUN
AUTHOR = ["Test User", "test@example.com"]


def gh_response(head=HEAD):
    repo = dict(full_name=submit.PROJECT)
    return dict(number=19, draft=True, base=dict(ref="main", repo=repo),
                head=dict(sha=head, ref="kaggle/" + RUN, repo=repo))


class SubmissionTest(unittest.TestCase):
    def setUp(self):
        self.info = dict(base="1" * 40, head=HEAD, repository=submit.REMOTE)
        self.secrets = mock.Mock()
        self.secret = self.secrets.UserSecretsClient.return_value.get_secret
        self.secret.return_value = TEST_TOKEN
        self.requests = mock.MagicMock()
        self.client = self.requests.Session.return_value.__enter__.return_value
        self.client.post.return_value.status_code = 201
        self.client.post.return_value.json.return_value = gh_response()
        self.git = mock.Mock(side_effect=[self.response(), self.response(), self.response(HEAD)])
        modules = mock.patch.dict(sys.modules, kaggle_secrets=self.secrets, requests=self.requests)
        modules.start()
        self.addCleanup(modules.stop)

    @staticmethod
    def response(head="", status=0):
        data = (head + "\t" + REF + "\n").encode() if head else b""
        return subprocess.CompletedProcess([], status, data, b"private error details")

    def publish(self, mode="branch"):
        with mock.patch.object(submit.subprocess, "run", self.git):
            submit.publish(Path("repo"), Path("."), {"PATH": "/bin"}, self.info, RUN, mode)

    def test_create_only_push_confines_credentials(self):
        self.publish()
        self.assertEqual(self.info["stage"], "done")
        self.assertTrue(self.info["branch_verified"])
        self.secret.assert_called_once_with("KAGGLE_MCP_GITHUB")
        self.client.post.assert_not_called()
        before, push, after = self.git.call_args_list
        for query in [before, after]:
            self.assertEqual(query.args[0][-4:], ["ls-remote", "--heads", submit.REMOTE, REF])
            self.assertNotIn("TASK_GIT_AUTH", query.kwargs["env"])
        argv = push.args[0]
        self.assertEqual(argv[-3:], ["--force-with-lease=" + REF + ":", submit.REMOTE, HEAD + ":" + REF])
        self.assertIn("http.followRedirects=false", argv)
        self.assertIn("--config-env=http.extraHeader=TASK_GIT_AUTH", argv)
        self.assertNotIn("--force", argv)
        encoded = base64.b64encode(("x-access-token:" + TEST_TOKEN).encode()).decode()
        self.assertEqual(push.kwargs["env"]["TASK_GIT_AUTH"], "Authorization: Basic " + encoded)
        for value in (encoded, TEST_TOKEN):
            self.assertNotIn(value, str(argv))
            self.assertNotIn(value, json.dumps(self.info))

    def test_draft_must_match_branch_base_repository_and_head(self):
        self.publish("draft-pr")
        self.assertEqual(self.info["draft_pr"], 19)
        self.assertEqual(self.info["stage"], "done")
        self.assertFalse(self.client.trust_env)
        args, kw = self.client.post.call_args
        self.assertEqual(args, ("https://api.github.com/repos/" + submit.PROJECT + "/pulls",))
        self.assertEqual(kw["json"]["head"], "kaggle/" + RUN)
        self.assertEqual(kw["json"]["base"], "main")
        self.assertIs(kw["json"]["draft"], True)
        self.assertIs(kw["allow_redirects"], False)
        self.assertNotIn(TEST_TOKEN, str(self.info))
        for bad in [dict(gh_response(), draft=False), gh_response("1" * 40),
                    dict(gh_response(), number=True), dict(gh_response(), base={"ref": "other"}),
                    dict(gh_response(), head={"ref": "kaggle/" + RUN, "sha": HEAD,
                                              "repo": {"full_name": "other/project"}})]:
            self.client.post.return_value.json.return_value = bad
            with self.assertRaises(ValueError):
                submit.create_draft(dict(head=HEAD, branch="kaggle/" + RUN), self.client, TEST_TOKEN)

    def test_existing_branch_never_fetches_secret_or_opens_pr(self):
        self.git.side_effect = [self.response(HEAD)]
        with self.assertRaises(ValueError):
            self.publish("draft-pr")
        self.assertEqual(self.git.call_count, 1)
        self.secret.assert_not_called()
        self.client.post.assert_not_called()

    def test_ambiguous_push_and_pr_never_retry(self):
        self.git.side_effect = [self.response(), self.response(status=1)]
        with self.assertRaises(RuntimeError):
            self.publish("draft-pr")
        self.assertEqual(self.git.call_count, 2)
        self.assertEqual(self.info["stage"], "push_unconfirmed")
        self.assertNotIn("private error", str(self.info))
        self.client.post.assert_not_called()
        self.git.side_effect = [self.response(), self.response(), self.response("4" * 40)]
        with self.assertRaises(ValueError):
            self.publish("draft-pr")
        self.client.post.assert_not_called()
        self.git.side_effect = [self.response(), self.response(), self.response(HEAD)]
        self.client.post.side_effect = TimeoutError()
        with self.assertRaises(TimeoutError):
            self.publish("draft-pr")
        self.assertEqual(self.info["stage"], "pr_unconfirmed")
        self.assertTrue(self.info["branch_verified"])
        self.client.post.assert_called_once()
        self.assertNotIn("draft_pr", self.info)

    def test_fixed_destination_and_no_classic_tokens(self):
        for bad in ["test/../main", "main", "test-\nref", "--all", "UPPERCASE"]:
            with self.assertRaises(ValueError):
                submit.work_branch(bad)
        self.info["repository"] = "https://example.com/fork.git"
        with self.assertRaises(ValueError):
            self.publish()
        self.secret.assert_not_called()
        self.git.assert_not_called()
        self.info["repository"] = submit.REMOTE
        self.secret.return_value = "ghp_mock"
        with self.assertRaises(ValueError):
            self.publish()
        self.assertEqual(self.info["stage"], "secret")
        self.git.assert_called_once()


class LocalGitTest(unittest.TestCase):
    """Run real Git using a local fixture instead of network credentials."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.origin = self.root / "fixture"
        examples = self.origin / "examples"
        examples.mkdir(parents=True)
        (examples / "test_glimmer_cpu.py").write_text(
            "import unittest\nclass T(unittest.TestCase):\n    def test_one(self): self.assertTrue(True)\n")
        env = dict(PATH=os.environ["PATH"], HOME=tmp.name, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")

        def git(*args):
            return audit.git(self.origin, *args, env=env).decode().strip()

        self.git = git
        git("init", "--initial-branch=main", "--template=")
        git("config", "user.name", AUTHOR[0])
        git("config", "user.email", AUTHOR[1])
        git("add", "examples")
        git("commit", "-m", "Test fixture")
        base = git("rev-parse", "HEAD")
        for obj, attr, value in ((worker, "BASE", base), (worker, "REPOSITORY", str(self.origin)),
                                 (run_tasks, "HERE", examples)):
            patch = mock.patch.object(obj, attr, value)
            patch.start()
            self.addCleanup(patch.stop)
        files = run_tasks.manifest(run_tasks.DEMO)
        self.cfg = dict(run_id=RUN, author=AUTHOR, files=files)
        self.report = dict(run_id=RUN, success=True, verified_inputs=files, tasks_completed=7,
                           answers_correct=True, results=[dict(answer="not-for-commit")])

    def test_large_change_rehearsal_has_no_bundle_and_preserves_main(self):
        worker.git_work(dict(self.cfg, submission="rehearse"), self.report, self.root)
        info = self.report["git"]
        self.assertEqual(info["stage"], "done")
        self.assertTrue(info["branch_verified"])
        self.assertEqual(info["pack_test_bytes"], 2097152)
        self.assertNotIn("bundle_b64", info)
        self.assertEqual(self.git("rev-parse", "main"), worker.BASE)
        self.assertEqual(self.git("branch", "--list"), "* main")
        self.assertNotIn("not-for-commit", (self.root / "repo" / info["file"]).read_text())

    def test_verify_in_disposable_store_and_refuse_changed_bundle(self):
        worker.git_work(self.cfg, self.report, self.root)
        folder = self.root / RUN
        folder.mkdir()
        raw = json.dumps(self.report).encode()
        (folder / "result.json").write_bytes(raw)
        (folder / "events.jsonl").write_text(json.dumps(dict(stage="result", sha256=worker.sha(raw),
                                                              size=len(raw), success=True)))
        run_tasks.recover_bundle(folder)
        receipt = audit.verify(folder, run_tasks.DEMO, self.root / "audit.git")
        self.assertEqual(receipt["head"], self.report["git"]["head"])
        self.assertTrue(receipt["verified_identity"])
        with self.assertRaises(subprocess.CalledProcessError):
            self.git("cat-file", "-e", receipt["head"])
        (folder / "change.bundle").write_bytes(b"modified")
        with self.assertRaises(ValueError):
            audit.verify(folder, run_tasks.DEMO, self.root / "next.git")
        (folder / "result.json").write_bytes(raw + b" ")
        with self.assertRaises(ValueError):
            audit.verify(folder, run_tasks.DEMO, self.root / "last.git")

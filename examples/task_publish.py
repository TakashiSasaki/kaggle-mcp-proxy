"""Explicit, create-only submission of one reviewed example branch from a worker."""

import base64
import re
import subprocess

PROJECT = "TakashiSasaki/kaggle-mcp-proxy"
REMOTE = "https://github.com/" + PROJECT + ".git"
SECRET = "KAGGLE_MCP_GITHUB"


def work_branch(run_id):
    if not (8 <= len(run_id) <= 48 and re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", run_id)):
        raise ValueError("Unsafe branch suffix")
    return "kaggle/" + run_id


def create_draft(info, client, token):
    # Never include raw results, arbitrary user text or exception bodies in a PR.
    response = client.post("https://api.github.com/repos/" + PROJECT + "/pulls",
                           headers={"Authorization": "Bearer " + token, "Accept": "application/vnd.github+json"},
                           json=dict(head=info["branch"], base="main", draft=True,
                                     title="Record the Kaggle task exercise",
                                     body="Synthetic task counts and input checksums. Review before merging."),
                           timeout=30, allow_redirects=False)
    info["pr_http"] = response.status_code
    if response.status_code != 201:
        raise RuntimeError("Inspect the branch and existing pull requests before retrying")
    pr = response.json()
    if (pr["draft"] is not True or pr["head"]["sha"] != info["head"] or
            pr["head"]["ref"] != info["branch"] or pr["base"]["ref"] != "main" or
            any(pr[k]["repo"]["full_name"] != PROJECT for k in ("head", "base")) or
            type(pr["number"]) is not int or pr["number"] <= 0):
        raise ValueError("Unexpected pull request")
    info["draft_pr"] = pr["number"]


def publish(repo, parent, env, info, run_id, mode):
    """Send Git objects to the selected remote. The receipt contains no file bytes."""
    branch = work_branch(run_id)
    ref = "refs/heads/" + branch
    info.update(branch=branch, mode=mode, stage="preparing_remote")
    # Limit all Git options to the subprocess. No token in argv, URLs or on disk.
    command = ["git", "-c", "core.hooksPath=/dev/null", "-c", "credential.helper=",
               "-c", "http.followRedirects=false", "-c", "push.followTags=false"]

    def remote(*args, extra=None):
        proc = subprocess.run([*command, *args], cwd=repo, env={**env, **(extra or {})},
                              stdin=subprocess.DEVNULL, capture_output=True, timeout=120)
        if proc.returncode:
            info["exit_code"] = proc.returncode
            raise RuntimeError("Git remote operation failed")
        return proc.stdout

    if mode == "rehearse":
        destination = str(parent / "rehearsal.git")
        remote("init", "--bare", "--template=", "--initial-branch=main", destination)
        remote("push", destination, info["base"] + ":refs/heads/main")
    elif mode in ("branch", "draft-pr") and info["repository"] == REMOTE:
        destination = REMOTE
    else:
        raise ValueError("Unexpected destination")

    info["stage"] = "checking_branch"
    if remote("ls-remote", "--heads", destination, ref):
        raise ValueError("Existing work branch")
    auth, extra = [], {}
    if mode != "rehearse":
        info["stage"] = "secret"
        from kaggle_secrets import UserSecretsClient
        token = UserSecretsClient().get_secret(SECRET)
        if not re.fullmatch(r"github_pat_[a-zA-Z0-9_]+", token):
            raise ValueError("Use a repository-scoped fine-grained token")
        encoded = base64.b64encode(("x-access-token:" + token).encode()).decode()
        auth = ["--config-env=http.extraHeader=TASK_GIT_AUTH"]
        extra["TASK_GIT_AUTH"] = "Authorization: Basic " + encoded

    # The empty expected object ID requires a missing ref even after a race.
    # Never force a change to an existing branch.
    info["stage"] = "push_unconfirmed"
    remote(*auth, "push", "--porcelain", "--force-with-lease=" + ref + ":",
           destination, info["head"] + ":" + ref, extra=extra)
    extra.clear()
    if remote("ls-remote", "--heads", destination, ref).split() != [info["head"].encode(), ref.encode()]:
        raise ValueError("Unconfirmed remote HEAD")
    info["branch_verified"] = True
    if mode == "rehearse":
        if remote("ls-remote", "--heads", destination, "refs/heads/main").split()[0].decode() != info["base"]:
            raise ValueError("Rehearsal changed main")
        info["pack_test_bytes"] = len(remote("-C", destination, "cat-file", "blob", ref + ":transport-test.bin"))
        if info["pack_test_bytes"] != 2 * 1024 * 1024:
            raise ValueError("Incomplete rehearsal payload")
    if mode == "draft-pr":
        import requests
        info["stage"] = "pr_unconfirmed"
        with requests.Session() as client:
            client.trust_env = False
            create_draft(info, client, token)
    info["stage"] = "done"

# Kaggle MCP proxy

[Multiple tasks, data and Git (Japanese)](docs/task-sessions-ja.md) · [GPU and TPU results and handoff (Japanese)](docs/accelerator-runs-ja.md) · [Muse Glimmer CPU results](docs/glimmer-cpu.md) · [Muse Glimmer on T4 and interactive sessions (Japanese)](docs/glimmer-t4.md)

This Go bridge connects MCP clients to the [official Kaggle MCP server](https://www.kaggle.com/docs/mcp).
It adds compact model search, private dataset uploads and batch submissions, versioned results,
CLI diagnostics and interactive session recovery. Start with the
[agent guide and experiment examples](docs/experiments.md) or the
[evaluation in Japanese](docs/agent-readiness-ja.md).

## Guide for agents

For workflow selection, private inputs, queue recovery and cleanup, read
[the Kaggle experiments skill](skills/kaggle-experiments/SKILL.md) or call
`local_experiment_guide` with `{"topic":"workflow"}`. Use
`{"topic":"measurements"}` for dated observations, including T4 and TPU
startup and multi-task inference. The tool is read-only and needs no compute
allocation. Clients supporting [Skills over MCP](https://modelcontextprotocol.io/extensions/skills/overview)
can discover `skill://kaggle-experiments/SKILL.md` directly.
[See protocol calls and verification](docs/experiments.md#read-the-guide-over-mcp).

## Architecture

```text
MCP client (optionally through a secure tunnel)
    |
    v
Kaggle MCP proxy: http://127.0.0.1:8791/mcp
    |-- official tools ----------> https://www.kaggle.com/mcp
    |-- batch and output tools -> Kaggle MCP + bounded output download
    |-- uploads and diagnostics -> Kaggle CLI ---> Kaggle API
    |-- session recovery -------> Kaggle Operations API
    `-- batch, upload and session records -> local state directory
```

`tools/list` combines the upstream catalog with the proxy's `local_*` tools. For example, `get_accelerator_quota` is forwarded to the official MCP server; `local_kernel_status` runs the CLI; and `local_session_recover` uses a recorded operation name to query Kaggle directly. Session creation and cancellation remain upstream operations; the proxy records local observations around them. Its model-source verification also uses the CLI after applicable `save_notebook` calls.

The proxy does not create accelerator capacity or infer actual hardware from a requested machine shape. An operation, CLI status, saved metadata, and a verified calculation describe different stages; consult the relevant tool result and uncertainty fields.

## Access and dependencies

The default endpoint is loopback-only. `GET /health` reports process liveness, not Kaggle or tunnel readiness. The proxy reads the Kaggle bearer token from `~/.kaggle/access_token`, invokes the installed CLI at `~/.local/bin/kaggle`, and keeps session observations under `${XDG_STATE_HOME:-~/.local/state}/kaggle-mcp-proxy/`. The token and session state must be protected; see the session section below.

The endpoint has no local authentication: any local user able to connect can invoke write tools. Never expose it publicly. If a secure MCP tunnel is used, it is a separate client-facing transport and does not replace the local service or its Kaggle credentials.

## Local tools and semantics

Use Kaggle CLI 2.2.5 or a release with equivalent version handling. Older clients can silently read the latest run. The numeric suffix in `owner/notebook/3` becomes `v3` in the status API.

- **`local_dataset_create`** creates a new private Dataset from up to 32 inline inputs totaling at most 1 MiB. The CLI checks account identity. Save `upload_id` and check the count and SHA-256 for every file. [See staging and verification](docs/experiments.md#stage-private-inputs-before-requesting-compute).
- **`local_dataset_lookup`** reads the retained receipt without uploading anything. Use `next_read` to check readiness and verify privacy, version and mounted bytes separately.
- **`local_batch_submit`** creates a private Python batch with an explicit device, a runtime limit and a caller-selected `run_id`. Internet defaults to disabled. A durable receipt prevents a repeat dispatch for that ID while the same ledger is retained.
  - A provider message such as `Maximum batch GPU session count of 2 reached` is classified as `batch_gpu_session_limit` with `receipt.session_limit` set to 2. The receipt retains the historical error even after a slot becomes free. Check the exact version and active jobs before retrying. A weekly balance alone cannot establish session capacity.
- **`local_batch_lookup`** recovers the receipt and checks the saved source, settings, input lists and scheduler. Use it after a disconnect. It leaves the original submission observation intact. Set `include_result: true` with the default refresh to retrieve the same version’s `result.json` when metadata matches and the scheduler reports COMPLETE. The proxy requires the receipt’s run_id. Check `result.reported_status` (success or failure for a boolean `success`, otherwise unknown) and inspect `result.report`. A skipped check returns `result_skipped`. A failed read returns `result_error` alongside the receipt. Neither outcome establishes application success.
  - Check `result_requested` after refresh. If a cached client dropped `include_result`, a matching completed run returns `result_skipped: "not_requested"` and `next_read` with the version and run ID for `local_kernel_result`. No output is downloaded automatically in this case.
- **`local_model_catalog`** searches Kaggle Models, lists variations and checks file access for a pinned version. Each page defaults to five items and has an 8 KiB JSON limit. [See the three calls and pagination examples](docs/experiments.md#finding-and-attaching-kaggle-models).
- **`local_kernel_result`** returns a versioned JSON report up to 64 KiB. It calculates SHA-256 over the original bytes and can check `expected_run_id` and `expected_sha256`. It retrieves the signed output internally. Inspect the returned report before claiming success.

The three session tools, `local_sessions_list`, `local_session_recover` and `local_session_register`, are described under [persistent interactive session records](#persistent-interactive-session-records).

- **`local_kernel_metadata`**: Reads saved notebook metadata through `kaggle kernels pull`, including accelerator settings and attached input sources. The CLI may omit an attached notebook's version; verify mounted artifact hashes independently. The tool uses a temporary directory, does not start a notebook, and does not expose or cancel session IDs.
- **`local_kernel_status`**: Runs `kaggle kernels status <owner/notebook[/version]>` and returns machine-readable JSON (`content[0].text` and `structuredContent`) with `scheduler_status` (`QUEUED`, `NEW_SCRIPT`, `RUNNING`, `COMPLETE`, `ERROR`, `CANCEL_REQUESTED`, `CANCEL_ACKNOWLEDGED`, `UNKNOWN`), `terminal`, `application_status`, `application_verified`, `failure_message`, `source`, and `uncertainty`.
  - Scheduler `COMPLETE` only indicates the worker process exited; `application_status` remains `"unknown"` and `application_verified` remains `false` until notebook outputs and logs are verified separately.
  - Observed negative or unknown scheduler states (`ERROR`, `CANCEL_ACKNOWLEDGED`, `UNKNOWN`) are returned with `isError: false`. Only CLI invocation failures or timeouts return `isError: true` with `error_kind`, `source`, and `uncertainty`.
- **`local_kernel_logs`** reads a bounded log tail for `owner/notebook[/version]`. Prefer an explicit version for both modes.
  - Defaults to `mode: "follow"` (`kaggle kernels logs -f`) for up to `snapshot_seconds` (default `10`, range `1..120`) and keeps up to `max_bytes` (default `16384`, range `256..131072`) from the **tail** of output, with optional `tail_lines` (`1..5000`).
  - `snapshot_seconds` bounds only the live log read window and never stops or limits the Kaggle job.
  - Optional `mode: "persisted"` runs `kaggle kernels logs` without `-f` for completed sessions.
  - Explicitly reports `timed_out`, `truncated`, `truncation_strategy: "tail"`, `total_stdout_bytes`, `returned_bytes`, `dropped_prefix_bytes`, `empty`, `stream_disconnected`, `incomplete`, `source`, and `uncertainty`. Empty or timed-out snapshots return `isError: false` and never prove the job is idle or failed.
- **`local_kernel_delete`**: Permanently deletes an entire Kaggle notebook (`owner/notebook`) via `kaggle kernels delete <kernel> --yes`.
  - Destructive and irreversible; rejects versioned `owner/notebook/version` references upfront because Kaggle CLI does not support deleting individual versions.
  - Distinct from running-session cancellation (`cancel_notebook_session`, which requires a `kernelSessionId` upstream). The proxy never auto-retries, auto-deletes, or auto-cancels.

## Upstream proxy behavior

- Supports `initialize` and `server/discover`. Local tool replies include the MCP wire field `resultType: "complete"` even if the remote job is still waiting or the local call reports an error.
- When `get_notebook_session_status` returns an empty object for an unambiguous reference, the proxy checks the CLI. A known state includes `source` and the original `upstream_status: {}`. If the CLI cannot confirm a state, the original empty result remains inconclusive.
- A nonempty application error or rejected input from `save_notebook` becomes an MCP tool error. The response preserves upstream details for recovery.
- Handles SSE (`text/event-stream`) and JSON responses on `tools/list`, and converts upstream transport failures, timeouts (`504`), or non-JSON-RPC HTTP errors into structured JSON-RPC errors with `source` and `uncertainty` without disclosing tokens.
- Sets the upstream `Mcp-Name` header from the JSON-RPC tool name on `tools/call`, including when the downstream client supplies routing metadata.

## Device verification example

See `examples/device_verification.py` (tested by `examples/test_device_verification.py`) for a practical Kaggle notebook script that separates:

1. `requested` accelerator configuration (`proven_by_request: false`)
2. `detected` hardware nodes, `nvidia-smi`, and framework devices (`proven_computation: false`)
3. `computation` actually executed and numerically checked on CUDA/TPU vs CPU fallback
4. `application_status` (`success`, `failed`, `unknown`) distinct from Kaggle scheduler `COMPLETE`.

## Build and test

```sh
gofmt -l *.go
go vet ./...
go test -race ./...
python3 -B -m unittest discover -s examples
```

For a build, set `-ldflags "-X main.version=..."`. Configure `KAGGLE_PROXY_ADDR` only for `127.0.0.1`. The process needs the Kaggle CLI at `~/.local/bin/kaggle`.

For a user systemd service, install [drain.conf](deploy/systemd/kaggle-mcp-proxy.service.d/drain.conf) under `~/.config/systemd/user/kaggle-mcp-proxy.service.d/` and run `systemctl --user daemon-reload`. The initial stop signal goes to the proxy so CLI children can finish. From 0.3.9 the HTTP shutdown window is 125 seconds to cover a single 120-second upstream request. The systemd stop timeout is 150 seconds. Longer calls may still be interrupted. A snapshot containing only the CLI version notice counts as empty and incomplete. The raw log and byte counts remain intact.

For low-volume live logs the optional [live-logs.conf](deploy/systemd/kaggle-mcp-proxy.service.d/live-logs.conf) selects the absolute Python interpreter of the Kaggle CLI environment. Adjust the path if needed. Only `kernels logs -f` uses the embedded [entry point](scripts/follow_logs.py). It changes Requests line buffering for SSE to one byte and decodes UTF-8 in the isolated subprocess. This can cost more CPU on verbose streams. Unset `KAGGLE_PROXY_FOLLOW_PYTHON` to restore standard CLI buffering. Persisted logs always use the standard CLI.

## Persistent interactive session records

`create_notebook_session` records an intent before contacting Kaggle and then persists the returned operation name and session ID under `${XDG_STATE_HOME:-~/.local/state}/kaggle-mcp-proxy/sessions.json`. The directory is created with mode 0700 and files with mode 0600; writes use a locked, synced atomic replacement. The file contains identifiers, notebook reference, timestamps and local observation state, never bearer tokens or Jupyter URLs. Keep this state directory across process restarts and back it up according to your normal policy.

- `local_sessions_list` lists persisted observations. `submitted` is not proof that resources are allocated. `outcome_unknown` means creation may or may not have happened: check Kaggle before retrying. `cancellation_requested` is an observation, not independent confirmation of termination.
- `local_session_recover` looks up a recorded operation in Kaggle. It does not create, retry or cancel a session. `include_connection` defaults to false; explicitly setting it to true returns the live operation's connection response, which can contain Jupyter credentials. Treat that response as a secret. Credentials are not stored in the ledger.
- `local_session_register` idempotently records a previously known matching numeric session ID and `operations/create-kernel-session/<id>` operation. Registration is local and does not verify or mutate the remote session. Use recovery to check it.

From 0.3.9, a dispatched create or cancellation can finish recording its reply
after the client disconnects. There is no automatic retry. Match the
notebook and operation in `local_sessions_list`. The recovery response now
includes `local_state`, `observed_at`, a `next` hint and, while pending,
`next_read` with the same record ID and no credentials. A submitted record
can also show `seconds_since_acknowledgement`. Imported and cancellation
timestamps cannot establish that interval. A completed operation can have
an `operation_error` or refer to an ended session. For privacy, only the
numeric error code, when present, and `details_omitted` are returned on
operation failure. Check actual hardware and results in Jupyter.

If the process fails after Kaggle accepts a creation but before the response is saved, only the intent may remain. An operation ID cannot be reconstructed from that intent: inspect Kaggle state and register a verified ID rather than resubmitting blindly. A corrupt or unwritable ledger fails closed before creation; if recording a returned operation fails, the error includes safe identifiers where available and warns against retry. Concurrent writers use an advisory file lock; do not run independent copies against different state directories for the same session workflow.

## Saved model input verification

For new private batches and recognized versioned model inputs to
`save_notebook`, the bridge checks access before saving. If Kaggle explicitly
reports missing consent, the response includes `error_kind=model_consent_required`
and a `model_url` for the account owner to review. Never accept terms on their
behalf. The license flag `agreement_required` remains true even after consent.
An error with `stage=model_access_check` and `submitted=false` means this
call stopped before saving.

For `save_notebook`, the proxy checks both field spellings for rejected model,
dataset, kernel and competition inputs. If models were requested and Kaggle
reports a save, the CLI pulls metadata for the returned version. Missing
references, a missing version number or an unavailable check produce an MCP
error. **A version may already exist or be running.** Check before retrying.
For `local_batch_submit`, use `local_batch_lookup` to check the saved inputs.
Verify mounted file hashes within the workload in both cases.

## Telegram notification helper

`scripts/telegram_send_message.py` sends a plain-text message through the
Telegram Bot API without an LLM or the MCP server. It uses Python 3's standard
library and reads `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` from
`~/.config/telegram/oci_arm_codex.env` (or the path in `TELEGRAM_ENV_FILE`).
Keep this credential file outside the repository and restrict it to mode 600.

```sh
python3 scripts/telegram_send_message.py 'Kaggle notification test'
```

The helper can also read text from stdin or `--file`. A network timeout or
server error leaves delivery unknown; the helper does not automatically retry
because Telegram may already have delivered the message. This helper does not
itself monitor Kaggle jobs or schedule notifications.

For example, `printf '%s\n' 'Job status changed' | python3 scripts/telegram_send_message.py`
reads the message from standard input. The `--file` option reads UTF-8 text from
a file, and `--chat-id` overrides the configured destination. The helper prints
the Telegram message ID on success and exits nonzero on failure; a timeout or
server error can mean the message was delivered even when the outcome is
unknown. Never commit the credential file or put its values in logs.

## Kaggle notebook status notifications

The user systemd units in `deploy/systemd` run `scripts/watch_all_kaggle_kernels.py` every ten minutes. It discovers notebooks exposed by `kaggle kernels list --mine`, reads each latest scheduler status, and sends a Telegram message for observed changes. The initial scan establishes a baseline without notifying for existing jobs. State and a process lock are kept under `~/.local/state/kaggle-tpu-watch/`. No job is submitted or cancelled.

Coverage is limited to identifiable notebooks returned by Kaggle and their latest execution. Redacted notebook references, inaccessible notebooks, interactive sessions, concurrent versions, and transitions occurring wholly between polls may be missed. Individual status failures are logged and retried at the next poll. A scheduler status does not establish application success.

State is persisted before each send to avoid duplicate delivery after an ambiguous transport failure. A failed or interrupted send is not automatically retried; inspect the user journal and state if delivery is missing. The older `watch_kaggle_kernel.py` is retained for an explicitly selected notebook but must not be scheduled alongside this monitor for the same notebook, or duplicate notifications may result.

### Install and operate the monitor

The supplied service uses the absolute worktree path `/data/kaggle-mcp-proxy/main`,
`/usr/bin/python3`, and the Kaggle CLI at `~/.local/bin/kaggle`. Authenticate the
CLI and configure the Telegram credentials above for the systemd user before
installing. If the worktree is elsewhere, edit the service's `ExecStart` path.
Review any existing units with these names before replacing them.

```sh
mkdir -p ~/.config/systemd/user
install -m 644 deploy/systemd/kaggle-tpu-watch.service deploy/systemd/kaggle-tpu-watch.timer ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now kaggle-tpu-watch.timer
systemctl --user list-timers kaggle-tpu-watch.timer
journalctl --user -u kaggle-tpu-watch.service -n 50 --no-pager
```

For one manual check, run the command below using the same state file as the
service. A lock prevents overlapping checks; after initialization, a manual
check can send notifications for changes it observes.

```sh
/usr/bin/python3 scripts/watch_all_kaggle_kernels.py --state ~/.local/state/kaggle-tpu-watch/all-kernels.json
```

The first successful scan initializes the state without sending notifications
for existing statuses. Preserve that file across restarts; removing it creates a
new baseline and can hide changes. Stop scheduled checks with
`systemctl --user disable --now kaggle-tpu-watch.timer`. User services need a
running user manager; configure systemd lingering if checks must continue when
the user is logged out. `Persistent=true` allows a missed scheduled check to run
after the timer resumes, but cannot recover transitions between observations.

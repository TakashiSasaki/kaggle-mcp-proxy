# Kaggle MCP proxy

This service gives an MCP client one endpoint for the official Kaggle MCP tools and additional local operations. Kaggle provides the upstream MCP server; the proxy forwards its tools, adds CLI-based notebook operations and maintains a local ledger for interactive session recovery.

## Architecture

```text
MCP client (optionally through a secure tunnel)
    |
    v
Kaggle MCP proxy: http://127.0.0.1:8791/mcp
    |-- official tools ----------> https://www.kaggle.com/mcp
    |-- local notebook tools ---> Kaggle CLI ---> Kaggle API
    |-- session recovery -------> Kaggle Operations API
    `-- session observations --> local state directory
```

`tools/list` combines the upstream catalog with the proxy's `local_*` tools. For example, `get_accelerator_quota` is forwarded to the official MCP server; `local_kernel_status` runs the CLI; and `local_session_recover` uses a recorded operation name to query Kaggle directly. Session creation and cancellation remain upstream operations; the proxy records local observations around them. Its model-source verification also uses the CLI after applicable `save_notebook` calls.

The proxy does not create accelerator capacity or infer actual hardware from a requested machine shape. An operation, CLI status, saved metadata, and a verified calculation describe different stages; consult the relevant tool result and uncertainty fields.

## Access and dependencies

The default endpoint is loopback-only. `GET /health` reports process liveness, not Kaggle or tunnel readiness. The proxy reads the Kaggle bearer token from `~/.kaggle/access_token`, invokes the installed CLI at `~/.local/bin/kaggle`, and keeps session observations under `${XDG_STATE_HOME:-~/.local/state}/kaggle-mcp-proxy/`. The token and session state must be protected; see the session section below.

The endpoint has no local authentication: any local user able to connect can invoke write tools. Never expose it publicly. If a secure MCP tunnel is used, it is a separate client-facing transport and does not replace the local service or its Kaggle credentials.

## Local tools and semantics

The three session tools, `local_sessions_list`, `local_session_recover` and `local_session_register`, are described under [persistent interactive session records](#persistent-interactive-session-records).

- **`local_kernel_metadata`**: Reads saved notebook metadata through `kaggle kernels pull`, including accelerator settings and attached input sources. The CLI may omit an attached notebook's version; verify mounted artifact hashes independently. The tool uses a temporary directory, does not start a notebook, and does not expose or cancel session IDs.
- **`local_kernel_status`**: Runs `kaggle kernels status <owner/notebook[/version]>` and returns machine-readable JSON (`content[0].text` and `structuredContent`) with `scheduler_status` (`QUEUED`, `NEW_SCRIPT`, `RUNNING`, `COMPLETE`, `ERROR`, `CANCEL_REQUESTED`, `CANCEL_ACKNOWLEDGED`, `UNKNOWN`), `terminal`, `application_status`, `application_verified`, `failure_message`, `source`, and `uncertainty`.
  - Scheduler `COMPLETE` only indicates the worker process exited; `application_status` remains `"unknown"` and `application_verified` remains `false` until notebook outputs and logs are verified separately.
  - Observed negative or unknown scheduler states (`ERROR`, `CANCEL_ACKNOWLEDGED`, `UNKNOWN`) are returned with `isError: false`. Only CLI invocation failures or timeouts return `isError: true` with `error_kind`, `source`, and `uncertainty`.
- **`local_kernel_logs`**: Reads a bounded latest-tail log snapshot for `owner/notebook` (version-specific log references are rejected because CLI version handling is unreliable).
  - Defaults to `mode: "follow"` (`kaggle kernels logs -f`) for up to `snapshot_seconds` (default `10`, range `1..120`) and keeps up to `max_bytes` (default `16384`, range `256..131072`) from the **tail** of output, with optional `tail_lines` (`1..5000`).
  - `snapshot_seconds` bounds only the live log read window and never stops or limits the Kaggle job.
  - Optional `mode: "persisted"` runs `kaggle kernels logs` without `-f` for completed sessions.
  - Explicitly reports `timed_out`, `truncated`, `truncation_strategy: "tail"`, `total_stdout_bytes`, `returned_bytes`, `dropped_prefix_bytes`, `empty`, `stream_disconnected`, `incomplete`, `source`, and `uncertainty`. Empty or timed-out snapshots return `isError: false` and never prove the job is idle or failed.
- **`local_kernel_delete`**: Permanently deletes an entire Kaggle notebook (`owner/notebook`) via `kaggle kernels delete <kernel> --yes`.
  - Destructive and irreversible; rejects versioned `owner/notebook/version` references upfront because Kaggle CLI does not support deleting individual versions.
  - Distinct from running-session cancellation (`cancel_notebook_session`, which requires a `kernelSessionId` upstream). The proxy never auto-retries, auto-deletes, or auto-cancels.

## Upstream proxy behavior

- Preserves valid upstream negative or empty MCP results (such as `get_notebook_session_status` returning `{}` for queued jobs or `save_notebook` returning an application-level error object), except that detected rejected or unverified requested model inputs are surfaced as errors with uncertainty about the saved version.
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
gofmt -w main.go main_test.go
go test ./...
python3 -m unittest discover -s examples
```

For a build, set `-ldflags "-X main.version=..."`. Configure `KAGGLE_PROXY_ADDR` only for `127.0.0.1`. The process needs the Kaggle CLI at `~/.local/bin/kaggle`.

## Persistent interactive session records

`create_notebook_session` records an intent before contacting Kaggle and then persists the returned operation name and session ID under `${XDG_STATE_HOME:-~/.local/state}/kaggle-mcp-proxy/sessions.json`. The directory is created with mode 0700 and files with mode 0600; writes use a locked, synced atomic replacement. The file contains identifiers, notebook reference, timestamps and local observation state, never bearer tokens or Jupyter URLs. Keep this state directory across process restarts and back it up according to your normal policy.

- `local_sessions_list` lists persisted observations. `submitted` is not proof that resources are allocated. `outcome_unknown` means creation may or may not have happened: check Kaggle before retrying. `cancellation_requested` is an observation, not independent confirmation of termination.
- `local_session_recover` looks up a recorded operation in Kaggle. It does not create, retry or cancel a session. `include_connection` defaults to false; explicitly setting it to true returns the live operation's connection response, which can contain Jupyter credentials. Treat that response as a secret. Credentials are not stored in the ledger.
- `local_session_register` idempotently records a previously known matching numeric session ID and `operations/create-kernel-session/<id>` operation. Registration is local and does not verify or mutate the remote session. Use recovery to check it.

If the process fails after Kaggle accepts a creation but before the response is saved, only the intent may remain. An operation ID cannot be reconstructed from that intent: inspect Kaggle state and register a verified ID rather than resubmitting blindly. A corrupt or unwritable ledger fails closed before creation; if recording a returned operation fails, the error includes safe identifiers where available and warns against retry. Concurrent writers use an advisory file lock; do not run independent copies against different state directories for the same session workflow.

## Saved model input verification

For `save_notebook`, explicit nonempty `invalidModelSources` / `invalid_model_sources` responses are surfaced as MCP errors with original details. When model sources were requested but no explicit rejection was returned, the proxy reads current notebook metadata with the Kaggle CLI and compares the requested model sources. Missing sources or failed verification are reported as MCP errors; **the save may already have created or started a version**, so inspect state and inputs before any retry. This check reads current metadata, not an atomic snapshot of the returned version; a concurrent save can change it. A match shows the current source list contains the requested references, not that the model actually mounted or that a version's bytes are correct. Verify the running filesystem and hash separately. No automatic resubmission occurs.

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

## Existing TPU job notifications

`scripts/watch_kaggle_kernel.py` checks an existing notebook with `kaggle
kernels status`. The supplied user systemd units in `deploy/systemd` monitor
`takashi316/gemma4-tpu-staged-20261209-1205` every ten minutes. They neither
submit nor cancel jobs. The watcher sends one notification when it observes
`RUNNING` and one for a terminal scheduler status; a job that begins and ends
between checks will only produce the terminal notification. Scheduler completion
does not prove application success. State is stored under
`~/.local/state/kaggle-tpu-watch/`, separately from the repository.

The watcher persists each attempt before sending to prevent duplicate messages
after a crash or ambiguous network response. Consequently, a failed or
interrupted send is not retried automatically; inspect the state and user
journal if delivery is missing. A terminal result stops further API checks.

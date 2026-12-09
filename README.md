# Kaggle MCP proxy

`local_kernel_metadata` reads saved notebook metadata via the Kaggle CLI and returns attached input sources and accelerator settings. The CLI may omit the input notebook version; verify the mounted artifact hash before use. This read uses and removes a temporary directory, does not start a notebook, and does not expose a session ID or cancel a queued job.

Local-only HTTP MCP relay at `http://127.0.0.1:8791/mcp`, forwarding official Kaggle MCP (`https://www.kaggle.com/mcp`) and adding `local_kernel_status`, `local_kernel_logs`, and `local_kernel_delete` using the installed Kaggle CLI (`~/.local/bin/kaggle`). `GET /health` is process liveness only. The relay reads `~/.kaggle/access_token`; it must be protected as an account credential. Any local user able to connect can invoke write tools. Never expose this unauthenticated endpoint publicly.

## Local tools and semantics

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

- Preserves valid upstream negative or empty MCP results (such as `get_notebook_session_status` returning `{}` for queued jobs or `save_notebook` returning an application-level error object with `isError: false`).
- Handles SSE (`text/event-stream`) and JSON responses on `tools/list`, and converts upstream transport failures, timeouts (`504`), or non-JSON-RPC HTTP errors into structured JSON-RPC errors with `source` and `uncertainty` without disclosing tokens.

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

# Kaggle MCP proxy

Local-only HTTP MCP relay at `http://127.0.0.1:8791/mcp`, forwarding official Kaggle MCP and adding `local_kernel_status` and `local_kernel_delete` using the installed Kaggle CLI. `GET /health` is process liveness only. The relay reads `~/.kaggle/access_token`; it must be protected as an account credential. Any local user able to connect can invoke write tools. Never expose this unauthenticated endpoint publicly.

Run `go test ./...`. For a build, set `-ldflags "-X main.version=..."`. Configure `KAGGLE_PROXY_ADDR` only for `127.0.0.1`. The process needs CLI at `~/.local/bin/kaggle`. Upstream limits and authorization still apply. Status, session cancellation, outputs and GPU release are distinct; a queued response is not completion. CLI deletion is destructive. The proxy does not provide automatic GPU cleanup or guarantee retry safety. Additional CLI operations and broader MCP transport behavior remain unimplemented.

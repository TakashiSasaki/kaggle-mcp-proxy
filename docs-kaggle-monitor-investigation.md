# Kaggle notebook monitoring investigation (2026-12-09)

- `kernels list --mine --page-size 200 --format json` returned 35 entries: 32 references and 3 placeholders with empty reference, title `[Private Notebook]`, empty author and sentinel lastRunTime. The same placeholders appeared in official MCP `search_notebooks` with `PublicAndUsersPrivate` and user filter. Their actual ownership and identities are not established.
- Official MCP `get_notebook_info` for `takashi316/qwen4-gpu-llama-prebuilt-20261209` returned `current_version_number: 1`. `get_notebook_session_status` with `versionLabel: v1` returned `COMPLETE`. Enumerating known version labels may improve coverage; it does not prove all sessions, interactive sessions, deleted versions, or all owned notebooks can be enumerated.
- Kaggle CLI issue https://github.com/Kaggle/kaggle-cli/issues/1200 reports version suffixes ignored by `kernels status`; verify the installed CLI before using it for version-specific monitoring.
- The draft `scripts/watch_all_kaggle_kernels.py` fails closed on missing references. It has not been deployed and is not a complete solution. The existing single-job monitor remains enabled.

## Follow-up: interactive sessions and version status

- The installed `kagglesdk.kernels.services.kernels_api_service` exposes creation, cancellation, output and notebook/version-based status methods, but no account-wide interactive kernel-session listing method was found in the installed SDK search. The local proxy ledger records only requests that passed through that proxy or were explicitly registered, and can contain `outcome_unknown`; it is not an exhaustive list of live sessions. Operation completion is not proof of current session liveness.
- The official MCP search again returned the three redacted placeholders even with `PublicAndUsersPrivate` and the user filter; empty authors prevent asserting those entries belong to the account.
- A version-specific status request to a previously deleted probe returned permission denied; that does not demonstrate status of either version. One readable v1 returned COMPLETE, but independently tracking multiple simultaneously active executions remains unverified.
- No general monitor was activated: no account-wide discovery or per-interactive-session lifecycle source has been proven. Existing ten-minute TPU monitor remains authoritative only for its configured notebook's latest status.

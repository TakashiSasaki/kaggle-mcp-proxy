package main

import "strings"

// A client may truncate tools/list in the middle of a schema. Keep the
// CPU baseline visible in both discovery and each relevant tool summary.
const cpuGuidance = `CPU ("None") uses no GPU/TPU quota. Observed 4 logical CPUs and 30 GiB RAM. CPU sessions last up to 12 hours. Weekly CPU limit unknown.`

const acceleratorGuidance = `If both are allowed and compatible, prefer T4 for faster startup based on local trials. Either can queue for hours. One TpuV5E8 E5 run started over 30 hours after acknowledgement.`

const bridgeInstructions = `Kaggle MCP bridge. Respect required hardware. ` + cpuGuidance +
	` Check get_accelerator_quota before NvidiaTeslaT4 (CUDA) or TpuV5E8 (XLA). ` + acceleratorGuidance +
	` Prefer local_model_catalog for compact Kaggle Models search, pinned references and access checks. On model_consent_required ask the user to review the terms.` +
	` Use local_batch_submit for private Python and local_batch_lookup to recover run_id submissions. Poll local_kernel_status on the same owner/notebook/version. Avoid duplicates. After COMPLETE inspect result.reported_status via local_batch_lookup with include_result=true or follow next_read if omitted. Verify device and outputs via local_kernel_logs and local_kernel_result. Keep signed links and Jupyter data secret.`

// Append only to matching upstream descriptions. Keep upstream text and all
// schemas, annotations and routing intact. Quota and capacity are dynamic.
var bridgeGuidance = map[string]string{
	"get_accelerator_quota":              `Check time_used, time_reserved, total_time_allowed and quota_refresh_time. Remaining time and zero reservations do not guarantee a free session slot, worker or start time. For a CPU-only local_batch_submit, set machine_shape to "None". ` + cpuGuidance,
	"save_notebook":                      `For a new private Python batch prefer local_batch_submit for run_id recovery. Direct saves can duplicate work. For CPU-only runs disable both GPU and TPU and omit the accelerator shape. For accelerators check get_accelerator_quota and match the GPU or TPU flag to the requested shape. Queue time is separate from the session timeout. Verify the actual device in the worker. Recognized pinned model inputs are checked before saving. On model_consent_required ask the user to review terms on Kaggle.`,
	"list_models":                        `Prefer local_model_catalog for compact owner and text searches. Large responses omit model cards and usage text. Check fields_omitted and next_page_token.`,
	"get_model":                          `Large model cards are summarized. Use local_model_catalog with model set to owner/model to list variations.`,
	"list_model_variations":              `Prefer local_model_catalog with model set to owner/model. Large responses omit usage text. READY and license.agreement_required do not show account access.`,
	"get_model_variation":                `Large responses are summarized. Use local_model_catalog with a pinned model_source to check access.`,
	"list_model_variation_versions":      `Check each row's owner, model, framework and variation_slug. A page can include other variations. Reduce pageSize if too large.`,
	"list_model_variation_version_files": `For a compact file and permission check use local_model_catalog with model_source. Only model_consent_required confirms missing consent. Ask the user to review terms on Kaggle.`,
	"download_model_variation_version":   `Keep signed links private. Use local_model_catalog to check access and mount model_sources without transferring weights to the client.`,
	"create_notebook_session":            `Interactive sessions can consume compute. Check get_accelerator_quota before GPU/TPU. A requested machine shape or operation ID does not confirm allocation. If pending or disconnected use local_sessions_list, then local_session_recover with record_id when an operation is available. Avoid starting a duplicate session.`,
	"get_notebook_session_status":        `Use versionLabel such as v1. QUEUED can last hours even with quota. Recheck the same version with backoff using local_kernel_status. An empty response leaves status unknown. Avoid resubmitting. Verify device and application output after COMPLETE.`,
	"get_notebook_info":                  `Saved accelerator flags and machine shape show what was requested. Check local_kernel_status for scheduling and verify the device used for computation in logs or outputs.`,
}

func addBridgeGuidance(list []any) {
	for _, entry := range list {
		tool, ok := entry.(map[string]any)
		if !ok {
			continue
		}
		name, _ := tool["name"].(string)
		tip, ok := bridgeGuidance[name]
		if !ok {
			continue
		}
		description, _ := tool["description"].(string)
		note := "[Kaggle MCP bridge] " + tip
		if !strings.Contains(description, note) {
			if description != "" {
				description += "\n"
			}
			tool["description"] = description + note
		}
	}
}

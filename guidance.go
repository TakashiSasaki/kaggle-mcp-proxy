package main

import "strings"

// Keep general guidance short. Some clients repeat these instructions on
// every tool, while others display only the selected tool's description.
const bridgeInstructions = `Kaggle MCP bridge. For private Python runs use local_batch_submit with a unique run_id. Respect required hardware. Use CPU ("None") for small checks, NvidiaTeslaT4 for CUDA or TpuV5E8 for TPU-ready XLA. Check get_accelerator_quota before GPU/TPU. Queues can last hours despite quota. Recover via local_batch_lookup after a disconnect. Poll the same owner/notebook/version with local_kernel_status. Avoid duplicate runs. Even after COMPLETE verify the device and computation in local_kernel_logs and local_kernel_result. Keep signed links and Jupyter connection data secret.`

// Append only to matching upstream descriptions. Keep upstream text and all
// schemas, annotations and routing intact. Quota and capacity are dynamic.
var allocationGuidance = map[string]string{
	"get_accelerator_quota":       `Check time_used, time_reserved, total_time_allowed and quota_refresh_time before requesting GPU or TPU. Remaining time and zero reservations do not guarantee capacity, a free session slot or a start time. CPU-only jobs do not spend GPU/TPU quota. This response does not establish a weekly CPU limit.`,
	"save_notebook":               `For a new private Python batch prefer local_batch_submit for run_id recovery. Direct saves can duplicate work. For CPU-only runs disable both GPU and TPU and omit the accelerator shape. For accelerators check get_accelerator_quota and match the GPU or TPU flag to the requested shape. Queue time is separate from the session timeout. Verify the actual device in the worker.`,
	"create_notebook_session":     `Interactive sessions can consume compute. Check get_accelerator_quota before GPU/TPU. A requested machine shape or operation ID does not confirm allocation. If pending or disconnected use local_sessions_list, then local_session_recover with record_id when an operation is available. Avoid starting a duplicate session.`,
	"get_notebook_session_status": `Use versionLabel such as v1. QUEUED can last hours even with quota. Recheck the same version with backoff using local_kernel_status. An empty response leaves status unknown. Avoid resubmitting. Verify device and application output after COMPLETE.`,
	"get_notebook_info":           `Saved accelerator flags and machine shape show what was requested. Check local_kernel_status for scheduling and verify the device used for computation in logs or outputs.`,
}

func addAllocationGuidance(list []any) {
	for _, entry := range list {
		tool, ok := entry.(map[string]any)
		if !ok {
			continue
		}
		name, _ := tool["name"].(string)
		tip, ok := allocationGuidance[name]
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

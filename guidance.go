package main

import "strings"

// A client may truncate tools/list in the middle of a schema. Keep the
// CPU baseline visible in both discovery and each relevant tool summary.
const cpuGuidance = `CPU ("None") uses no GPU/TPU quota. Observed 4 logical CPUs and 30 GiB RAM. CPU sessions last up to 12 hours. Weekly CPU limit unknown.`

const acceleratorGuidance = `If both are allowed and compatible, prefer T4 for faster startup based on local trials. Either can queue for hours.`

const bridgeInstructions = `Kaggle MCP bridge. Respect required hardware. ` + cpuGuidance +
	` Check get_accelerator_quota before NvidiaTeslaT4 (CUDA) or TpuV5E8 (XLA). ` + acceleratorGuidance +
	` Use local_batch_submit for private Python and local_batch_lookup to recover run_id submissions. Poll local_kernel_status on the same owner/notebook/version. Avoid duplicates. After COMPLETE verify device and outputs via local_kernel_logs and local_kernel_result. Keep signed links and Jupyter data secret.`

// Append only to matching upstream descriptions. Keep upstream text and all
// schemas, annotations and routing intact. Quota and capacity are dynamic.
var allocationGuidance = map[string]string{
	"get_accelerator_quota":       `Check time_used, time_reserved, total_time_allowed and quota_refresh_time. Remaining time and zero reservations do not guarantee a free session slot, worker or start time. For a CPU-only local_batch_submit, set machine_shape to "None". ` + cpuGuidance,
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

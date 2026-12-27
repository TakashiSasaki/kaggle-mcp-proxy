package main

import "strings"

// A client may truncate tools/list in the middle of a schema. Keep the
// CPU baseline visible in both discovery and each relevant tool summary.
const cpuGuidance = `CPU ("None") uses no GPU/TPU quota. Observed 4 logical CPUs and 30 GiB RAM. Up to 12 hours/session. Weekly CPU limit unknown.`

const acceleratorGuidance = `If both are allowed and compatible, prefer T4 for startup based on local trials. Both can queue for hours. One TPU script started 30+ hours after acknowledgement.`

const bridgeInstructions = `Kaggle MCP bridge. Read ` + skillURI + ` via skills/get and resources/read, or use local_experiment_guide. Respect required hardware. ` + cpuGuidance +
	` Check get_accelerator_quota before NvidiaTeslaT4 (CUDA) or TpuV5E8 (XLA). ` + acceleratorGuidance +
	` Prefer local_model_catalog for compact Kaggle Models search, pinned references and access checks. On model_consent_required ask the user to review the terms.` +
	` Use flat arguments for local_* tools and nested request for official tools. Stage small private inputs with local_dataset_create. Recover via local_dataset_lookup, check READY and verify hashes in the worker. Choose local_batch_submit for unattended private Python or create_notebook_session for interactive Jupyter with a trusted client. Avoid duplicates. For interactive work save the session ID, recover via local_sessions_list and local_session_recover, and always clean up via cancel_notebook_session. Keep signed links and Jupyter data secret. For batches use local_batch_lookup with run_id. Poll local_kernel_status on the same owner/notebook/version. After COMPLETE inspect result.reported_status via local_batch_lookup with include_result=true or follow next_read if omitted. Verify device and outputs via local_kernel_logs and local_kernel_result.`

// Append only to matching upstream descriptions. Keep upstream text and all
// schemas, annotations and routing intact. Quota and capacity are dynamic.
var bridgeGuidance = map[string]string{
	"upload_dataset_file":                `This request describes a file. It does not accept its bytes or create a complete dataset. Use local_dataset_create for small private inputs or kaggle datasets create --keep-tabular for larger files. Protect upload links.`,
	"get_dataset_info":                   `Pass request.ownerSlug and datasetSlug. Verify ref, is_private and current_version_number. Confirm READY using get_dataset_status. Inspect list_dataset_files before attaching. A dataset reference can follow a newer version.`,
	"get_dataset_status":                 `Use request.ownerSlug and datasetSlug from local_dataset_create or local_dataset_lookup. Poll with backoff until READY. After an empty or unreadable reply retry only the read. Never repeat dataset creation on that evidence. Confirm privacy and version with get_dataset_info and contents with list_dataset_files before attaching.`,
	"list_dataset_files":                 `Set request.ownerSlug, datasetSlug and optional datasetVersionNumber. Follow pageToken. Check names, sizes and counts. Verify original SHA-256 in /kaggle/input before use. Mount via local_batch_submit.dataset_sources or save_notebook request.datasetDataSources.`,
	"cancel_notebook_session":            `Stop only your verified session using numeric request.kernelSessionId from creation. Never infer it from a notebook ID, version, run_id or record_id. For a batch without that ID, use local_batch_lookup and match the exact version in Kaggle session management. For interactive sessions delete your Jupyter kernel first if possible. Cancellation acknowledgement does not prove immediate quota release.`,
	"list_notebook_session_output":       `Use request.userName, kernelSlug and versionLabel (e.g. v1). An empty listing during a run is inconclusive. For live progress use local_kernel_logs. Read small JSON outputs with local_kernel_result.`,
	"download_notebook_output":           `Use request.ownerSlug, kernelSlug, versionNumber (integer) and filePath. Keep signed links secret. Prefer local_kernel_result for a small result.json with expected_run_id and expected_sha256.`,
	"search_notebooks":                   `To reconcile a save, use request.userNullable, group=PublicAndUsersPrivate and sortBy=DateCreated. Check the exact slug and version via get_notebook_info. Absence from a page alone does not justify resubmission.`,
	"get_accelerator_quota":              `Send {"request":{}}. Check time_used, time_reserved, total_time_allowed and quota_refresh_time. Recheck after cleanup. During interactive startup time_used can rise and later fall. Zero reserved does not guarantee a free session slot. Queued GPU batches can occupy slots. Reconcile existing runs via local_batch_lookup. ` + cpuGuidance,
	"save_notebook":                      `For a new private Python batch prefer local_batch_submit for run_id recovery. Direct saves can duplicate work. To stage interactive inputs use kernelExecutionTypeNullable=QuickSave with a fresh private script, modelDataSources and datasetDataSources. Verify local_kernel_metadata before create_notebook_session. For CPU-only runs disable both GPU and TPU and omit the accelerator shape. For accelerators check get_accelerator_quota and match the GPU or TPU flag to the requested shape. Queue time is separate from the session timeout. Verify the actual device in the worker. Recognized pinned model inputs are checked before saving. On model_consent_required ask the user to review terms on Kaggle.`,
	"list_models":                        `Prefer local_model_catalog for compact owner and text searches. Large responses omit model cards and usage text. Check fields_omitted and next_page_token.`,
	"get_model":                          `Large model cards are summarized. Use local_model_catalog with model set to owner/model to list variations.`,
	"list_model_variations":              `Prefer local_model_catalog with model set to owner/model. Large responses omit usage text. READY and license.agreement_required do not show account access.`,
	"get_model_variation":                `Large responses are summarized. Use local_model_catalog with a pinned model_source to check access.`,
	"list_model_variation_versions":      `Check each row's owner, model, framework and variation_slug. A page can include other variations. Reduce pageSize if too large.`,
	"list_model_variation_version_files": `For a compact file and permission check use local_model_catalog with model_source. Only model_consent_required confirms missing consent. Ask the user to review terms on Kaggle.`,
	"download_model_variation_version":   `Keep signed links private. Use local_model_catalog to check access and mount model_sources without transferring weights to the client.`,
	"create_notebook_session":            `Start interactive Jupyter on an existing notebook. For unattended scripts prefer local_batch_submit. Check get_accelerator_quota and exclude duplicates first. Set request.slug=owner/notebook and machineShapeNullable (e.g. NvidiaTeslaT4). Save metadata.kernelSessionId. Match the operation in local_sessions_list and pass its record_id to local_session_recover. For CPU omit the shape. Pre-attach data with save_notebook QuickSave. A trusted Jupyter client must execute the code and verify devices and mounts. Reuse one model for multiple tasks. For Git publication use a new work branch and scoped worker secret, never put tokens in code. Keep URLs secret. Delete your kernel and call cancel_notebook_session for this session even after failure.`,
	"get_notebook_session_status":        `Pass request.userName, kernelSlug and versionLabel (e.g. v1). For QUEUED use local_kernel_status on the same version with backoff. An empty result is inconclusive. After COMPLETE verify the device and outputs with local_kernel_result.`,
	"get_notebook_info":                  `Use request.userName, kernelSlug and versionLabel (e.g. v1). Check the saved source and inputs. Flags describe requested hardware. Verify the actual device in the worker and check local_kernel_status separately.`,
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

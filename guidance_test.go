package main

import (
	"encoding/json"
	"reflect"
	"strings"
	"testing"
)

func requireGuidance(t *testing.T, got string, terms ...string) {
	t.Helper()
	for _, term := range terms {
		if !strings.Contains(got, term) {
			t.Errorf("missing %q in %q", term, got)
		}
	}
}

func TestAllocationInstructionsAcrossProtocols(t *testing.T) {
	for _, fields := range []string{
		`"serverInfo":{"name":"Kaggle.Web"},"protocolVersion":"2025-06-18"`,
		`"supportedVersions":["2026-07-28"],"resultType":"complete","ttlMs":0`,
	} {
		response := `{"id":1,"jsonrpc":"2.0","result":{` + fields + `,"instructions":"Upstream instructions."}}`
		raw, ok := identifyProxy([]byte(response), "application/json")
		var reply struct{ Result struct{ Instructions string } }
		if !ok || json.Unmarshal(raw, &reply) != nil {
			t.Fatal("invalid discovery response")
		}
		requireGuidance(t, reply.Result.Instructions, "Kaggle MCP bridge", "local_batch_submit", cpuGuidance, acceleratorGuidance,
			`CPU ("None")`, "NvidiaTeslaT4", "TpuV5E8", "get_accelerator_quota", "hours",
			"local_batch_lookup", "local_kernel_status", "local_kernel_logs", "local_kernel_result",
			"COMPLETE", "secret", "Upstream instructions.", "local_model_catalog", "model_consent_required",
			"flat arguments", "nested request", "create_notebook_session", "local_sessions_list", "local_session_recover", "cancel_notebook_session")
	}
}

func TestGuidancePreservesUpstreamCatalog(t *testing.T) {
	fields := map[string][]string{
		"upload_dataset_file":                {"bytes", "local_dataset_create", "--keep-tabular"},
		"get_dataset_info":                   {"is_private", "current_version_number", "READY", "list_dataset_files"},
		"get_dataset_status":                 {"ownerSlug", "datasetSlug", "READY", "local_dataset_lookup", "get_dataset_info", "retry only the read"},
		"list_dataset_files":                 {"datasetVersionNumber", "pageToken", "SHA-256", "/kaggle/input", "dataset_sources", "datasetDataSources"},
		"cancel_notebook_session":            {"kernelSessionId", "Jupyter", "quota", "local_batch_lookup", "exact version", "session management"},
		"list_notebook_session_output":       {"versionLabel", "local_kernel_logs", "local_kernel_result"},
		"download_notebook_output":           {"versionNumber", "filePath", "signed links", "expected_run_id"},
		"search_notebooks":                   {"PublicAndUsersPrivate", "DateCreated", "get_notebook_info"},
		"get_accelerator_quota":              {"time_used", "time_reserved", "total_time_allowed", "quota_refresh_time", "session slot", "cleanup", "interactive", cpuGuidance},
		"create_notebook_session":            {"get_accelerator_quota", "local_sessions_list", "local_session_recover", "record_id", "cancel_notebook_session", "machineShapeNullable", "secret", "QuickSave", "multiple tasks", "work branch", "local_batch_submit", "Jupyter client"},
		"save_notebook":                      {"local_batch_submit", "CPU-only", "GPU", "TPU", "timeout", "model_consent_required", "QuickSave", "datasetDataSources", "local_kernel_metadata"},
		"list_models":                        {"local_model_catalog", "fields_omitted", "next_page_token"},
		"get_model":                          {"summarized", "local_model_catalog"},
		"list_model_variations":              {"local_model_catalog", "agreement_required", "account access"},
		"get_model_variation":                {"summarized", "model_source"},
		"list_model_variation_versions":      {"variation_slug", "pageSize"},
		"list_model_variation_version_files": {"local_model_catalog", "model_consent_required", "user"},
		"download_model_variation_version":   {"signed links", "model_sources"},
		"get_notebook_session_status":        {"QUEUED", "backoff", "local_kernel_status", "COMPLETE"},
		"get_notebook_info":                  {"requested", "device"},
	}
	if len(fields) != len(bridgeGuidance) {
		t.Fatal("review the set of annotated upstream tools")
	}
	for name, terms := range fields {
		t.Run(name, func(t *testing.T) {
			tool := map[string]any{
				"name": name, "description": "Original guidance.",
				"inputSchema": map[string]any{"type": "object", "properties": map[string]any{"request": map[string]any{}}},
				"annotations": map[string]any{"readOnlyHint": true},
				"_meta":       map[string]any{"id": json.Number("9007199254740993")},
			}
			before, _ := json.Marshal(tool)
			addBridgeGuidance([]any{tool})
			description := tool["description"].(string)
			if !strings.HasPrefix(description, "Original guidance.\n[Kaggle MCP bridge] ") {
				t.Fatal("missing original or unattributed bridge guidance")
			}
			requireGuidance(t, description, terms...)
			addBridgeGuidance([]any{tool})
			if description != tool["description"] {
				t.Fatal("duplicated guidance")
			}
			tool["description"] = "Original guidance."
			after, _ := json.Marshal(tool)
			if string(after) != string(before) {
				t.Fatal("unexpected schema or metadata change")
			}
		})
	}
	unrelated := []any{nil, "skip", map[string]any{"name": 12},
		map[string]any{"name": "unrelated", "description": "Keep this."},
		map[string]any{"name": "local_batch_submit", "description": "Standalone."}}
	before, _ := json.Marshal(unrelated)
	addBridgeGuidance(unrelated)
	after, _ := json.Marshal(unrelated)
	if string(before) != string(after) {
		t.Fatal("changed unrelated entries")
	}
}

func TestLocalToolsExplainAllocationWithoutServerInstructions(t *testing.T) {
	fields := batchSubmitTool["inputSchema"].(map[string]any)["properties"].(map[string]any)
	shape := fields["machine_shape"].(map[string]any)
	if !reflect.DeepEqual(shape["enum"], batchShapes) || shape["type"] != "string" {
		t.Fatal("changed shape contract")
	}
	requireGuidance(t, shape["description"].(string), `"None"`, "CPU", "30 GiB", "12 hours",
		"NvidiaTeslaT4", "CUDA", "TpuV5E8", "JAX/XLA", "Availability varies", "verify")
	requireGuidance(t, fields["timeout_seconds"].(map[string]any)["description"].(string), "Queue time", "separate")
	tools := map[string]string{}
	for _, a := range additions {
		tools[a["name"].(string)] = a["description"].(string)
	}
	requireGuidance(t, tools["local_dataset_create"], "private", "1 MiB", "SHA-256", "upload_id", "local_dataset_lookup", "QuickSave", "READY", "dataset_sources")
	requireGuidance(t, tools["local_dataset_lookup"], "outcome_unknown", "next_read", "get_dataset_info")
	requireGuidance(t, fields["dataset_sources"].(map[string]any)["description"].(string), "local_dataset_create", "READY", "hashes")
	requireGuidance(t, tools["local_batch_submit"], "run_id", "local_batch_lookup", "single model load", "get_accelerator_quota", cpuGuidance, acceleratorGuidance)
	requireGuidance(t, tools["local_batch_submit"], "session management", "kernelSessionId", "excludes queue time")
	requireGuidance(t, tools["local_batch_lookup"], "cancellation_guidance", "CANCEL_REQUESTED", "Stopping local polling")
	requireGuidance(t, tools["local_batch_submit"], "model_consent_required", "user", "batch_gpu_session_limit", "flat arguments", "create_notebook_session", "cleanup")
	requireGuidance(t, tools["local_sessions_list"], "record_id", "local_session_recover", "outcome_unknown")
	requireGuidance(t, tools["local_session_register"], "session_id", "local_sessions_list", "operation")
	requireGuidance(t, tools["local_session_recover"], "operation_error", "Jupyter", "cancel_notebook_session", "secret", "local_state", "next_read")
	requireGuidance(t, tools["local_kernel_logs"], "persisted", "follow", "incomplete", "local_kernel_result", "Jupyter", "create_notebook_session")
	requireGuidance(t, tools["local_kernel_delete"], "irreversible", "entire notebook", "cancel_notebook_session")
	requireGuidance(t, tools["local_model_catalog"], "local_batch_submit.model_sources")
	requireGuidance(t, tools["local_batch_lookup"], "next_read", "result_requested", "include_result")
	requireGuidance(t, fields["code"].(map[string]any)["description"].(string), "result.json", "started", "finished", "SHA-256")
	requireGuidance(t, shape["description"].(string), "FP16", "FP32", "BF16")
	for name, description := range tools {
		if len(description) > 900 {
			t.Errorf("%s: keep per-tool guidance compact", name)
		}
	}

	requireGuidance(t, fields["model_sources"].(map[string]any)["description"].(string), "local_model_catalog", "model_access_check", "model_consent_required")
	requireGuidance(t, tools["local_model_catalog"], "model_source", "model_consent_required", "Never accept", "untrusted")
	requireGuidance(t, cpuGuidance, `CPU ("None")`, "Observed", "4 logical CPUs", "30 GiB", "12 hours", "Weekly CPU limit unknown")
	requireGuidance(t, acceleratorGuidance, "allowed and compatible", "prefer T4", "local trials", "queue for hours")
	requireGuidance(t, tools["local_batch_lookup"], "QUEUED", "RUNNING", "progress_read", "same version", "allocation", "reported_grading")
	requireGuidance(t, tools["local_kernel_result"], "reported_grading", "ungraded")
	for _, name := range []string{"local_batch_lookup", "local_sessions_list", "local_model_catalog"} {
		requireGuidance(t, tools[name], "experiment_guide")
	}
	requireGuidance(t, tools["local_kernel_status"], "QUEUED", "timeout_seconds", "same version", "COMPLETE", "report.success")
	requireGuidance(t, tools["local_kernel_metadata"], "request", "actual device")
	requireGuidance(t, tools["local_kernel_result"], "report.success", "CPU/GPU/TPU", "untrusted", "answer_correct", "answers_correct", "seconds_to_script_start")
}

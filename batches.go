package main

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"
)

// Kaggle model names can contain internal dots (e.g. qwen-lm/qwen2.5).
const modelRefPattern = `[a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+([.][a-zA-Z0-9_-]+)*`

var (
	runIDPattern    = regexp.MustCompile(`^[a-z0-9]+(-[a-z0-9]+)*$`)
	ownerPattern    = regexp.MustCompile(`^[a-zA-Z0-9_][a-zA-Z0-9_-]*$`)
	modelPattern    = regexp.MustCompile(`^` + modelRefPattern + `/[a-zA-Z0-9_-]+/[a-zA-Z0-9_.-]+/[1-9][0-9]*$`)
	batchShapes     = []string{"None", "NvidiaTeslaT4", "NvidiaL4", "NvidiaL4X1", "NvidiaTeslaA100", "NvidiaH100", "NvidiaRtxPro6000", "TpuV5E8", "TpuV6E8"}
	runIDSchema     = map[string]any{"type": "string", "description": "Unique non-secret experiment ID chosen before sending. Include it in result.json as run_id. Reuse it only to recover this submission.", "pattern": runIDPattern.String(), "minLength": 8, "maxLength": 48}
	batchSubmitTool = map[string]any{
		"name":        "local_batch_submit",
		"description": `Submit one private Python batch with flat arguments. Save run_id and code first. Group tasks for a single model load. Recover via local_batch_lookup. A retained ID prevents redispatch. Plan cancellation via Kaggle session management. No kernelSessionId in the receipt. timeout_seconds excludes queue time. Internet off by default. Check get_accelerator_quota before GPU/TPU. On batch_gpu_session_limit check saved versions and pending jobs before retrying. Use create_notebook_session only after excluding duplicates and planning Jupyter cleanup. On model_consent_required ask the user to review terms. ` + cpuGuidance + ` ` + acceleratorGuidance,
		"inputSchema": map[string]any{
			"type": "object", "additionalProperties": false, "required": []string{"run_id", "owner", "code", "machine_shape", "timeout_seconds"},
			"properties": map[string]any{
				"run_id":          runIDSchema,
				"owner":           map[string]any{"type": "string", "description": "Authenticated Kaggle username. The proxy generates a fresh notebook slug.", "pattern": ownerPattern.String()},
				"code":            map[string]any{"type": "string", "description": "Literal Python with real newlines. Write /kaggle/working/result.json (up to 65536 bytes) with run_id, boolean success, device, outputs and UTC started/finished timestamps. Log the file SHA-256. Never embed secrets.", "minLength": 1},
				"machine_shape":   map[string]any{"type": "string", "description": `Use the string "None" for free CPU only (4 logical CPUs and 30 GiB RAM observed, up to 12 hours per session, separate from GPU/TPU time). Choose NvidiaTeslaT4 for CUDA. Use FP16 with FP32 accumulation for mixed precision on T4. No native BF16. Check the GPU count before sharding. Use TpuV5E8 for TPU-compatible code such as JAX/XLA when a long wait is acceptable. One TpuV5E8 run took over 30 hours from receipt to script start. Availability varies. Respect the requested device and verify it at runtime.`, "enum": batchShapes},
				"timeout_seconds": map[string]any{"type": "integer", "description": "Requested runtime in seconds including setup and model loading. Queue time is separate and may be much longer. Set a separate deadline for checking a pending job.", "minimum": 1, "maximum": 2147483647},
				"enable_internet": map[string]any{"type": "boolean", "description": "Allow the notebook to access the internet (default false)."},
				"model_sources":   map[string]any{"type": "array", "description": "Attach Kaggle Models offline. Use pinned owner/model/framework/variation/version references from local_model_catalog. A failed model_access_check stops before dispatch. Only model_consent_required confirms missing consent.", "items": map[string]any{"type": "string", "pattern": modelPattern.String()}},
				"dataset_sources": map[string]any{"type": "array", "description": "Kaggle owner/dataset references. Use local_dataset_create for small private inputs. Confirm READY and verify file hashes in the worker. Keep model weights in model_sources.", "items": map[string]any{"type": "string"}},
				"kernel_sources":  map[string]any{"type": "array", "description": "Kaggle owner/notebook[/version] inputs. Verify mounted artifacts independently.", "items": map[string]any{"type": "string"}},
			},
		},
		"annotations": map[string]any{"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": true},
	}
	batchLookupTool = map[string]any{
		"name":        "local_batch_lookup",
		"description": "Recover by run_id after local_batch_submit or a disconnect. Check receipt.problem, observation.metadata_verified and scheduler_status. For QUEUED or RUNNING follow next_read on the same version with backoff. If asked to stop, see cancellation_guidance. Stopping local polling leaves the batch active. CANCEL_REQUESTED is pending. While RUNNING, progress_read suggests a short private log snapshot. After COMPLETE set include_result=true or use local_kernel_result if result_requested is false. Inspect result.reported_status, actual device and answers. For task lists check result.reported_grading before counting correct answers. result.reported_timing separates seconds_to_script_start from script_seconds when timestamps exist. Neither measures exact allocation time. Never submits or cancels. See experiment_guide for checks and timings.",
		"inputSchema": map[string]any{
			"type": "object", "additionalProperties": false, "required": []string{"run_id"},
			"properties": map[string]any{"run_id": runIDSchema,
				"include_result": map[string]any{"type": "boolean", "description": "With refresh=true, read result.json only after metadata matches and scheduler COMPLETE. Checks run_id. Default false."},
				"refresh":        map[string]any{"type": "boolean", "description": "Check Kaggle now (default true). False only reads the local record."}},
		},
		"annotations": map[string]any{"readOnlyHint": true, "idempotentHint": true, "openWorldHint": true},
	}
)

type batchInputs struct {
	Models   []string `json:"model_sources,omitempty"`
	Datasets []string `json:"dataset_sources,omitempty"`
	Kernels  []string `json:"kernel_sources,omitempty"`
}

type batchArgs struct {
	RunID    string `json:"run_id"`
	Owner    string `json:"owner"`
	Code     string `json:"code"`
	Shape    string `json:"machine_shape"`
	Timeout  int32  `json:"timeout_seconds"`
	Internet bool   `json:"enable_internet"`
	batchInputs
}

func validRunID(id string) bool {
	return len(id) >= 8 && len(id) <= 48 && runIDPattern.MatchString(id)
}

func validModelSource(ref string) bool {
	return modelPattern.MatchString(ref) && !strings.Contains(ref, "/../") && !strings.Contains(ref, "/./")
}

func (a batchArgs) valid() bool {
	if !validRunID(a.RunID) || !ownerPattern.MatchString(a.Owner) || strings.TrimSpace(a.Code) == "" || a.Timeout <= 0 {
		return false
	}
	for _, ref := range a.Models {
		if !validModelSource(ref) {
			return false
		}
	}
	for _, ref := range a.Datasets {
		if !kernelRef.MatchString(ref) || strings.Count(ref, "/") != 1 {
			return false
		}
	}
	for _, ref := range a.Kernels {
		if !kernelRef.MatchString(ref) {
			return false
		}
	}
	for _, shape := range batchShapes {
		if a.Shape == shape {
			return true
		}
	}
	return false
}

func (a batchArgs) saveRequest(ref string) map[string]any {
	_, slug, _ := strings.Cut(ref, "/")
	req := map[string]any{
		"slugNullable": ref, "newTitleNullable": strings.ReplaceAll(slug, "-", " "),
		"languageNullable": "python", "kernelTypeNullable": "script", "textNullable": a.Code,
		"kernelExecutionTypeNullable": "SaveAndRunAll", "sessionTimeoutSecondsNullable": a.Timeout,
		"isPrivateNullable": true, "enableInternetNullable": a.Internet,
		"enableGpuNullable": strings.HasPrefix(a.Shape, "Nvidia"), "enableTpuNullable": strings.HasPrefix(a.Shape, "Tpu"),
	}
	if a.Shape != "None" {
		req["machineShapeNullable"] = a.Shape
	}
	if len(a.Models) > 0 {
		req["modelDataSources"] = a.Models
	}
	if len(a.Datasets) > 0 {
		req["datasetDataSources"] = a.Datasets
	}
	if len(a.Kernels) > 0 {
		req["kernelDataSources"] = a.Kernels
	}
	return req
}

// Compare source lists independently of ordering and framework capitalization.
// Some Kaggle responses omit the version of a kernel input. A difference
// remains unverified instead of silently accepting the unversioned input.
func (in batchInputs) hash() string {
	sets := [][]string{in.Models, in.Datasets, in.Kernels}
	for i, items := range sets {
		items = append([]string{}, items...)
		for j := range items {
			items[j] = strings.ToLower(items[j])
		}
		sort.Strings(items)
		sets[i] = items
	}
	b, _ := json.Marshal(sets)
	return digest(b)
}

// Kaggle can return owner/slug for a pinned owner/slug/version input.
// Keep a second digest for diagnosis only. It never satisfies inputs_match.
func (in batchInputs) withoutKernelVersionsHash() string {
	changed := false
	in.Kernels = append([]string(nil), in.Kernels...)
	for i, ref := range in.Kernels {
		if strings.Count(ref, "/") == 2 {
			in.Kernels[i] = ref[:strings.LastIndexByte(ref, '/')]
			changed = true
		}
	}
	if !changed {
		return ""
	}
	return in.hash()
}

type batchRecord struct {
	RunID           string `json:"run_id"`
	Notebook        string `json:"notebook"`
	Version         int    `json:"version_number,omitempty"`
	State           string `json:"state"`
	RequestHash     string `json:"request_sha256"`
	SourceHash      string `json:"source_sha256"`
	InputHash       string `json:"inputs_sha256"`
	UnversionedHash string `json:"inputs_without_kernel_versions_sha256,omitempty"`
	Shape           string `json:"machine_shape"`
	Timeout         int32  `json:"timeout_seconds"`
	Internet        bool   `json:"enable_internet"`
	Created         string `json:"created_at"`
	Updated         string `json:"updated_at"`
	Problem         string `json:"problem,omitempty"`
	SessionLimit    int    `json:"session_limit,omitempty"`
}

type batchLedger struct {
	Version int                    `json:"version"`
	Batches map[string]batchRecord `json:"batches"`
}

var errBatchConflict = errors.New("run_id conflict")
var errBatchAbsent = errors.New("run_id not found")
var errBatchExists = errors.New("receipt already recorded")

// Only the request that durably inserts the intent can send save_notebook.
// No lock is held during network I/O. A crash even just before sending leaves
// a conservative outcome_unknown record that cannot be replayed as a write.
func (s *proxyServer) batches(write bool, fn func(map[string]batchRecord) error) error {
	path := filepath.Join(filepath.Dir(s.ledgerPath()), "batches.json")
	return withStateLock(path, func() error {
		var ledger batchLedger
		raw, err := os.ReadFile(path)
		if os.IsNotExist(err) {
			ledger = batchLedger{Version: 1, Batches: make(map[string]batchRecord)}
		} else if err != nil || !validObject(raw) || json.Unmarshal(raw, &ledger) != nil || ledger.Version != 1 || ledger.Batches == nil {
			return errors.New("invalid or unreadable batch ledger")
		}
		for key, entry := range ledger.Batches {
			if !validRunID(key) || entry.RunID != key || !kernelRef.MatchString(entry.Notebook) ||
				strings.Count(entry.Notebook, "/") != 1 || !hexDigest.MatchString(entry.RequestHash) || !hexDigest.MatchString(entry.SourceHash) || !hexDigest.MatchString(entry.InputHash) ||
				(entry.UnversionedHash != "" && !hexDigest.MatchString(entry.UnversionedHash)) {
				return errors.New("invalid batch record")
			}
		}
		if err := fn(ledger.Batches); err != nil {
			return err
		}
		if !write {
			return nil
		}
		return storeJSON(path, ledger)
	})
}

func (a batchArgs) requestHash() string {
	request, _ := json.Marshal(a)
	return digest(request)
}

func (s *proxyServer) readBatch(runID string) (batchRecord, error) {
	var rec batchRecord
	err := s.batches(false, func(all map[string]batchRecord) error {
		var ok bool
		rec, ok = all[runID]
		if !ok {
			return errBatchAbsent
		}
		return nil
	})
	return rec, err
}

func (s *proxyServer) beginBatch(a batchArgs) (batchRecord, bool, error) {
	var rec batchRecord
	hash := a.requestHash()
	created := false
	err := s.batches(true, func(all map[string]batchRecord) error {
		if previous, ok := all[a.RunID]; ok {
			if previous.RequestHash != hash {
				return errBatchConflict
			}
			rec = previous
			return errBatchExists
		}
		id, err := randomRecordID()
		if err != nil {
			return err
		}
		prefix := a.RunID[:min(len(a.RunID), 24)]
		ref := a.Owner + "/mcp-" + strings.TrimRight(prefix, "-") + "-" + id[:16]
		now := nowUTC()
		rec = batchRecord{RunID: a.RunID, Notebook: ref, State: "outcome_unknown", Created: now, Updated: now,
			RequestHash: hash, SourceHash: digest([]byte(a.Code)), InputHash: a.batchInputs.hash(), UnversionedHash: a.batchInputs.withoutKernelVersionsHash(),
			Shape: a.Shape, Timeout: a.Timeout, Internet: a.Internet}
		all[a.RunID] = rec
		created = true
		return nil
	})
	if errors.Is(err, errBatchExists) {
		return rec, false, nil
	}
	return rec, created, err
}

func (s *proxyServer) finishBatch(rec batchRecord) error {
	return s.batches(true, func(all map[string]batchRecord) error {
		before, ok := all[rec.RunID]
		if !ok || before.RequestHash != rec.RequestHash || before.Notebook != rec.Notebook || before.State != "outcome_unknown" {
			return errBatchConflict
		}
		all[rec.RunID] = rec
		return nil
	})
}

// Replays and conflicts must not depend on today's license or network.
// Do not hold the ledger lock over a network call. If a concurrent submit
// won the race during a failed check, return its receipt or conflict.
func (s *proxyServer) prepareBatch(ctx context.Context, a batchArgs) (batchRecord, bool, error) {
	if len(a.Models) > 0 {
		rec, err := s.readBatch(a.RunID)
		if errors.Is(err, errBatchAbsent) {
			if failure := s.checkModels(ctx, a.Models, false); failure != nil {
				rec, err = s.readBatch(a.RunID)
				if errors.Is(err, errBatchAbsent) {
					return batchRecord{}, false, failure
				}
			}
		}
		if err == nil {
			if rec.RequestHash != a.requestHash() {
				return batchRecord{}, false, errBatchConflict
			}
			return rec, false, nil
		}
		if !errors.Is(err, errBatchAbsent) {
			return batchRecord{}, false, err
		}
	}
	// The atomic beginBatch remains the only authority to dispatch.
	return s.beginBatch(a)
}

func (s *proxyServer) batchSubmit(ctx context.Context, w http.ResponseWriter, m message) {
	var a batchArgs
	if len(m.ID) == 0 || string(m.ID) == "null" || !strictArguments(m, &a) || !a.valid() {
		toolFailure(w, m, "invalid_argument", "Provide run_id, owner, Python code, supported machine_shape, positive timeout_seconds and valid source references. No submission was made.")
		return
	}
	rec, created, err := s.prepareBatch(ctx, a)
	if failure, ok := err.(modelCheckFailure); ok {
		failure["run_id"] = a.RunID
		replyJSON(w, m.ID, failure, true)
		return
	}
	if errors.Is(err, errBatchConflict) {
		toolFailure(w, m, "run_id_conflict", "That run_id is already bound to different arguments. Use local_batch_lookup. No new submission was made.")
		return
	}
	if err != nil {
		toolFailure(w, m, "batch_ledger_unavailable", "Cannot persist or check the run_id. No new submission was made. Preserve existing records.")
		return
	}
	if created {
		// Once the intent is durable, a downstream disconnect must not lose
		// the upstream receipt. The detached call has a separate hard limit.
		send, cancel := context.WithTimeout(context.WithoutCancel(ctx), defaultHTTPTimeout)
		defer cancel()
		obj, callErr := s.callKaggle(send, "save_notebook", a.saveRequest(rec.Notebook))
		ref, _ := obj["ref"].(string)
		v, _ := strconv.Atoi(savedVersion(obj))
		if strings.TrimPrefix(ref, "/code/") == rec.Notebook && v > 0 {
			rec.Version = v
			rec.State = "submitted"
		}
		if callErr != nil {
			rec.setSaveProblem(callErr.Error())
		} else if problem := saveProblem(obj); problem != "" {
			rec.State = "save_error"
			rec.setSaveProblem(problem)
		} else if rec.Version != 1 {
			rec.State = "outcome_unknown"
			rec.Problem = "unexpected_reference_or_version"
		}
		rec.Updated = nowUTC()
		if err := s.finishBatch(rec); err != nil {
			replyJSON(w, m.ID, map[string]any{"receipt": rec, "error_kind": "receipt_not_persisted", "error": "The save may have succeeded. Keep this receipt and use local_batch_lookup. Do not resubmit."}, true)
			return
		}
	}
	result := map[string]any{"receipt": rec, "replayed": !created, "application_verified": false,
		"next": "Use local_batch_lookup with this run_id to verify the saved source and scheduler. Inspect local_kernel_result after completion."}
	if rec.State != "submitted" {
		result["error_kind"] = rec.State
		result["error"] = "A version may already exist. Do not submit again. Use local_batch_lookup with this run_id."
		if rec.SessionLimit > 0 {
			result["error_kind"] = rec.Problem
			result["error"] = "Kaggle reported a batch session limit during save. A weekly quota balance does not establish slot availability."
			result["next"] = "Check local_batch_lookup and the exact notebook version before any retry. Wait for a free session. Do not cancel other jobs without authorization."
		}
		if rec.Problem == saveConsentRequired {
			result["error_kind"] = saveConsentRequired
			result["user_action_required"] = true
			result["next"] = "Kaggle reported missing consent during save. Check local_batch_lookup before any retry. The affected input is unknown. Verify each model_source with local_model_catalog and ask the user to review applicable terms on Kaggle."
		}
	}
	replyJSON(w, m.ID, result, rec.State != "submitted")
}

func (s *proxyServer) batchLookup(ctx context.Context, w http.ResponseWriter, m message) {
	a := struct {
		RunID         string `json:"run_id"`
		Refresh       bool   `json:"refresh"`
		IncludeResult bool   `json:"include_result"`
	}{Refresh: true}
	if !strictArguments(m, &a) || !validRunID(a.RunID) {
		toolFailure(w, m, "invalid_argument", "Provide the run_id used by local_batch_submit.")
		return
	}
	if a.IncludeResult && !a.Refresh {
		toolFailure(w, m, "invalid_argument", "include_result requires refresh=true.")
		return
	}
	rec, err := s.readBatch(a.RunID)
	if errors.Is(err, errBatchAbsent) {
		toolFailure(w, m, "run_id_not_found", "No local receipt. This does not establish whether Kaggle has a job. Verify the proxy, state directory and notebook before submitting.")
		return
	}
	if err != nil {
		toolFailure(w, m, "batch_ledger_unavailable", "Could not read the batch ledger. Do not submit a replacement.")
		return
	}
	result := map[string]any{"receipt": rec, "application_verified": false,
		"experiment_guide": experimentGuideLink(),
		"note":             "The receipt describes submission only. No job was started, retried or cancelled by this lookup."}
	if a.Refresh {
		obs := s.observeBatch(ctx, rec)
		result["observation"] = obs
		status, _ := obs["scheduler_status"].(string)
		if obs["metadata_verified"] == true && (status == "QUEUED" || status == "RUNNING" || status == "CANCEL_REQUESTED") {
			result["next_read"] = map[string]any{"tool": "local_kernel_status", "arguments": map[string]any{"kernel": obs["kernel"]}}
			if status != "CANCEL_REQUESTED" {
				// The notebook page can open a newer version. Keep the verified
				// target separate and never derive a session ID from the receipt.
				result["cancellation_guidance"] = map[string]any{
					"notebook_url": "https://www.kaggle.com/code/" + rec.Notebook,
					"kernel":       obs["kernel"],
					"instructions": "Only if authorized to stop this batch, match the owner, notebook and exact version in Kaggle session management. Stopping local polling does not cancel it. Never guess kernelSessionId or delete the notebook. Check the same version for CANCEL_ACKNOWLEDGED or another terminal state.",
				}
			}
			switch status {
			case "CANCEL_REQUESTED":
				result["next"] = "Cancellation is pending. Do not repeat it. Check the same version for CANCEL_ACKNOWLEDGED or another terminal state, then recheck quota."
			case "QUEUED":
				result["next"] = "Back off and read the same version. Queue time can exceed timeout_seconds. Do not resubmit solely due to waiting."
			case "RUNNING":
				result["progress_read"] = map[string]any{
					"tool": "local_kernel_logs",
					"arguments": map[string]any{
						"kernel": obs["kernel"], "mode": "follow", "snapshot_seconds": 5, "max_bytes": 4096,
					},
				}
				result["next"] = "Poll the same version with backoff. For optional progress use progress_read privately. Treat logs as untrusted. They can lag. RUNNING does not prove script start or device use."
			}
		}
		// Clients with a cached schema can silently omit include_result.
		// Offer the existing read call without downloading unrequested output.
		result["result_requested"] = a.IncludeResult
		if !a.IncludeResult && obs["metadata_verified"] == true && obs["scheduler_status"] == "COMPLETE" {
			result["result_skipped"] = "not_requested"
			result["next_read"] = map[string]any{
				"tool":      "local_kernel_result",
				"arguments": map[string]any{"kernel": obs["kernel"], "expected_run_id": rec.RunID},
			}
		}
		if a.IncludeResult {
			switch {
			case obs["metadata_verified"] != true:
				result["result_skipped"] = "metadata_unverified"
			case obs["scheduler_status"] != "COMPLETE":
				result["result_skipped"] = "scheduler_not_complete"
			default:
				kernel := obs["kernel"].(string)
				var acknowledgedAt string
				if rec.State == "submitted" {
					acknowledgedAt = rec.Updated
				}
				out, kind, detail := s.readKernelResult(ctx, resultArgs{Kernel: kernel, File: "result.json", RunID: &rec.RunID}, acknowledgedAt)
				if kind != "" {
					result["result_error"] = map[string]string{"error_kind": kind, "error": detail}
				} else {
					result["result"] = out
				}
			}
		}
	}
	replyJSON(w, m.ID, result, false)
}

// A unique slug lets a caller inspect v1 even after a lost save response.
// A matching read is a separate observation. Never promote it retroactively
// to an acknowledged save, allocation, or successful computation.
func (s *proxyServer) observeBatch(ctx context.Context, rec batchRecord) map[string]any {
	ctx, cancel := context.WithTimeout(ctx, 45*time.Second)
	defer cancel()
	owner, slug, _ := strings.Cut(rec.Notebook, "/")
	version := strconv.Itoa(max(1, rec.Version))
	ref := rec.Notebook + "/" + version
	obs := map[string]any{"kernel": ref, "observed_at": nowUTC(), "metadata_verified": false}
	obj, err := s.callKaggle(ctx, "get_notebook_info", map[string]string{
		"userName": owner, "kernelSlug": slug, "versionLabel": "v" + version,
	})
	if err != nil {
		obs["lookup_error"] = err.Error()
		obs["uncertainty"] = "The notebook could not be checked. Do not resubmit on this evidence."
		return obs
	}
	meta, _ := obj["metadata"].(map[string]any)
	blob, _ := obj["blob"].(map[string]any)
	src, sourceOK := blob["source"].(string)
	match := sourceOK && digest([]byte(src)) == rec.SourceHash
	obs["source_match"] = match
	if meta["ref"] != rec.Notebook || stringID(meta["current_version_number"]) != version || !match {
		obs["uncertainty"] = "The saved reference, version or exact source could not be matched. Inspect Kaggle before taking any action."
		return obs
	}
	var inputs struct {
		Models       []string `json:"model_data_sources"`
		Datasets     []string `json:"dataset_data_sources"`
		Kernels      []string `json:"kernel_data_sources"`
		Competitions []string `json:"competition_data_sources"`
	}
	raw, _ := json.Marshal(meta)
	known := json.Unmarshal(raw, &inputs) == nil
	inputHash := (batchInputs{inputs.Models, inputs.Datasets, inputs.Kernels}).hash()
	inputMatch := known && len(inputs.Competitions) == 0 && inputHash == rec.InputHash
	flagsMatch := meta["enable_gpu"] == strings.HasPrefix(rec.Shape, "Nvidia") && meta["enable_tpu"] == strings.HasPrefix(rec.Shape, "Tpu")
	settingsMatch := flagsMatch && meta["is_private"] == true && meta["machine_shape"] == rec.Shape && meta["enable_internet"] == rec.Internet &&
		meta["language"] == "python" && meta["kernel_type"] == "script"
	obs["accelerator_flags_match"] = flagsMatch
	obs["inputs_match"] = inputMatch
	obs["settings_match"] = settingsMatch
	obs["metadata_verified"] = inputMatch && settingsMatch
	uncertainty := "Only the saved source, inputs, language, privacy, internet, accelerator flags and requested shape were compared. Verify mount hashes, the actual device and the application result."
	if !inputMatch || !settingsMatch {
		uncertainty = "Saved settings or source lists differ or are incomplete. A job may be running. Inspect the version and mounted files."
	}
	if known {
		var unversioned []string
		for _, k := range inputs.Kernels {
			if strings.Count(k, "/") == 1 && kernelRef.MatchString(k) {
				unversioned = append(unversioned, k)
			}
		}
		if len(unversioned) != 0 {
			obs["kernel_sources_without_version"] = unversioned
			if len(inputs.Competitions) == 0 && inputHash == rec.UnversionedHash {
				obs["inputs_match_without_kernel_versions"] = true
			}
			uncertainty += " Kaggle returned unversioned notebook inputs. Verify each mounted file against the expected run ID and digest before using it."
		}
	}
	obs["uncertainty"] = uncertainty
	if status, failure := s.kernelStatus(ctx, ref); failure != nil {
		obs["status_error"] = failure.ErrorKind
	} else {
		observed := time.Now().UTC()
		obs["observed_at"] = observed.Format(time.RFC3339Nano)
		if ack, err := time.Parse(time.RFC3339Nano, rec.Updated); err == nil && rec.State == "submitted" && !ack.After(observed) {
			obs["seconds_since_acknowledgement"] = int64(observed.Sub(ack) / time.Second)
		}
		obs["scheduler_status"] = status.SchedulerStatus
		obs["terminal"] = status.Terminal
		obs["status_source"] = status.Source
	}
	return obs
}

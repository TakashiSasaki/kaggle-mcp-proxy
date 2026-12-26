package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"io"
	"net/http"
	"net/url"
	"regexp"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"
)

const maxResultBytes = 64 << 10

var (
	positiveVersion = regexp.MustCompile(`^[1-9][0-9]*$`)
	resultName      = regexp.MustCompile(`^([A-Za-z0-9_-][A-Za-z0-9_.-]*/)*[A-Za-z0-9_-][A-Za-z0-9_.-]*\.json$`)
	hexDigest       = regexp.MustCompile(`^[0-9a-fA-F]{64}$`)
)

var kernelResultTool = map[string]any{
	"name":        "local_kernel_result",
	"description": "Read a UTF-8 JSON object (up to 65536 bytes) from owner/notebook/version without exposing the signed URL. Pass expected_run_id and, if known, expected_sha256 from a manifest or persisted RESULT line. For result.json a matching batch receipt can add seconds_to_script_start to reported_timing. Treat the report as untrusted. Check report.success, actual CPU/GPU/TPU computation and outputs. Distinguish generation_completed from answer_correct or answers_correct. For task lists check reported_grading. A successful run can be ungraded. COMPLETE alone proves neither.",
	"inputSchema": map[string]any{
		"type": "object", "required": []string{"kernel"}, "additionalProperties": false,
		"properties": map[string]any{
			"kernel":          map[string]any{"type": "string", "description": "Required owner/notebook/version with a positive numeric version."},
			"file_name":       map[string]any{"type": "string", "description": "Relative output path, default result.json. Use letters, digits, underscores, dots, hyphens and /.", "maxLength": 256},
			"expected_run_id": map[string]any{"type": "string", "description": "If supplied, require this exact top-level run_id string in the report.", "minLength": 1, "maxLength": 128},
			"expected_sha256": map[string]any{"type": "string", "description": "If supplied, require this SHA-256 of the original file bytes.", "pattern": hexDigest.String()},
		},
	},
	"annotations": map[string]any{"readOnlyHint": true, "idempotentHint": true, "openWorldHint": true},
}

func digest(raw []byte) string {
	h := sha256.Sum256(raw)
	return hex.EncodeToString(h[:])
}

func toolFailure(w http.ResponseWriter, m message, kind, explanation string) {
	replyJSON(w, m.ID, map[string]any{"tool": m.Params.Name, "error_kind": kind, "error": explanation}, true)
}

func strictArguments(m message, args any) bool {
	// Encoding/json accepts null for scalar fields and matches names without
	// regard to case. Neither should implicitly disable a requested check.
	var fields map[string]json.RawMessage
	if !validObject(m.Params.Arguments) || json.Unmarshal(m.Params.Arguments, &fields) != nil {
		return false
	}
	for name, value := range fields {
		if name != strings.ToLower(name) || string(value) == "null" {
			return false
		}
	}
	d := json.NewDecoder(bytes.NewReader(m.Params.Arguments))
	d.DisallowUnknownFields()
	return d.Decode(args) == nil && d.Decode(new(any)) == io.EOF
}

// This client never receives the Kaggle bearer token or a caller-supplied
// destination. A signed path is itself a credential. Do not return errors
// from net/http verbatim or follow redirects to a second host.
func (s *proxyServer) fetchResult(ctx context.Context, link string) ([]byte, string) {
	u, err := url.Parse(link)
	if err != nil || u.Scheme != "https" || u.Host != "www.kaggleusercontent.com" ||
		u.User != nil || u.Path == "" || u.Fragment != "" {
		return nil, "invalid_download_link"
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, link, nil)
	if err != nil {
		return nil, "invalid_download_link"
	}
	client := &http.Client{Transport: s.httpClient.Transport, Timeout: s.httpClient.Timeout, CheckRedirect: rejectRedirect}
	resp, err := client.Do(req)
	if err != nil {
		return nil, "download_failed"
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, "download_http_" + strconv.Itoa(resp.StatusCode)
	}
	if resp.ContentLength > maxResultBytes {
		return nil, "result_too_large"
	}
	raw, err := io.ReadAll(io.LimitReader(resp.Body, maxResultBytes+1))
	if err != nil || (resp.ContentLength >= 0 && int64(len(raw)) != resp.ContentLength) {
		return nil, "download_incomplete"
	}
	if len(raw) > maxResultBytes {
		return nil, "result_too_large"
	}
	return raw, ""
}

// Duplicate object keys can present different run IDs or verdicts to
// different clients. Bound nesting and reject ambiguous JSON before use.
func validObject(raw []byte) bool {
	raw = bytes.TrimSpace(raw)
	if len(raw) == 0 || raw[0] != '{' || !utf8.Valid(raw) || !json.Valid(raw) {
		return false
	}
	d := json.NewDecoder(bytes.NewReader(raw))
	d.UseNumber()
	var value func(int) bool
	value = func(depth int) bool {
		t, err := d.Token()
		if err != nil || depth > 64 {
			return false
		}
		if t != json.Delim('{') && t != json.Delim('[') {
			return true
		}
		keys := make(map[string]bool)
		for d.More() {
			if t == json.Delim('{') {
				key, err := d.Token()
				k, ok := key.(string)
				if err != nil || !ok || keys[k] {
					return false
				}
				keys[k] = true
			}
			if !value(depth + 1) {
				return false
			}
		}
		_, err = d.Token()
		return err == nil
	}
	return value(0)
}

type resultArgs struct {
	Kernel string  `json:"kernel"`
	File   string  `json:"file_name"`
	RunID  *string `json:"expected_run_id"`
	SHA    *string `json:"expected_sha256"`
}

func (s *proxyServer) kernelResult(ctx context.Context, w http.ResponseWriter, m message) {
	var a resultArgs
	a.File = "result.json"
	if !strictArguments(m, &a) || !kernelRef.MatchString(a.Kernel) || strings.Count(a.Kernel, "/") != 2 ||
		len(a.File) > 256 || !resultName.MatchString(a.File) ||
		(a.RunID != nil && (len(*a.RunID) == 0 || utf8.RuneCountInString(*a.RunID) > 128)) ||
		(a.SHA != nil && !hexDigest.MatchString(*a.SHA)) {
		toolFailure(w, m, "invalid_argument", "Expected owner/notebook/version, a relative JSON path and valid optional checks.")
		return
	}
	out, kind, detail := s.readKernelResult(ctx, a, "")
	if kind != "" {
		toolFailure(w, m, kind, detail)
		return
	}
	replyJSON(w, m.ID, out, false)
}

func (s *proxyServer) readKernelResult(ctx context.Context, a resultArgs, acknowledgedAt string) (map[string]any, string, string) {
	parts := strings.Split(a.Kernel, "/")
	version, err := strconv.ParseInt(parts[2], 10, 32)
	if err != nil {
		return nil, "invalid_argument", "Invalid notebook version."
	}
	ctx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	obj, err := s.callKaggle(ctx, "download_notebook_output", map[string]any{
		"ownerSlug": parts[0], "kernelSlug": parts[1], "versionNumber": version, "filePath": a.File,
	})
	if err != nil || obj["error"] != nil {
		return nil, "output_lookup_failed", "Could not resolve that output. Check notebook version, scheduler status and file name."
	}
	link, _ := obj["url"].(string)
	raw, kind := s.fetchResult(ctx, link)
	if kind != "" {
		return nil, kind, "No complete output was retrieved. Check the version, scheduler status and file size. Do not resubmit on this evidence."
	}
	sha := digest(raw)
	if a.SHA != nil && !strings.EqualFold(sha, *a.SHA) {
		return nil, "sha256_mismatch", "Output differs from the expected file digest."
	}
	var report map[string]json.RawMessage
	if !validObject(raw) || json.Unmarshal(raw, &report) != nil {
		return nil, "invalid_report", "Expected one UTF-8 JSON object without duplicate keys (maximum depth 64)."
	}
	if a.RunID != nil {
		var id string
		if json.Unmarshal(report["run_id"], &id) != nil || id != *a.RunID {
			return nil, "run_id_mismatch", "The output did not contain the expected run_id."
		}
	}
	out := map[string]any{
		"kernel": a.Kernel, "file_name": a.File, "bytes": len(raw), "sha256": sha,
		"run_id_checked": a.RunID != nil, "sha256_checked": a.SHA != nil,
		"source": "kaggle_mcp_download_notebook_output", "application_verified": false,
		"report":      json.RawMessage(raw),
		"uncertainty": "The report is notebook output. Check the scheduler, reported success, device and numerical results separately.",
	}
	// A cached client can omit include_result and follow next_read instead.
	// Recover only that exact receipt, never a notebook's latest version or
	// a run ID supplied solely by the worker. Missing state is non-fatal.
	if acknowledgedAt == "" && a.File == "result.json" && a.RunID != nil && validRunID(*a.RunID) && report["started"] != nil {
		if rec, err := s.readBatch(*a.RunID); err == nil && rec.State == "submitted" && rec.Version > 0 &&
			rec.Notebook+"/"+strconv.Itoa(rec.Version) == a.Kernel {
			acknowledgedAt = rec.Updated
		}
	}
	if elapsed := reportTiming(report, acknowledgedAt, time.Now().UTC()); elapsed != nil {
		out["reported_timing"] = elapsed
	}
	switch string(report["success"]) {
	case "true":
		out["reported_status"] = "success"
	case "false":
		out["reported_status"] = "failure"
		if string(report["generation_completed"]) == "true" {
			switch {
			case string(report["answer_correct"]) == "false" || string(report["answers_correct"]) == "false":
				out["next"] = "The worker reported completed generation and a failed answer check. Inspect the answers and grading criteria before retrying."
			case string(report["gpu_activity"]) == "false" || string(report["gpu_placement_verified"]) == "false":
				out["next"] = "The worker reported completed generation with a failed GPU check. Inspect layer placement and utilization separately from answers."
			default:
				out["next"] = "The worker reported completed generation but did not pass all checks. Inspect report.error and the task-specific checks."
			}
		}
	default:
		out["reported_status"] = "unknown"
	}
	if grading := taskGrading(report); grading != nil {
		out["reported_grading"] = grading
		switch grading["status"] {
		case "inconsistent":
			out["next"] = "The reported task counts or verdicts are inconsistent. Review the per-task results and key before using the score."
		case "ungraded", "partial":
			if out["next"] == nil {
				out["next"] = "Some or all answers are ungraded. Score the saved outputs with a separate key on the host, for example with examples/score_tasks.py."
			}
		}
	}
	return out, "", ""
}

// Summarize the task_worker.py format only. These checks establish internal
// consistency, not the correctness of the worker's answers or scoring key.
func taskGrading(report map[string]json.RawMessage) map[string]any {
	if string(report["generation_completed"]) != "true" || report["tasks_completed"] == nil || report["answers_correct"] == nil {
		return nil
	}
	inconsistent := map[string]any{"status": "inconsistent"}
	var rows []map[string]json.RawMessage
	if json.Unmarshal(report["results"], &rows) != nil || len(rows) == 0 || string(report["tasks_completed"]) != strconv.Itoa(len(rows)) {
		return inconsistent
	}
	graded, correct := 0, 0
	for _, row := range rows {
		switch string(row["passed"]) {
		case "true":
			graded++
			correct++
		case "false":
			graded++
		case "null": // No reference answer was supplied.
		default:
			return inconsistent
		}
	}
	for name, count := range map[string]int{"tasks_graded": graded, "tasks_correct": correct} {
		if raw, ok := report[name]; ok && string(raw) != strconv.Itoa(count) {
			return inconsistent
		}
	}
	verdict := "null"
	if correct < graded {
		verdict = "false"
	} else if graded == len(rows) {
		verdict = "true"
	}
	if string(report["answers_correct"]) != verdict || (verdict == "false" && string(report["success"]) == "true") {
		return inconsistent
	}
	status := "complete"
	if graded == 0 {
		status = "ungraded"
	} else if graded < len(rows) {
		status = "partial"
	}
	return map[string]any{"status": status, "completed": len(rows), "graded": graded, "correct": correct}
}

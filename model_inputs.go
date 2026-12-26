package main

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
)

// requestedModelSources reads both generated SDK field spellings. It never
// treats an absent or malformed source list as a successful verification.
func requestedModelSources(arguments json.RawMessage) ([]string, error) {
	var a struct {
		Request struct {
			Model  []string `json:"modelDataSources"`
			Setter []string `json:"modelDataSourcesSetter"`
		} `json:"request"`
	}
	if err := json.Unmarshal(arguments, &a); err != nil {
		return nil, err
	}
	return append(a.Request.Model, a.Request.Setter...), nil
}
func withSaveWarning(data []byte, ct string, warning map[string]any) ([]byte, bool) {
	raw, ok := extractJSONRPCPayload(ct, data)
	if !ok {
		return nil, false
	}
	var envelope map[string]any
	if decodeNumbers(raw, &envelope) != nil {
		return nil, false
	}
	result, ok := envelope["result"].(map[string]any)
	if !ok {
		return nil, false
	}
	c, _ := result["content"].([]any)
	b, _ := json.Marshal(warning)
	result["content"] = append(c, map[string]any{"type": "text", "text": string(b)})
	result["isError"] = true
	encoded, err := json.Marshal(envelope)
	return encoded, err == nil
}
func (s *proxyServer) verifySavedModels(m message, data []byte, ct string) ([]byte, bool) {
	requested, err := requestedModelSources(m.Params.Arguments)
	if err != nil || len(requested) == 0 {
		return nil, false
	}
	obj := contentObject(data, ct)
	if obj == nil || saveProblem(obj) != "" {
		return nil, false
	}
	ref, _ := obj["ref"].(string)
	ref = strings.TrimPrefix(ref, "/code/")
	if !kernelRef.MatchString(ref) || strings.Count(ref, "/") != 1 {
		return withSaveWarning(data, ct, map[string]any{"error": "model input verification unavailable", "uncertainty": "Save may have succeeded, but the returned notebook reference was invalid or absent. Do not retry blindly."})
	}
	version := savedVersion(obj)
	if version == "" {
		return withSaveWarning(data, ct, map[string]any{"error": "model input verification unavailable", "uncertainty": "No positive saved version number was returned. The notebook may be running. Check before retrying."})
	}
	ref += "/" + version
	dir, err := os.MkdirTemp("", "kaggle-model-check-*")
	if err != nil {
		return withSaveWarning(data, ct, map[string]any{"error": "model input verification unavailable", "uncertainty": "Save may have succeeded; local metadata directory could not be created. Do not retry blindly."})
	}
	defer os.RemoveAll(dir)
	ctx, cancel := context.WithTimeout(context.Background(), s.cliTimeout)
	defer cancel()
	_, _, _, _, _, err = s.runCommandBounded(ctx, defaultMaxLogBytes, "kernels", "pull", ref, "-p", dir, "-m")
	var metadata struct {
		ModelSources []string `json:"model_sources"`
	}
	raw, readErr := os.ReadFile(filepath.Join(dir, "kernel-metadata.json"))
	if err != nil || readErr != nil || len(raw) > 1<<20 || json.Unmarshal(raw, &metadata) != nil {
		return withSaveWarning(data, ct, map[string]any{"error": "model input verification unavailable", "uncertainty": "Save may have succeeded; version metadata could not be verified. Do not retry blindly."})
	}
	found := map[string]bool{}
	for _, x := range metadata.ModelSources {
		found[strings.ToLower(strings.TrimSpace(x))] = true
	}
	var missing []string
	for _, x := range requested {
		if !found[strings.ToLower(strings.TrimSpace(x))] {
			missing = append(missing, x)
		}
	}
	if len(missing) > 0 {
		return withSaveWarning(data, ct, map[string]any{"error": "requested model inputs not present in saved notebook metadata", "missing_model_sources": missing, "uncertainty": "The saved version may exist or be running. Check the returned version and inputs before retrying."})
	}
	// Metadata does not prove mounted files or runtime placement.
	return nil, false
}

func savedVersion(obj map[string]any) string {
	for _, key := range []string{"version_number", "versionNumber"} {
		if n := stringID(obj[key]); positiveVersion.MatchString(n) {
			return n
		}
	}
	return ""
}

// Only retain allowlisted session-limit fields, never arbitrary save text.
var batchLimitPattern = regexp.MustCompile(`(?i)^maximum batch (GPU|TPU|CPU) session count of ([1-9][0-9]{0,3}) reached[.]?$`)

func batchLimitMessage(value any) string {
	message, _ := value.(string)
	if obj, ok := value.(map[string]any); ok {
		message, _ = obj["message"].(string)
	}
	if len(message) > 128 {
		return ""
	}
	return batchLimitPattern.FindString(strings.TrimSpace(message))
}

func (rec *batchRecord) setSaveProblem(problem string) {
	if fields := batchLimitPattern.FindStringSubmatch(problem); fields != nil {
		rec.Problem = "batch_" + strings.ToLower(fields[1]) + "_session_limit"
		rec.SessionLimit, _ = strconv.Atoi(fields[2])
		return
	}
	rec.Problem = problem
}

func saveProblem(obj map[string]any) string {
	if v := obj["error"]; v != nil && v != "" && v != false {
		if modelErrorText(v) == consentRequired {
			return saveConsentRequired
		}
		if message := batchLimitMessage(v); message != "" {
			return message
		}
		return "save_error"
	}
	for _, field := range []string{
		"invalidModelSources", "invalid_model_sources",
		"invalidDatasetSources", "invalid_dataset_sources",
		"invalidKernelSources", "invalid_kernel_sources",
		"invalidCompetitionSources", "invalid_competition_sources",
	} {
		if items, ok := obj[field].([]any); ok && len(items) > 0 {
			return field
		}
	}
	return ""
}

// Some saves return a domain error inside an otherwise successful MCP call.
// Keep the upstream content, including a version that may already be running.
func markSaveErrors(data []byte, ct string) ([]byte, bool) {
	raw, ok := extractJSONRPCPayload(ct, data)
	var response struct {
		Result struct {
			Structured map[string]any `json:"structuredContent"`
			Content    []struct {
				Text string `json:"text"`
			} `json:"content"`
			IsError bool `json:"isError"`
		} `json:"result"`
	}
	if !ok || decodeNumbers(raw, &response) != nil {
		return nil, false
	}
	if msg := upstreamErrorKind(raw, batchLimitMessage); msg != "" {
		var rec batchRecord
		rec.setSaveProblem(msg)
		return withSaveWarning(raw, "application/json", map[string]any{
			"error_kind": rec.Problem, "session_limit": rec.SessionLimit,
			"uncertainty": "Check for a saved version. An available weekly quota does not imply a free batch session."})
	}
	if response.Result.IsError {
		if modelErrorKind(raw) == consentRequired {
			return withSaveWarning(raw, "application/json", map[string]any{
				"error_kind": saveConsentRequired, "user_action_required": true,
				"error": "Kaggle reported missing consent during save. Check for a saved version and verify each model_source with local_model_catalog before retrying.",
			})
		}
		return nil, false
	}
	problem := saveProblem(response.Result.Structured)
	for _, part := range response.Result.Content {
		var obj map[string]any
		if problem == "" && decodeNumbers([]byte(part.Text), &obj) == nil {
			problem = saveProblem(obj)
		}
	}
	if problem == "" {
		return nil, false
	}
	return withSaveWarning(raw, "application/json", map[string]any{
		"error": "Kaggle reported a save or input error", "error_kind": problem,
		"uncertainty": "A notebook version may have been saved or started. Inspect its state and inputs before retrying.",
	})
}

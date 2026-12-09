package main

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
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
	if json.Unmarshal(raw, &envelope) != nil {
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
	if obj == nil || obj["error"] != nil {
		return nil, false
	}
	ref, _ := obj["ref"].(string)
	ref = strings.TrimPrefix(ref, "/code/")
	if !kernelRef.MatchString(ref) {
		return withSaveWarning(data, ct, map[string]any{"error": "model input verification unavailable", "uncertainty": "Save may have succeeded, but the returned notebook reference was invalid or absent. Do not retry blindly."})
	}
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
		return withSaveWarning(data, ct, map[string]any{"error": "model input verification unavailable", "uncertainty": "Save may have succeeded; current metadata could not be verified. Do not retry blindly."})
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
		return withSaveWarning(data, ct, map[string]any{"error": "requested model inputs not present in current notebook metadata", "missing_model_sources": missing, "uncertainty": "The saved version may exist or be running. CLI metadata can reflect a later concurrent version; check version and inputs before retrying."})
	}
	// Latest metadata is an observation, not proof of exact returned version.
	return nil, false
}

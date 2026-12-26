package main

import (
	"context"
	"encoding/json"
	"net/http"
	"strconv"
	"strings"
	"time"
)

const (
	modelFileTool   = "list_model_variation_version_files"
	consentRequired = "model_consent_required"
	// A failure while saving can refer to a dataset or competition too.
	// Only a model-specific endpoint can establish which model was denied.
	saveConsentRequired = "terms_consent_required"
	maxModelSource      = 640
)

func addModelSource(req map[string]any, source string) bool {
	if len(source) > maxModelSource || !validModelSource(source) {
		return false
	}
	p := strings.Split(source, "/")
	framework := catalogFramework(p[2])
	version, err := strconv.ParseInt(p[4], 10, 32)
	if framework == "" || err != nil {
		return false
	}
	req["ownerSlug"], req["modelSlug"], req["framework"], req["instanceSlug"], req["versionNumber"] = p[0], p[1], framework, p[3], version
	return true
}

func modelFileRow(m map[string]any) map[string]any {
	name, _ := m["name"].(string)
	if !catalogText(name, 1024) {
		return nil
	}
	row := map[string]any{"name": name}
	if size := catalogCount(m["size"]); size != "" {
		row["size"] = size
	}
	return row
}

// Match only explicit provider errors. Published model cards, file names,
// agreement_required, READY and HTTP 403 alone are never proof of missing consent.
func modelErrorText(value any) string {
	message, _ := value.(string)
	if obj, ok := value.(map[string]any); ok {
		message, _ = obj["message"].(string)
	}
	if len(message) > 256 {
		return ""
	}
	switch strings.TrimSuffix(strings.ToLower(strings.TrimSpace(message)), ".") {
	case "user has not consented to terms of use", "user has not consented to the terms of use":
		return consentRequired
	case "not found":
		return "model_not_found"
	case "permission denied", "access denied", "forbidden":
		return "model_access_denied"
	case "unauthenticated", "unauthorized":
		return "authentication_required"
	}
	return ""
}

func modelErrorKind(raw []byte) string {
	return upstreamErrorKind(raw, modelErrorText)
}

func upstreamErrorKind(raw []byte, classify func(any) string) string {
	var e struct {
		Error  map[string]any `json:"error"`
		Result struct {
			IsError    bool           `json:"isError"`
			Structured map[string]any `json:"structuredContent"`
			Content    []struct {
				Text string `json:"text"`
			} `json:"content"`
		} `json:"result"`
	}
	if json.Unmarshal(raw, &e) != nil {
		return ""
	}
	if kind := classify(e.Error); kind != "" {
		return kind
	}
	if kind := classify(e.Result.Structured["error"]); kind != "" {
		return kind
	}
	if kind := classify(e.Result.Structured["message"]); e.Result.IsError && kind != "" {
		return kind
	}
	for _, part := range e.Result.Content {
		if kind := classify(part.Text); e.Result.IsError && kind != "" {
			return kind
		}
		if !e.Result.IsError && !strings.Contains(part.Text, `"error"`) {
			continue
		}
		var obj map[string]any
		if json.Unmarshal([]byte(part.Text), &obj) == nil {
			for _, key := range []string{"error", "message"} {
				if key == "message" && !e.Result.IsError {
					continue
				}
				if kind := classify(obj[key]); kind != "" {
					return kind
				}
			}
		}
	}
	return ""
}

func modelAccessError(source, kind string) map[string]any {
	out := map[string]any{"error_kind": kind, "access_status": "unknown", "error": "Could not confirm model file access. Consent status is unknown.", "next_step": "Check the exact model source and account. Recheck with local_model_catalog before submitting."}
	if len(source) <= maxModelSource && validModelSource(source) {
		out["model_source"] = source
		parts := strings.Split(source, "/")
		out["model_url"] = "https://www.kaggle.com/models/" + parts[0] + "/" + parts[1]
	}
	switch kind {
	case consentRequired:
		out["agreement_required"] = true
		out["access_status"] = "consent_required"
		out["user_action_required"] = true
		out["error"] = "Kaggle reports that this account has not consented to the model terms of use."
		out["next_step"] = "Ask the account owner to review the terms on Kaggle and accept only if they agree. Never consent for them. Then recheck this model_source with local_model_catalog."
	case "model_not_found", "upstream_http_404":
		out["access_status"] = "not_found"
		out["error"] = "Kaggle could not find this model or version for this account. Check the reference and visibility."
	case "model_access_denied", "upstream_http_403":
		out["access_status"] = "denied"
		out["error"] = "Kaggle denied access without confirming a consent issue."
	case "authentication_required", "upstream_http_401", "token_unavailable":
		out["access_status"] = "authentication_required"
		out["error"] = "Check the bridge account and Kaggle authentication."
	case "invalid_model_source":
		out["error"] = "Unsupported or invalid model reference. Check the framework and numeric version with local_model_catalog."
	}
	return out
}

type modelCheckFailure map[string]any

func (f modelCheckFailure) Error() string { return "model access check failed" }

func (s *proxyServer) checkFirstModelFile(ctx context.Context, req map[string]any) string {
	obj, err := s.callKaggle(ctx, modelFileTool, req)
	if err != nil {
		return err.Error()
	}
	files, _ := obj["files"].([]any)
	if len(files) == 1 {
		if file, _ := files[0].(map[string]any); modelFileRow(file) != nil {
			return ""
		}
	}
	return "model_files_unconfirmed"
}

// A one-file metadata read asks Kaggle about this exact version. Do not
// download the file, cache individual consents or infer them from license names.
func (s *proxyServer) checkModels(ctx context.Context, sources []string, allowLegacy bool) modelCheckFailure {
	ctx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	seen := map[string]bool{}
	for index, source := range sources {
		if seen[source] {
			continue
		}
		seen[source] = true
		req := map[string]any{"pageSize": 1}
		kind := "invalid_model_source"
		if addModelSource(req, source) {
			kind = s.checkFirstModelFile(ctx, req)
			if kind == "" {
				continue
			}
		} else if allowLegacy {
			continue
		}
		out := modelAccessError(source, kind)
		out["model_index"] = index
		out["stage"] = "model_access_check"
		out["submitted"] = false
		return out
	}
	return nil
}

// Direct save_notebook also accepts legacy forms other than pinned Kaggle
// Models references. Only preflight recognized pinned inputs on that route.
func (s *proxyServer) checkSaveModels(ctx context.Context, w http.ResponseWriter, m message) bool {
	sources, err := requestedModelSources(m.Params.Arguments)
	if err != nil || len(sources) == 0 {
		return false
	}
	if failure := s.checkModels(ctx, sources, true); failure != nil {
		replyJSON(w, m.ID, failure, true)
		return true
	}
	return false
}

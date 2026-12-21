package main

import (
	"bytes"
	"encoding/json"
	"net/http"
	"strings"
)

// Retain small upstream responses. A single large card or usage guide can
// exceed the context of an agent even with pageSize=1. Name any projection,
// preserve pagination, and reject an oversized page rather than dropping rows.
func handleModelRead(w http.ResponseWriter, m message, data []byte, ct string, status int) bool {
	switch m.Params.Name {
	case "list_models", "get_model", "list_model_variations", "get_model_variation", "list_model_variation_versions", modelFileTool, "download_model_variation_version":
	default:
		return false
	}
	var a struct {
		Request struct {
			OwnerSlug, ModelSlug, Framework, InstanceSlug string
			VersionNumber                                 json.Number
		}
	}
	_ = json.Unmarshal(m.Params.Arguments, &a)
	p := a.Request
	ref := p.OwnerSlug + "/" + p.ModelSlug
	raw, ok := extractJSONRPCPayload(ct, data)
	if ok {
		// Never attach a projection or consent warning to a different call.
		var reply struct {
			ID json.RawMessage `json:"id"`
		}
		if json.Unmarshal(raw, &reply) != nil || !matchingRPCID(m.ID, reply.ID) {
			toolFailure(w, m, "upstream_rpc_error", "The Kaggle response did not match the request ID.")
			return true
		}
		kind := modelErrorKind(raw)
		if kind == consentRequired || kind != "" && (m.Params.Name == modelFileTool || m.Params.Name == "download_model_variation_version") {
			source := ref + "/" + strings.ToLower(p.Framework) + "/" + p.InstanceSlug + "/" + p.VersionNumber.String()
			out := modelAccessError(source, kind)
			if len(ref) <= 256 && catalogRef.MatchString(ref) {
				out["model_url"] = "https://www.kaggle.com/models/" + ref
			}
			replyJSON(w, m.ID, out, true)
			return true
		}
	}
	if len(data) <= maxCatalogBytes {
		return false
	}
	if status == http.StatusOK && ok {
		obj := contentObject(raw, "application/json")
		if out := compactModelRead(m.Params.Name, ref, obj); out != nil {
			out["fields_omitted"] = true
			out["source"] = m.Params.Name
			out["upstream_bytes"] = len(data)
			if b, err := json.Marshal(out); err == nil && len(b) <= maxCatalogBytes {
				replyJSON(w, m.ID, out, false)
				return true
			}
		}
	}
	replyJSON(w, m.ID, map[string]any{
		"error_kind": "model_response_too_large", "error": "Large Kaggle Models response withheld. Use local_model_catalog or a smaller page. No partial page was returned.",
		"upstream_bytes": len(data), "limit_bytes": maxCatalogBytes, "tool": m.Params.Name,
	}, true)
	return true
}

func matchingRPCID(want, got json.RawMessage) bool {
	if bytes.Equal(want, got) {
		return len(got) > 0
	}
	var a, b string
	return len(want) > 0 && len(got) > 0 && want[0] == '"' && got[0] == '"' && json.Unmarshal(want, &a) == nil && json.Unmarshal(got, &b) == nil && a == b
}

func compactModelRead(name, ref string, obj map[string]any) map[string]any {
	if len(obj) == 0 || obj["error"] != nil {
		return nil
	}
	a := catalogArgs{}
	switch name {
	case "list_models", "list_model_variations":
		if name == "list_model_variations" {
			if !catalogRef.MatchString(ref) || len(ref) > 256 {
				return nil
			}
			a.Model = &ref
		}
		// Direct callers may have selected an upstream page larger than the
		// local default. Project the entire requested page or return an error.
		a.PageSize = 100
		out := a.project(obj)
		if out == nil {
			return nil
		}
		if total, ok := out["reported_total"]; ok {
			out["total_results"] = total
			delete(out, "reported_total")
		}
		if a.Model != nil {
			original, _ := obj["instances"].([]any)
			rows, _ := out["variations"].([]map[string]any)
			for i, row := range rows {
				v, _ := original[i].(map[string]any)
				row["owner_slug"], row["model_slug"], row["slug"], row["framework"] = v["owner_slug"], v["model_slug"], v["slug"], v["framework"]
				delete(row, "instance_slug")
				if _, ok := v["license"].(map[string]any); ok {
					row["license"] = map[string]any{"name": row["license_name"], "agreement_required": row["agreement_required"]}
					delete(row, "license_name")
					delete(row, "agreement_required")
				}
			}
			out["instances"] = rows
			delete(out, "variations")
		}
		return out
	case "get_model":
		if obj["ref"] != ref {
			return nil
		}
		row := a.modelRow(obj)
		if row != nil {
			row["next_step"] = "Use local_model_catalog with this ref as model for variations."
		}
		return row
	case "get_model_variation":
		if obj["slug"] == nil || obj["framework"] == nil {
			return nil
		}
		row := map[string]any{"next_step": "Use local_model_catalog with model_source to verify access and list files."}
		for _, k := range []string{"slug", "framework", "version_number", "license_name", "total_uncompressed_bytes"} {
			if v, ok := obj[k]; ok {
				row[k] = v
			}
		}
		return row
	}
	return nil
}

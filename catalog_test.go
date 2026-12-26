package main

import (
	"encoding/json"
	"net/http"
	"reflect"
	"strings"
	"testing"
)

const catalogName = "local_model_catalog"
const testSource = "qwen-lm/qwen2.5/transformers/0.5b/1"

func decodeModelRead(t *testing.T, r *http.Request) (string, map[string]any) {
	t.Helper()
	if r.Header.Get("Mcp-Method") != "" {
		return decodeInternalCall(t, r)
	}
	var m struct {
		Params struct {
			Name      string
			Arguments struct{ Request map[string]any }
		}
	}
	if json.NewDecoder(r.Body).Decode(&m) != nil {
		t.Fatal("malformed forwarded request")
	}
	return m.Params.Name, m.Params.Arguments.Request
}

func catalogResult(t *testing.T, s *proxyServer, name string, args any, kind string) map[string]any {
	t.Helper()
	id := "original-id"
	if !strings.HasPrefix(name, "local_") {
		id = "kaggle-proxy"
	} // Match the upstream fixtures on pass-through calls.
	body := strings.Replace(mcpBody(name, args), `"id":"original-id"`, `"id":"`+id+`"`, 1)
	w, env := callMCP(t, s, body)
	r := env.Result
	if env.ID != id || r == nil || len(r.Content) != 1 || r.IsError != (kind != "") || string(r.StructuredContent) != r.Content[0].Text {
		t.Fatalf("%s expected %q, got %.600s", name, kind, w.Body.String())
	}
	var v map[string]any
	if json.Unmarshal(r.StructuredContent, &v) != nil || len(r.StructuredContent) > maxCatalogBytes || strings.Contains(w.Body.String(), "private-marker") {
		t.Fatalf("invalid, unbounded or leaky reply (%d bytes)", len(r.StructuredContent))
	}
	if got, _ := v["error_kind"].(string); got != kind {
		t.Fatalf("wanted %q got %.450s", kind, r.StructuredContent)
	}
	return v
}

func TestCatalogSearchAndLegacySizeGuard(t *testing.T) {
	const token = "opaque/+/=="
	req := map[string]any{"owner": "qwen-lm", "search": "Qwen", "pageSize": float64(4), "sortBy": "DownloadCount", "pageToken": "start"}
	calls := 0
	s := proxyForTest(t, func(r *http.Request) (*http.Response, error) {
		calls++
		name, p := decodeModelRead(t, r)
		if name != "list_models" || !reflect.DeepEqual(p, req) {
			t.Errorf("bad request %s %v", name, p)
		}
		return fakeToolResponse(map[string]any{
			"total_results": "28", "next_page_token": token,
			"models": []any{map[string]any{
				"ref": "qwen-lm/qwen2.5", "title": "Qwen2.5", "description": strings.Repeat("private-marker", 40000),
				"instances": []any{map[string]any{"framework": "MODEL_FRAMEWORK_TRANSFORMERS", "usage": "private-marker"}, map[string]any{"framework": "MODEL_FRAMEWORK_GGUF"}, map[string]any{"framework": "MODEL_FRAMEWORK_GGUF"}},
			}},
		}), nil
	})
	tests := []struct {
		name  string
		args  map[string]any
		total string
	}{
		{catalogName, map[string]any{"owner": "qwen-lm", "search": "Qwen", "sort_by": "DownloadCount", "page_size": 4, "page_token": "start"}, "reported_total"},
		{"list_models", map[string]any{"request": req}, "total_results"},
	}
	for _, tc := range tests {
		got := catalogResult(t, s, tc.name, tc.args, "")
		row := got["models"].([]any)[0].(map[string]any)
		if row["ref"] != "qwen-lm/qwen2.5" || row["variations_listed"] != float64(3) || !reflect.DeepEqual(row["frameworks"], []any{"Transformers", "Gguf"}) ||
			got["next_page_token"] != token || got["has_more"] != true || got[tc.total] != "28" || got["source"] != "list_models" {
			t.Fatalf("bad projection: %v", got)
		}
		if tc.name == "list_models" && (got["fields_omitted"] != true || got["upstream_bytes"].(float64) < 490000) {
			t.Fatal("missing compaction warning")
		}
	}
	if calls != 2 {
		t.Fatalf("unexpected fetch count %d", calls)
	}
}

func TestCatalogVariationAndFilePages(t *testing.T) {
	calls := 0
	s := proxyForTest(t, func(r *http.Request) (*http.Response, error) {
		calls++
		name, p := decodeModelRead(t, r)
		if p["ownerSlug"] != "qwen-lm" || p["modelSlug"] != "qwen2.5" || p["pageToken"] != "next" || p["pageSize"] != float64(5) {
			t.Errorf("wrong request: %v", p)
		}
		if name == modelFileTool {
			if p["framework"] != "Transformers" || p["instanceSlug"] != "0.5b" || p["versionNumber"] != float64(1) {
				t.Errorf("bad pin: %v", p)
			}
			return fakeToolResponse(map[string]any{"files": []any{map[string]any{"name": "config.json", "size": 0, "url": "private-marker"}, map[string]any{"name": "weights", "size": json.Number("9007199254740993")}}}), nil
		}
		if name != "list_model_variations" {
			t.Error(name)
		}
		v := map[string]any{"owner_slug": "qwen-lm", "model_slug": "qwen2.5", "framework": "MODEL_FRAMEWORK_TRANSFORMERS", "slug": "0.5b", "version_number": 1, "status": "READY",
			"total_uncompressed_bytes": "999602900", "usage": strings.Repeat("private-marker", 850), "download_url": "private-marker", "license": map[string]any{"name": "Apache 2.0", "agreement_required": false, "url": "private-marker"}}
		return fakeToolResponse(map[string]any{"instances": []any{v}, "next_page_token": "more"}), nil
	})
	page := catalogResult(t, s, catalogName, map[string]any{"model": "qwen-lm/qwen2.5", "page_token": "next"}, "")
	row := page["variations"].([]any)[0].(map[string]any)
	if page["next_page_token"] != "more" || page["has_more"] != true || row["model_source"] != testSource || row["agreement_required"] != false || row["license_name"] != "Apache 2.0" ||
		row["access_status"] != "unchecked" || row["total_uncompressed_bytes"] != "999602900" || row["version_number"] != float64(1) {
		t.Fatal(page)
	}
	files := catalogResult(t, s, catalogName, map[string]any{"model_source": row["model_source"], "page_token": "next"}, "")
	requireExperimentGuide(t, files["experiment_guide"])
	if _, ok := page["experiment_guide"]; ok {
		t.Fatal("keep ordinary search and variation pages compact")
	}
	f := files["files"].([]any)
	if files["has_more"] != false || files["access_status"] != "files_listed" || f[0].(map[string]any)["size"] != "0" || f[1].(map[string]any)["size"] != "9007199254740993" {
		t.Fatal(files)
	}
	legacy := catalogResult(t, s, "list_model_variations", map[string]any{"request": map[string]any{"ownerSlug": "qwen-lm", "modelSlug": "qwen2.5", "pageSize": 5, "pageToken": "next"}}, "")
	original := legacy["instances"].([]any)[0].(map[string]any)
	if legacy["fields_omitted"] != true || original["slug"] != "0.5b" || original["framework"] != "MODEL_FRAMEWORK_TRANSFORMERS" || original["license"].(map[string]any)["agreement_required"] != false || original["model_source"] != testSource || calls != 3 {
		t.Fatal(legacy)
	}
}

func TestCatalogNeverAssumesConsentOrInventsPin(t *testing.T) {
	for _, tc := range []struct{ framework, status, slug, version, source string }{
		{"MODEL_FRAMEWORK_PY_TORCH", "READY", "1.1-2b", "3", "google/example/pytorch/1.1-2b/3"},
		{"MODEL_FRAMEWORK_GGUF", "READY", "v", "1", "google/example/gguf/v/1"},
		{"MODEL_FRAMEWORK_FUTURE", "READY", "v", "1", ""},
		{"MODEL_FRAMEWORK_TRANSFORMERS", "READY", "..", "1", ""},
		{"MODEL_FRAMEWORK_KERAS", "PENDING", "v", "1", ""},
		{"MODEL_FRAMEWORK_KERAS", "READY", "v", "0", ""},
		{"MODEL_FRAMEWORK_KERAS", "READY", "v", "2147483648", ""},
	} {
		ref := "google/example"
		a := catalogArgs{Model: &ref}
		row := a.variationRow(map[string]any{"owner_slug": "google", "model_slug": "example", "framework": tc.framework, "status": tc.status, "slug": tc.slug, "version_number": tc.version, "license": map[string]any{"agreement_required": true}})
		pin, _ := row["model_source"].(string)
		if row["agreement_required"] != true || row["access_status"] != "unchecked" || pin != tc.source || row["error_kind"] != nil {
			t.Fatalf("%v -> %v", tc, row)
		}
	}
}

func TestCatalogInvalidArguments(t *testing.T) {
	s := proxyForTest(t, func(*http.Request) (*http.Response, error) {
		t.Fatal("invalid request contacted upstream")
		return nil, nil
	})
	for _, args := range []map[string]any{
		{"page_size": 0}, {"page_size": 11}, {"page_size": 1.5}, {"sort_by": "bad"}, {"search": "  "}, {"search": "one\ntwo"}, {"search": strings.Repeat("語", 129)},
		{"model": ""}, {"model": "owner/../x"}, {"model": "owner/.."}, {"model": "https://www.kaggle.com/models/a/b"}, {"owner": "a/b"}, {"owner": ""},
		{"model": "a/b", "owner": "a"}, {"model": "a/b", "search": "b"}, {"model": "a/b", "sort_by": "Hotness"}, {"model": "a/b", "model_source": testSource},
		{"model_source": "a/b/other/v/0"}, {"model_source": "a/b/other/../1"}, {"model_source": "a/b/unknown/v/1"}, {"model_source": testSource, "owner": "a"},
		{"page_token": strings.Repeat("a", maxCatalogToken+1)}, {"page_token": ""}, {"page_token": nil}, {"unexpected": true}, {"Owner": "qwen-lm"}, {"request": map[string]any{}},
	} {
		got := catalogResult(t, s, catalogName, args, "invalid_arguments")
		if got["argument"] == nil || got["error"] == nil {
			t.Errorf("missing field or correction for %v", args)
		}
	}
}

func TestCatalogErrorLetsAgentCorrectOneField(t *testing.T) {
	calls := 0
	s := proxyForTest(t, func(r *http.Request) (*http.Response, error) {
		calls++
		n, p := decodeInternalCall(t, r)
		if n != "list_models" || p["sortBy"] != "DownloadCount" || p["search"] != "Qwen" {
			t.Fatalf("bad corrected request %s %v", n, p)
		}
		return fakeToolResponse(map[string]any{"models": []any{map[string]any{"ref": "qwen-lm/qwen-3-embedding"}}}), nil
	})
	for _, bad := range []any{"downloads", "downloadCount", "private-marker", 1} {
		got := catalogResult(t, s, catalogName, map[string]any{"owner": "qwen-lm", "search": "Qwen", "sort_by": bad}, "invalid_arguments")
		if got["argument"] != "sort_by" || !strings.Contains(got["error"].(string), "DownloadCount") || !reflect.DeepEqual(got["allowed_values"], []any{"Hotness", "DownloadCount", "VoteCount", "NotebookCount", "PublishTime", "CreateTime", "UpdateTime", "ViewTimeDesc"}) {
			t.Fatal(got)
		}
	}
	badType := catalogResult(t, s, catalogName, map[string]any{"page_size": 1.5}, "invalid_arguments")
	if badType["argument"] != "page_size" {
		t.Fatal(badType)
	}
	wrapped := catalogResult(t, s, catalogName, map[string]any{"request": map[string]any{"search": "private-marker"}}, "invalid_arguments")
	props := modelCatalogTool["inputSchema"].(map[string]any)["properties"].(map[string]any)
	allowed := wrapped["allowed_fields"].([]any)
	if len(props) != len(allowed) || wrapped["argument"] != "arguments" {
		t.Fatal(wrapped)
	}
	for _, v := range allowed {
		if props[v.(string)] == nil {
			t.Fatal(v)
		}
	}
	catalogResult(t, s, catalogName, map[string]any{"owner": "qwen-lm", "search": "Qwen", "sort_by": "DownloadCount"}, "")
	if calls != 1 {
		t.Fatal("invalid arguments reached upstream")
	}
}

func TestCatalogEmptyMalformedOrTooLarge(t *testing.T) {
	args := map[string]any{"owner": "a", "page_token": "cursor"}
	for _, tc := range []struct {
		obj  map[string]any
		kind string
	}{
		{map[string]any{}, ""}, {map[string]any{"total_results": 0}, ""},
		{map[string]any{"unknown": true}, "invalid_catalog_page"},
		{map[string]any{"models": "wrong"}, "invalid_catalog_page"},
		{map[string]any{"models": []any{nil}}, "invalid_catalog_page"},
		{map[string]any{"models": []any{map[string]any{"ref": "other/model"}}}, "invalid_catalog_page"},
		{map[string]any{"models": []any{}, "next_page_token": "cursor"}, "invalid_catalog_page"},
		{map[string]any{"models": []any{}, "next_page_token": 5}, "invalid_catalog_page"},
		{map[string]any{"models": []any{1, 2, 3, 4, 5, 6}}, "invalid_catalog_page"},
	} {
		s := proxyForTest(t, func(*http.Request) (*http.Response, error) { return fakeToolResponse(tc.obj), nil })
		got := catalogResult(t, s, catalogName, args, tc.kind)
		if tc.kind == "" && (got["empty_upstream"] != true || got["has_more"] != false || len(got["models"].([]any)) != 0) {
			t.Fatalf("empty response: %v", got)
		}
	}
	wrong := proxyForTest(t, func(*http.Request) (*http.Response, error) {
		return fakeToolResponse(map[string]any{"instances": []any{map[string]any{"owner_slug": "a", "model_slug": "wrong", "framework": "Keras", "slug": "v"}}}), nil
	})
	catalogResult(t, wrong, catalogName, map[string]any{"model": "a/b"}, "invalid_catalog_page")
	big := proxyForTest(t, func(*http.Request) (*http.Response, error) {
		rows := []any{}
		for i := 0; i < 10; i++ {
			rows = append(rows, map[string]any{"ref": "a/b", "title": strings.Repeat("<", 250)})
		}
		return fakeToolResponse(map[string]any{"models": rows}), nil
	})
	catalogResult(t, big, catalogName, map[string]int{"page_size": 10}, "catalog_page_too_large")
	catalogResult(t, big, "list_models", map[string]any{"request": map[string]any{}}, "model_response_too_large")
}

func TestModelReadCapAndPassthrough(t *testing.T) {
	if !matchingRPCID(json.RawMessage(`"A"`), json.RawMessage(`"\u0041"`)) || matchingRPCID(json.RawMessage(`1`), json.RawMessage(`"1"`)) {
		t.Fatal("incorrect RPC ID comparison")
	}
	mismatch := proxyForTest(t, func(*http.Request) (*http.Response, error) {
		return fakeHTTP(200, `{"id":"another-call","result":{"isError":true,"content":[{"type":"text","text":"User has not consented to terms of use."}]}}`), nil
	})
	catalogResult(t, mismatch, modelFileTool, map[string]any{}, "upstream_rpc_error")
	for _, name := range []string{"get_model", "get_model_variation", "list_model_variation_versions", modelFileTool, "download_model_variation_version"} {
		s := proxyForTest(t, func(*http.Request) (*http.Response, error) {
			return fakeToolResponse(map[string]any{"ref": "a/b", "framework": "MODEL_FRAMEWORK_GGUF", "slug": "v", "usage": strings.Repeat("private-marker", 1100)}), nil
		})
		kind := "model_response_too_large"
		if name == "get_model" || name == "get_model_variation" {
			kind = ""
		}
		catalogResult(t, s, name, map[string]any{"request": map[string]any{"ownerSlug": "a", "modelSlug": "b"}}, kind)
	}
	for _, name := range []string{"list_models", "unrelated"} {
		text := "unchanged"
		if name == "unrelated" {
			text = strings.Repeat("x", maxCatalogBytes+1)
		}
		body := `{"jsonrpc":"2.0","id":"original-id","result":{"content":[{"type":"text","text":"` + text + `"}]}}`
		s := proxyForTest(t, func(*http.Request) (*http.Response, error) { return fakeHTTP(200, body), nil })
		w, _ := callMCP(t, s, mcpBody(name, map[string]any{}))
		if w.Body.String() != body {
			t.Errorf("unexpected rewrite of %s", name)
		}
	}
}

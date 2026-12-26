package main

import (
	"encoding/json"
	"io/fs"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strconv"
	"strings"
	"testing"
)

// A tools-only host can retain a catalog from before Skills over MCP was
// installed. Check the link as a client without the new tool would read it.
func requireExperimentGuide(t *testing.T, pointer any) {
	t.Helper()
	want := map[string]any{
		"tool":           "local_experiment_guide",
		"topics":         []any{"workflow", "measurements"},
		"skill_uri":      "skill://kaggle-experiments/SKILL.md",
		"repository_url": "https://github.com/TakashiSasaki/kaggle-mcp-proxy/blob/main/skills/kaggle-experiments/SKILL.md",
	}
	if !reflect.DeepEqual(pointer, want) {
		t.Fatalf("missing or unsafe experiment guide link: %v", pointer)
	}
}

func requireGuideInReply(t *testing.T, env mcpCallEnvelope) {
	t.Helper()
	if env.Result == nil || env.Result.IsError || len(env.Result.Content) != 1 {
		t.Fatal("expected a successful reply with one text block")
	}
	for _, raw := range []json.RawMessage{env.Result.StructuredContent, json.RawMessage(env.Result.Content[0].Text)} {
		var fields map[string]any
		if err := json.Unmarshal(raw, &fields); err != nil {
			t.Fatal(err)
		}
		requireExperimentGuide(t, fields["experiment_guide"])
	}
}

func skillCall(t *testing.T, s *proxyServer, method string, params map[string]any) map[string]any {
	t.Helper()
	req, _ := json.Marshal(map[string]any{"id": json.Number("9007199254740993"), "jsonrpc": "2.0", "method": method, "params": params})
	w := httptest.NewRecorder()
	withBufferedJSON(s.handler)(w, httptest.NewRequest("POST", "/mcp", strings.NewReader(string(req))))
	var envelope map[string]any
	if w.Code != 200 || !strings.HasPrefix(w.Header().Get("Content-Type"), "application/json") ||
		decodeNumbers(w.Body.Bytes(), &envelope) != nil || envelope["id"] != json.Number("9007199254740993") {
		t.Fatalf("unexpected wire response: %s", w.Body.String())
	}
	return envelope
}

func TestSkillReadMatchesManifestAndFallback(t *testing.T) {
	s := newDefaultServer()
	s.tokenPath = filepath.Join(t.TempDir(), "absent")
	for _, modern := range []bool{false, true} {
		read := func(method string, params map[string]any) map[string]any {
			t.Helper()
			if modern {
				params["_meta"] = map[string]any{"io.modelcontextprotocol/protocolVersion": "2026-07-28"}
			}
			raw := skillCall(t, s, method, params)
			r, ok := raw["result"].(map[string]any)
			if !ok || r["resultType"] != "complete" || r["ttlMs"] != json.Number("0") || r["cacheScope"] != "public" {
				t.Fatalf("bad skill result %+v", raw)
			}
			return r
		}
		entries := read("skills/list", map[string]any{})["skills"].([]any)
		entry := read("skills/get", map[string]any{"uri": skillURI})["skill"].(map[string]any)
		if len(entries) != 1 || !reflect.DeepEqual(entry, entries[0]) || entry["uri"] != skillURI {
			t.Fatal("list/get mismatch")
		}
		front := entry["frontmatter"].(map[string]any)
		files := entry["resources"].([]any)
		var count int
		root := "skills/" + skillName
		err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
			if err != nil {
				return err
			}
			if d.IsDir() {
				return nil
			}
			count++
			uri := skillRoot + strings.TrimPrefix(path, root+"/")
			var manifest map[string]any
			for _, item := range files {
				if f := item.(map[string]any); f["uri"] == uri {
					manifest = f
				}
			}
			body, err := os.ReadFile(path)
			if err != nil {
				return err
			}
			if len(body) == 0 || len(body) > 8192 || manifest["digest"] != "sha256:"+digest(body) ||
				manifest["size"] != json.Number(strconv.Itoa(len(body))) {
				t.Fatalf("incomplete manifest for %s", path)
			}
			rows := read("resources/read", map[string]any{"uri": uri})["contents"].([]any)
			item := rows[0].(map[string]any)
			if len(rows) != 1 || item["uri"] != uri || item["text"] != string(body) || item["mimeType"] != "text/markdown" {
				t.Fatalf("resource contents changed for %s", path)
			}
			params := map[string]any{"topic": "measurements"}
			if uri == skillURI {
				params = map[string]any{}
				if len(front) != 2 || front["name"] != skillName || front["description"] == "" ||
					!strings.HasPrefix(string(body), "---\nname: "+skillName+"\ndescription: "+front["description"].(string)+"\n---\n") {
					t.Fatal("frontmatter mismatch")
				}
			}
			_, fallback := callMCP(t, s, mcpBody("local_experiment_guide", params))
			var got map[string]any
			if fallback.Result.IsError || decodeNumbers(fallback.Result.StructuredContent, &got) != nil ||
				got["text"] != string(body) || got["uri"] != uri || got["digest"] != manifest["digest"] ||
				got["size"] != manifest["size"] {
				t.Fatal("fallback must return the same reviewed bytes")
			}
			return nil
		})
		if err != nil || count != len(files) || count != 2 {
			t.Fatalf("manifest coverage %d / %d (%v)", count, len(files), err)
		}
	}
}

func TestSkillScopedURIsAndParameters(t *testing.T) {
	s := newDefaultServer()
	s.tokenPath = filepath.Join(t.TempDir(), "absent")
	for _, tc := range []struct {
		method string
		params map[string]any
	}{
		{"skills/list", map[string]any{"cursor": "bogus"}},
		{"skills/get", map[string]any{"uri": measurementsURI}},
		{"skills/get", map[string]any{"uri": "https://example.com/SKILL.md"}},
		{"skills/get", map[string]any{}},
		{"resources/read", map[string]any{"uri": skillRoot + "../token"}},
		{"resources/read", map[string]any{"uri": skillRoot + "%2e%2e/secret"}},
		{"resources/read", map[string]any{"uri": skillURI + "?x=1"}},
		{"resources/read", map[string]any{"uri": skillURI, "path": "/etc/hostname"}},
	} {
		obj := skillCall(t, s, tc.method, tc.params)
		if obj["error"].(map[string]any)["code"] != json.Number("-32602") {
			t.Fatalf("invalid resource: %+v", obj)
		}
	}
	_, bad := callMCP(t, s, mcpBody("local_experiment_guide", map[string]any{"topic": "../../../token"}))
	if !bad.Result.IsError {
		t.Fatal("accepted unrecognized topic")
	}
}

func TestSkillDiscoveryPreservesOtherResourcesAndCursors(t *testing.T) {
	s := proxyForTest(t, func(req *http.Request) (*http.Response, error) {
		var method struct{ Method string }
		if err := json.NewDecoder(req.Body).Decode(&method); err != nil {
			t.Fatal(err)
		}
		var result map[string]any
		switch method.Method {
		case "resources/list":
			result = map[string]any{"resources": []any{map[string]any{"uri": "example://native", "name": "native"}}, "nextCursor": "more", "cacheScope": "private", "ttlMs": 500, "resultType": "complete"}
		case "resources/read":
			result = map[string]any{"contents": []any{map[string]any{"uri": "example://native", "text": "keep"}}}
		case "server/discover", "initialize":
			result = map[string]any{"capabilities": map[string]any{"extensions": map[string]any{"example.net/existing": map[string]any{"keep": true}}, "resources": map[string]any{"listChanged": true}, "tools": map[string]any{}}, "instructions": "Original."}
			if method.Method == "server/discover" {
				result["supportedVersions"] = []string{"2026-07-28"}
			}
		default:
			t.Fatal("unexpected upstream call")
		}
		data, _ := json.Marshal(map[string]any{"jsonrpc": "2.0", "id": json.Number("9007199254740993"), "result": result})
		resp := fakeHTTP(200, string(data))
		resp.Header.Set("Content-Type", "application/json")
		return resp, nil
	})
	for _, method := range []string{"initialize", "server/discover"} {
		result := skillCall(t, s, method, map[string]any{})["result"].(map[string]any)
		caps := result["capabilities"].(map[string]any)
		ext := caps["extensions"].(map[string]any)
		if ext[skillsExtension] == nil || ext["example.net/existing"] == nil || caps["resources"].(map[string]any)["listChanged"] != true {
			t.Fatal("capabilities changed")
		}
		requireGuidance(t, result["instructions"].(string), skillURI, "local_experiment_guide", "Original.")
	}
	first := skillCall(t, s, "resources/list", map[string]any{})["result"].(map[string]any)
	rest := skillCall(t, s, "resources/list", map[string]any{"cursor": "more"})["result"].(map[string]any)
	if first["cacheScope"] != "private" || first["nextCursor"] != "more" || len(first["resources"].([]any)) != 3 ||
		len(rest["resources"].([]any)) != 1 {
		t.Fatal("invalid first or subsequent resource listing")
	}
	for i, file := range skillFiles() {
		entry := first["resources"].([]any)[i+1].(map[string]any)
		if entry["uri"] != file.uri || entry["name"] != file.name || entry["mimeType"] != "text/markdown" {
			t.Fatalf("bad resource entry %+v", entry)
		}
	}
	native := skillCall(t, s, "resources/read", map[string]any{"uri": "example://native"})["result"].(map[string]any)
	if native["contents"].([]any)[0].(map[string]any)["text"] != "keep" {
		t.Fatal("lost native resource")
	}
}

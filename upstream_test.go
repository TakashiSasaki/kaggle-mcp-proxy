package main

import (
	"context"
	"encoding/json"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestStatusFallbackVersionAndAmbiguity(t *testing.T) {
	s := setupFakeKaggle(t, "#!/bin/sh\necho \"$*\" >> \"$HOME/calls\"\ntest \"$3\" != 'owner/error' || exit 1\necho 'owner/n has status \"KernelWorkerStatus.QUEUED\"'\n")
	empty := `{"jsonrpc":"2.0","id":1,"result":{"content":[{"type":"text","text":"{}"}],"isError":false}}`
	for _, test := range []struct {
		request, body string
		want          bool
	}{
		{`{"userName":"owner","kernelSlug":"n","versionLabel":"v2"}`, empty, true},
		{`{"userName":"owner","kernelSlug":"n","versionLabelNullable":"v3"}`, empty, true},
		{`{"userName":"owner","kernelSlug":"n"}`, empty, true},
		{`{"userName":"owner","kernelSlug":"error"}`, empty, false},
		{`{"userName":"owner","kernelSlug":"n","versionLabel":"invalid"}`, empty, false},
		{`{"userName":"owner","kernelSlug":"n","versionLabel":"v1","versionLabelNullable":"v2"}`, empty, false},
		{`{"userName":"owner","kernelSlug":"n","hasVersionLabel":true}`, empty, false},
		{`{"userName":"owner","kernelSlug":"n","hasVersionLabel":false,"versionLabel":"v3"}`, empty, false},
		{`{"userName":"owner","kernelSlug":"n"}`, strings.Replace(empty, "false", "true", 1), false},
		{`{"userName":"owner","kernelSlug":"n"}`, strings.Replace(empty, `"{}"`, `"{\\"status\\":\\"RUNNING\\"}"`, 1), false},
		{`{"userName":"owner","kernelSlug":"n"}`, `{"jsonrpc":"2.0","id":1,"error":{"code":-32000}}`, false},
	} {
		var msg message
		msg.ID = json.RawMessage("1")
		msg.Params.Arguments = json.RawMessage(`{"request":` + test.request + "}")
		w := httptest.NewRecorder()
		got := s.emptyStatusFallback(context.Background(), w, msg, []byte(test.body), "application/json")
		if got != test.want {
			t.Errorf("unexpected fallback %s %s", test.request, test.body)
		}
		if got && (!strings.Contains(w.Body.String(), `"upstream_status":{}`) || !strings.Contains(w.Body.String(), `"status":"QUEUED"`) || !strings.Contains(w.Body.String(), `"application_verified":false`)) {
			t.Error("no provenance", w.Body.String())
		}
	}
	b, err := os.ReadFile(filepath.Join(os.Getenv("HOME"), "calls"))
	if err != nil || string(b) != "kernels status owner/n/2\nkernels status owner/n/3\nkernels status owner/n\nkernels status owner/error\n" {
		t.Fatalf("fallback called with wrong versions: %s", b)
	}
}

func TestInitializeAndSavePreserveMetadata(t *testing.T) {
	data := []byte("event: message\ndata: " + `{"jsonrpc":"2.0","id":9007199254740993,"result":{"serverInfo":{"name":"Kaggle.Web","version":"1.0"},"protocolVersion":"2025-06-18","capabilities":{"tools":{}},"instructions":"Keep upstream instructions."}}` + "\n\n")
	raw, ok := identifyProxy(data, "text/event-stream")
	if !ok {
		t.Fatal("no proxy identity")
	}
	for _, token := range []string{"9007199254740993", "kaggle-mcp-proxy", "Keep upstream instructions.", "local_batch_lookup", "2025-06-18", `"tools":{}`, `"resources":{}`, `"io.modelcontextprotocol/skills":{}`} {
		if !strings.Contains(string(raw), token) {
			t.Error("lost", token)
		}
	}
	for _, field := range []string{"invalidModelSources", "invalid_dataset_sources", "invalidKernelSources", "invalid_competition_sources"} {
		data = []byte(`{"jsonrpc":"2.0","id":9007199254740993,"result":{"structuredContent":{"version_number":4,"` + field + `":["example"]},"_meta":{"trace":"keep"},"isError":false}}`)
		out, ok := markSaveErrors(data, "application/json")
		if !ok || !strings.Contains(string(out), "9007199254740993") || !strings.Contains(string(out), `"trace":"keep"`) || !strings.Contains(string(out), `"version_number":4`) || !strings.Contains(string(out), `"isError":true`) {
			t.Error("lost save details", string(out))
		}
	}
}

func TestDiscoverAndLocalWireResults(t *testing.T) {
	raw, ok := identifyProxy([]byte(`{"jsonrpc":"2.0","id":9,"result":{"supportedVersions":["2026-07-28"],"capabilities":{"tools":{}},"_meta":{"keep":true,"io.modelcontextprotocol/serverInfo":{"name":"Kaggle.Web","version":"1.0"}},"resultType":"complete","cacheScope":"private","ttlMs":0}}`), "application/json")
	if !ok || !strings.Contains(string(raw), `"keep":true`) || !strings.Contains(string(raw), "local_batch_lookup") || strings.Contains(string(raw), `"serverInfo":`) || !strings.Contains(string(raw), `"ttlMs":0`) {
		t.Fatalf("bad modern discovery %s", raw)
	}
	results := []string{string(raw)}
	for _, fail := range []bool{false, true} {
		w := httptest.NewRecorder()
		replyJSON(w, json.RawMessage("1"), map[string]any{"test": true}, fail)
		results = append(results, w.Body.String())
	}
	for _, body := range results {
		for _, field := range []string{`"resultType":"complete"`, `"io.modelcontextprotocol/serverInfo":`, `"name":"kaggle-mcp-proxy"`} {
			if !strings.Contains(body, field) {
				t.Errorf("missing %s in %s", field, body)
			}
		}
	}
}

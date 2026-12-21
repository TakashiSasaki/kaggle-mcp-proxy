package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

type mockTransport func(*http.Request) (*http.Response, error)

func (f mockTransport) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func fakeHTTP(code int, body string) *http.Response {
	return &http.Response{StatusCode: code, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(body)), ContentLength: int64(len(body))}
}

func fakeToolResponse(obj any) *http.Response {
	data, _ := json.Marshal(obj)
	tool, _ := json.Marshal(map[string]any{"jsonrpc": "2.0", "id": "kaggle-proxy", "result": map[string]any{
		"isError": false, "content": []any{map[string]any{"type": "text", "text": string(data)}},
	}})
	reply := fakeHTTP(http.StatusOK, "event: message\ndata: "+string(tool)+"\n\n")
	reply.Header.Set("Content-Type", "text/event-stream")
	return reply
}

func mcpBody(name string, args any) string {
	b, _ := json.Marshal(map[string]any{"jsonrpc": "2.0", "method": "tools/call", "id": "original-id", "params": map[string]any{"name": name, "arguments": args}})
	return string(b)
}

func proxyForTest(t *testing.T, rt mockTransport) *proxyServer {
	t.Helper()
	s := newDefaultServer()
	s.statePath = filepath.Join(t.TempDir(), "private", "sessions.json")
	s.tokenPath = filepath.Join(t.TempDir(), "access_token")
	if err := os.WriteFile(s.tokenPath, []byte("test-kaggle-token"), 0600); err != nil {
		t.Fatal(err)
	}
	s.httpClient.Transport = rt
	return s
}

func decodeInternalCall(t *testing.T, r *http.Request) (string, map[string]any) {
	t.Helper()
	var v struct {
		Params struct {
			Name      string
			Arguments struct{ Request map[string]any }
		}
	}
	if err := json.NewDecoder(r.Body).Decode(&v); err != nil {
		t.Error(err)
	}
	if r.Header.Get("Authorization") != "Bearer test-kaggle-token" || r.Header.Get("Mcp-Name") != v.Params.Name || r.Header.Get("Mcp-Method") != "tools/call" || r.Method != "POST" || r.URL.String() != defaultUpstreamURL {
		t.Errorf("incorrect request for %s", v.Params.Name)
	}
	return v.Params.Name, v.Params.Arguments.Request
}

func TestReadExactReport(t *testing.T) {
	const link = "https://www.kaggleusercontent.com/private-path/signed-secret?auth=secret"
	const report = "{\"run_id\":\"run_1\",\"note\":\"日本語😀\",\"value\":9007199254740993,\"success\":false}\n"
	calls := 0
	s := proxyForTest(t, func(r *http.Request) (*http.Response, error) {
		calls++
		if r.Method == http.MethodPost {
			name, p := decodeInternalCall(t, r)
			if name != "download_notebook_output" || p["versionNumber"] != float64(3) || p["ownerSlug"] != "owner" || p["kernelSlug"] != "test" || p["filePath"] != "reports/result.json" {
				t.Errorf("wrong upstream request %s %#v", name, p)
			}
			return fakeToolResponse(map[string]string{"url": link}), nil
		}
		if r.URL.String() != link || r.Header.Get("Authorization") != "" || r.Header.Get("Cookie") != "" || r.Method != "GET" {
			t.Error("unsafe download request")
		}
		return fakeHTTP(200, report), nil
	})
	w, env := callMCP(t, s, mcpBody("local_kernel_result", map[string]any{"kernel": "owner/test/3", "file_name": "reports/result.json", "expected_run_id": "run_1", "expected_sha256": strings.ToUpper(digest([]byte(report)))}))
	if calls != 2 || env.ID != "original-id" || env.Result == nil || env.Result.IsError || strings.Contains(w.Body.String(), "secret") || strings.Contains(w.Body.String(), "test-kaggle-token") {
		t.Fatalf("bad retrieval %s", w.Body.String())
	}
	for _, raw := range []string{string(env.Result.StructuredContent), env.Result.Content[0].Text} {
		for _, want := range []string{"日本語😀", "9007199254740993", `"success":false`, `"application_verified":false`, `"run_id_checked":true`, `"sha256_checked":true`, fmt.Sprintf(`"bytes":%d`, len(report)), digest([]byte(report))} {
			if !strings.Contains(raw, want) {
				t.Errorf("missing %s in %s", want, raw)
			}
		}
	}
}

func TestReportValidationNoFetch(t *testing.T) {
	s := proxyForTest(t, func(*http.Request) (*http.Response, error) {
		t.Error("unexpected network request")
		return nil, errors.New("network")
	})
	for _, args := range []string{
		`{"kernel":"a/b"}`, `{"kernel":"a/b/0"}`, `{"kernel":"a/b/2147483648"}`,
		`{"kernel":"a/b/1","file_name":"../result.json"}`, `{"kernel":"a/b/1","file_name":"/abs.json"}`,
		`{"kernel":"a/b/1","url":"https://example.org"}`, `{"kernel":"a/b/1","file_name":"sub/../../name.json"}`,
		`{"kernel":"a/b/1","expected_run_id":""}`, `{"kernel":"a/b/1","expected_sha256":"wrong"}`,
		`{"kernel":"a/b/1","expected_run_id":null}`, `{"kernel":"a/b/1","expected_run_id":"real","expected_run_id":"fake"}`,
	} {
		_, env := callMCP(t, s, mcpBody("local_kernel_result", json.RawMessage(args)))
		if env.Result == nil || !env.Result.IsError || !strings.Contains(env.Result.Content[0].Text, "invalid_argument") {
			t.Errorf("accepted %s", args)
		}
	}
}

func TestReportDownloadFailures(t *testing.T) {
	const good = "https://www.kaggleusercontent.com/path-secret"
	for _, test := range []struct {
		kind, link string
		code       int
		body       string
		size       int64
		check      map[string]any
	}{
		{"invalid_download_link", "https://www.kaggleusercontent.com.invalid/path-secret", 0, "", 0, nil},
		{"invalid_download_link", "https://evil@www.kaggleusercontent.com/path-secret", 0, "", 0, nil},
		{"invalid_download_link", "http://www.kaggleusercontent.com/path-secret", 0, "", 0, nil},
		{"invalid_download_link", "https://127.0.0.1:8791/path-secret", 0, "", 0, nil},
		{"download_failed", good, 0, "", 0, nil},
		{"download_http_302", good, 302, "", 0, nil},
		{"download_http_404", good, 404, "secret HTML", -1, nil},
		{"download_http_206", good, 206, "{}", 2, nil},
		{"result_too_large", good, 200, strings.Repeat("x", maxResultBytes+1), -1, nil},
		{"result_too_large", good, 200, "", maxResultBytes + 1, nil},
		{"download_incomplete", good, 200, "{}", 20, nil},
		{"invalid_report", good, 200, "{\"a\":\"\xff\"}", -1, nil},
		{"invalid_report", good, 200, `{"run_id":"a","run_id":"b"}`, -1, nil},
		{"invalid_report", good, 200, `{"x":[{"ok":true,"ok":false}]}`, -1, nil},
		{"invalid_report", good, 200, `{"x":` + strings.Repeat("[", 65) + strings.Repeat("]", 65) + "}", -1, nil},
		{"invalid_report", good, 200, "null", -1, nil},
		{"invalid_report", good, 200, "{}{}", -1, nil},
		{"run_id_mismatch", good, 200, `{"run_id":"wrong","hidden":"secret"}`, -1, map[string]any{"expected_run_id": "correct"}},
		{"sha256_mismatch", good, 200, "{}", -1, map[string]any{"expected_sha256": strings.Repeat("9", 64)}},
	} {
		t.Run(test.kind, func(t *testing.T) {
			gets := 0
			s := proxyForTest(t, func(r *http.Request) (*http.Response, error) {
				if r.Method == "POST" {
					return fakeToolResponse(map[string]string{"url": test.link}), nil
				}
				gets++
				if r.URL.String() != good || r.Header.Get("Authorization") != "" {
					t.Error("unapproved download")
				}
				if test.code == 0 {
					return nil, errors.New("private path-secret")
				}
				resp := fakeHTTP(test.code, test.body)
				if test.code == 302 {
					resp.Header.Set("Location", "https://example.com/path-secret")
				}
				resp.ContentLength = test.size
				return resp, nil
			})
			args := map[string]any{"kernel": "a/b/1"}
			for k, v := range test.check {
				args[k] = v
			}
			w, env := callMCP(t, s, mcpBody("local_kernel_result", args))
			if gets > 1 || env.Result == nil || !env.Result.IsError || !strings.Contains(env.Result.Content[0].Text, test.kind) || strings.Contains(w.Body.String(), "secret") || strings.Contains(w.Body.String(), "kaggleusercontent") {
				t.Errorf("bad failure response: %s", w.Body.String())
			}
		})
	}
}

package main

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
)

func TestSessionRecoveryAfterRestart(t *testing.T) {
	dir := t.TempDir()
	token := filepath.Join(dir, "token")
	if err := os.WriteFile(token, []byte("bearer-secret"), 0600); err != nil {
		t.Fatal(err)
	}
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/op" {
			fmt.Fprint(w, `{"done":true,"response":{"jupyterUrl":"https://notebook/","tokenizedJupyterUrl":"https://notebook/?token=secret-jupyter"}}`)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, "event: message\ndata: {\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{\"content\":[{\"type\":\"text\",\"text\":\"{\\\"name\\\":\\\"operations/create-kernel-session/123\\\",\\\"metadata\\\":{\\\"kernelSessionId\\\":123}}\"}]}}\n\n")
	}))
	defer upstream.Close()
	s := newDefaultServer()
	s.statePath = filepath.Join(dir, "state", "sessions.json")
	s.tokenPath = token
	s.upstreamURL = upstream.URL
	s.operationURL = upstream.URL + "/op"
	req := httptest.NewRequest("POST", "/mcp", strings.NewReader(`{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"create_notebook_session","arguments":{"request":{"slug":"owner/notebook"}}}}`))
	w := httptest.NewRecorder()
	s.handler(w, req)
	if w.Code != 200 {
		t.Fatalf("create: %d %s", w.Code, w.Body.String())
	}
	raw, err := os.ReadFile(s.statePath)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(raw), "secret") {
		t.Fatal("secret leaked to state")
	}
	var l sessionLedger
	if err = json.Unmarshal(raw, &l); err != nil || len(l.Sessions) != 1 || l.Sessions[0].SessionID != "123" || l.Sessions[0].State != "submitted" {
		t.Fatalf("bad ledger %s %v", raw, err)
	}
	info, err := os.Stat(s.statePath)
	if err != nil || info.Mode().Perm() != 0600 {
		t.Fatalf("state permissions %v %v", info, err)
	}
	s2 := newDefaultServer()
	s2.statePath = s.statePath
	s2.tokenPath = token
	s2.operationURL = upstream.URL + "/op"
	_, listed := callMCP(t, s2, `{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"local_sessions_list","arguments":{}}}`)
	if listed.Result == nil || !strings.Contains(listed.Result.Content[0].Text, l.Sessions[0].ID) {
		t.Fatal("restart lost record")
	}
	recoverReq := fmt.Sprintf(`{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"local_session_recover","arguments":{"record_id":%q}}}`, l.Sessions[0].ID)
	w2, _ := callMCP(t, s2, recoverReq)
	if strings.Contains(w2.Body.String(), "secret-jupyter") || !strings.Contains(w2.Body.String(), `\"done\":true`) {
		t.Fatalf("unsafe or invalid recovery: %s", w2.Body.String())
	}
	recoverReq = fmt.Sprintf(`{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"local_session_recover","arguments":{"record_id":%q,"include_connection":true}}}`, l.Sessions[0].ID)
	w3, _ := callMCP(t, s2, recoverReq)
	if !strings.Contains(w3.Body.String(), "secret-jupyter") {
		t.Fatal("requested connection was not returned")
	}
}
func TestCreateUnknownOutcomeIsNotRetried(t *testing.T) {
	dir := t.TempDir()
	token := filepath.Join(dir, "token")
	os.WriteFile(token, []byte("token"), 0600)
	calls := 0
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { calls++; w.WriteHeader(503) }))
	defer up.Close()
	s := newDefaultServer()
	s.statePath = filepath.Join(dir, "state")
	s.tokenPath = token
	s.upstreamURL = up.URL
	req := httptest.NewRequest("POST", "/mcp", strings.NewReader(`{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"create_notebook_session","arguments":{"request":{"slug":"a/b"}}}}`))
	w := httptest.NewRecorder()
	s.handler(w, req)
	raw, _ := os.ReadFile(s.statePath)
	var l sessionLedger
	json.Unmarshal(raw, &l)
	if calls != 1 || len(l.Sessions) != 1 || l.Sessions[0].State != "outcome_unknown" {
		t.Fatalf("calls=%d state=%s", calls, raw)
	}
}
func TestModelRejectionPreservesDetails(t *testing.T) {
	for _, data := range []string{`{"jsonrpc":"2.0","id":4,"result":{"content":[{"type":"text","text":"{\"versionNumber\":3,\"invalidModelSources\":[\"a/b\"]}"}],"isError":false}}`, "data: {\"jsonrpc\":\"2.0\",\"id\":4,\"result\":{\"structuredContent\":{\"invalid_model_sources\":[\"x/y\"]},\"content\":[]}}\n\n"} {
		ct := "application/json"
		if strings.HasPrefix(data, "data:") {
			ct = "text/event-stream"
		}
		result, ok := markRejectedModels([]byte(data), ct)
		if !ok || !strings.Contains(string(result), `"isError":true`) || !strings.Contains(string(result), "may have been saved") {
			t.Fatalf("not detected %s", result)
		}
	}
	if _, ok := markRejectedModels([]byte(`{"jsonrpc":"2.0","result":{"content":[{"text":"{\"invalidModelSources\":[]}"}]}}`), "application/json"); ok {
		t.Fatal("empty rejections flagged")
	}
}
func TestConcurrentSessionRecords(t *testing.T) {
	s := newDefaultServer()
	s.statePath = filepath.Join(t.TempDir(), "sessions.json")
	var wg sync.WaitGroup
	for i := 0; i < 20; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			m := message{}
			m.Params.Arguments = json.RawMessage(`{"request":{"slug":"a/b"}}`)
			if _, err := s.beginSession(m); err != nil {
				t.Error(err)
			}
		}()
	}
	wg.Wait()
	raw, err := os.ReadFile(s.statePath)
	if err != nil {
		t.Fatal(err)
	}
	var l sessionLedger
	if json.Unmarshal(raw, &l) != nil || len(l.Sessions) != 20 {
		t.Fatalf("lost records %d", len(l.Sessions))
	}
}

func TestRegisterSessionIdempotentAndValidated(t *testing.T) {
	s := newDefaultServer()
	s.statePath = filepath.Join(t.TempDir(), "sessions.json")
	body := `{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"local_session_register","arguments":{"session_id":"123","operation":"operations/create-kernel-session/123","notebook":"owner/note"}}}`
	_, a := callMCP(t, s, body)
	_, b := callMCP(t, s, body)
	if a.Result == nil || a.Result.IsError || b.Result == nil || b.Result.IsError {
		t.Fatal("valid registration failed")
	}
	raw, _ := os.ReadFile(s.statePath)
	var l sessionLedger
	if json.Unmarshal(raw, &l) != nil || len(l.Sessions) != 1 || l.Sessions[0].State != "imported_unverified" {
		t.Fatalf("registration not idempotent: %s", raw)
	}
	_, bad := callMCP(t, s, `{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"local_session_register","arguments":{"session_id":"123","operation":"operations/create-kernel-session/124"}}}`)
	if bad.Result == nil || !bad.Result.IsError {
		t.Fatal("mismatched ID accepted")
	}
}
func TestMalformedLedgerFailsClosed(t *testing.T) {
	dir := t.TempDir()
	s := newDefaultServer()
	s.statePath = filepath.Join(dir, "ledger.json")
	os.WriteFile(s.statePath, []byte("corrupt"), 0600)
	m := message{}
	m.Params.Arguments = json.RawMessage(`{"request":{"slug":"a/b"}}`)
	if _, err := s.beginSession(m); err == nil {
		t.Fatal("corrupt ledger overwritten")
	}
	raw, _ := os.ReadFile(s.statePath)
	if string(raw) != "corrupt" {
		t.Fatal("ledger modified")
	}
}

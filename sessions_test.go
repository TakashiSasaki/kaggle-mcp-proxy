package main

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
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
	requireGuideInReply(t, listed)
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
		result, ok := markSaveErrors([]byte(data), ct)
		if !ok || !strings.Contains(string(result), `"isError":true`) || !strings.Contains(string(result), "may have been saved") {
			t.Fatalf("not detected %s", result)
		}
	}
	if _, ok := markSaveErrors([]byte(`{"jsonrpc":"2.0","result":{"content":[{"text":"{\"invalidModelSources\":[]}"}]}}`), "application/json"); ok {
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

func TestInteractiveNextReadAndCancellation(t *testing.T) {
	const id = "0123456789abcdef0123456789abcdef"
	observed := time.Date(2026, 12, 26, 4, 41, 14, 700000000, time.UTC)
	record := sessionRecord{
		ID: id, State: "submitted", UpdatedAt: "2026-12-26T04:39:14.527871Z",
		SessionID: "123", Operation: "operations/create-kernel-session/123",
	}
	obj := map[string]any{"response": map[string]any{"jupyterUrl": "secret"}}
	pending := sessionObservation(record, obj, true, observed)
	next, _ := json.Marshal(pending["next_read"])
	if string(next) != `{"arguments":{"record_id":"`+id+`"},"tool":"local_session_recover"}` ||
		pending["connection"] != nil || pending["seconds_since_acknowledgement"] != int64(120) || pending["done"] != false {
		t.Fatal(pending)
	}
	requireGuidance(t, pending["next"].(string), "time_used", "duplicate")
	record.State = "imported_unverified"
	if sessionObservation(record, obj, false, observed)["seconds_since_acknowledgement"] != nil {
		t.Fatal("import timestamps cannot measure startup")
	}
	record.State = "cancellation_requested"
	for _, done := range []bool{false, true} {
		obj["done"] = done
		got := sessionObservation(record, obj, false, observed)
		if got["next_read"] != nil || got["seconds_since_acknowledgement"] != nil || got["local_state"] != record.State || got["connection"] != nil {
			t.Fatal(got)
		}
		requireGuidance(t, got["next"].(string), "already requested", "get_accelerator_quota")
	}
}

func TestInteractiveErrorsAndMissingConnections(t *testing.T) {
	now := time.Now().UTC()
	rec := sessionRecord{State: "submitted", UpdatedAt: now.Add(time.Minute).Format(time.RFC3339Nano)}
	got := sessionObservation(rec, map[string]any{"done": true}, true, now)
	if got["connection"] != nil || got["seconds_since_acknowledgement"] != nil || got["next_read"] != nil {
		t.Fatal(got)
	}
	requireGuidance(t, got["next"].(string), "without connection")
	for _, err := range []any{"secret text", map[string]any{"message": "secret URL", "code": float64(8)}, map[string]any{"code": "secret"}} {
		obj := map[string]any{"done": true, "error": err, "response": map[string]any{"jupyterUrl": "secret url"}}
		got := sessionObservation(rec, obj, true, now)
		raw, _ := json.Marshal(got)
		if got["operation_error"] == nil || got["connection"] != nil || got["next_read"] != nil || strings.Contains(string(raw), "secret") {
			t.Fatal(got)
		}
		if e, ok := err.(map[string]any); ok && e["code"] == float64(8) && !strings.Contains(string(raw), `"code":8`) {
			t.Fatal("lost numeric error code")
		}
	}
}

func TestSessionDispatchSurvivesDisconnect(t *testing.T) {
	var cancel context.CancelFunc
	calls := 0
	s := proxyForTest(t, func(r *http.Request) (*http.Response, error) {
		calls++
		cancel() // The remote server accepted the request just before the client left.
		if r.Context().Err() != nil {
			return nil, r.Context().Err()
		}
		if _, ok := r.Context().Deadline(); !ok {
			t.Errorf("unbounded dispatch")
		}
		switch r.Header.Get("Mcp-Name") {
		case "create_notebook_session":
			return fakeToolResponse(map[string]any{"name": "operations/create-kernel-session/123", "metadata": map[string]any{"kernelSessionId": 123}}), nil
		case "cancel_notebook_session":
			return fakeToolResponse(map[string]any{}), nil
		default:
			t.Fatalf("unexpected operation")
			return nil, nil
		}
	})
	for i, step := range []struct {
		name    string
		request map[string]any
		want    string
	}{
		{"create_notebook_session", map[string]any{"slug": "owner/slug"}, "submitted"},
		{"cancel_notebook_session", map[string]any{"kernelSessionId": 123}, "cancellation_requested"},
	} {
		dispatch := func(disconnected bool) {
			var ctx context.Context
			ctx, cancel = context.WithCancel(context.Background())
			defer cancel()
			if disconnected {
				cancel()
			}
			body := mcpBody(step.name, map[string]any{"request": step.request})
			req := httptest.NewRequest("POST", "/mcp", strings.NewReader(body)).WithContext(ctx)
			s.handler(httptest.NewRecorder(), req)
		}
		dispatch(true)
		if calls != i {
			t.Fatal("sent a request from an already disconnected client")
		}
		dispatch(false)
		if calls != i+1 {
			t.Fatal("missing or duplicate request")
		}
		if err := s.readLedger(func(l *sessionLedger) error {
			if len(l.Sessions) != 1 || l.Sessions[0].State != step.want || l.Sessions[0].SessionID != "123" {
				t.Fatalf("lost receipt: %+v", l.Sessions)
			}
			return nil
		}); err != nil {
			t.Fatal(err)
		}
	}
}

func TestSessionRecoveryRejectsMismatchedOperation(t *testing.T) {
	for _, raw := range []string{`null`, `{"name":"operations/create-kernel-session/124","done":true,"response":{"secret":"unsafe"}}`, `{"done":"true","response":{"secret":"unsafe"}}`} {
		s := proxyForTest(t, func(r *http.Request) (*http.Response, error) { return fakeHTTP(200, raw), nil })
		rec := sessionRecord{ID: strings.Repeat("a", 32), Operation: "operations/create-kernel-session/123", SessionID: "123", State: "submitted"}
		if err := s.updateLedger(func(l *sessionLedger) error { l.Sessions = []sessionRecord{rec}; return nil }); err != nil {
			t.Fatal(err)
		}
		w, env := callMCP(t, s, mcpBody("local_session_recover", map[string]any{"record_id": rec.ID, "include_connection": true}))
		if env.Result == nil || !env.Result.IsError || strings.Contains(w.Body.String(), "unsafe") {
			t.Fatalf("invalid response passed: %s", w.Body.String())
		}
	}
}

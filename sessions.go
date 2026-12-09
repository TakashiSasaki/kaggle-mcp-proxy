package main

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"syscall"
	"time"
)

var operationName = regexp.MustCompile(`^operations/create-kernel-session/[0-9]+$`)
var sessionNumber = regexp.MustCompile(`^[0-9]+$`)
var sessionLedgerMu sync.Mutex

type sessionRecord struct {
	ID        string `json:"record_id"`
	Notebook  string `json:"notebook,omitempty"`
	SessionID string `json:"session_id,omitempty"`
	Operation string `json:"operation,omitempty"`
	State     string `json:"state"`
	CreatedAt string `json:"created_at"`
	UpdatedAt string `json:"updated_at"`
}
type sessionLedger struct {
	Version  int             `json:"version"`
	Sessions []sessionRecord `json:"sessions"`
}

func (s *proxyServer) ledgerPath() string {
	if s.statePath != "" {
		return s.statePath
	}
	base := os.Getenv("XDG_STATE_HOME")
	if base == "" {
		base = filepath.Join(os.Getenv("HOME"), ".local", "state")
	}
	return filepath.Join(base, "kaggle-mcp-proxy", "sessions.json")
}

// updateLedger uses a stable lock file, atomic replacement and fsync. It stores
// only identifiers and timestamps, never bearer tokens or Jupyter URLs.
func (s *proxyServer) updateLedger(fn func(*sessionLedger) error) error {
	return s.accessLedger(true, fn)
}

func (s *proxyServer) readLedger(fn func(*sessionLedger) error) error {
	return s.accessLedger(false, fn)
}

func (s *proxyServer) accessLedger(write bool, fn func(*sessionLedger) error) error {
	sessionLedgerMu.Lock()
	defer sessionLedgerMu.Unlock()
	path := s.ledgerPath()
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0700); err != nil {
		return err
	}
	f, err := os.OpenFile(path+".lock", os.O_CREATE|os.O_RDWR, 0600)
	if err != nil {
		return err
	}
	defer f.Close()
	if err = syscall.Flock(int(f.Fd()), syscall.LOCK_EX); err != nil {
		return err
	}
	defer syscall.Flock(int(f.Fd()), syscall.LOCK_UN)
	ledger := sessionLedger{Version: 1, Sessions: []sessionRecord{}}
	raw, err := os.ReadFile(path)
	if err == nil {
		if err = json.Unmarshal(raw, &ledger); err != nil {
			return fmt.Errorf("invalid session ledger: %w", err)
		}
		if ledger.Version != 1 {
			return errors.New("unsupported session ledger version")
		}
	} else if !os.IsNotExist(err) {
		return err
	}
	if err = fn(&ledger); err != nil {
		return err
	}
	if !write {
		return nil
	}
	raw, err = json.MarshalIndent(ledger, "", "  ")
	if err != nil {
		return err
	}
	tmp, err := os.CreateTemp(dir, ".sessions-*")
	if err != nil {
		return err
	}
	name := tmp.Name()
	defer os.Remove(name)
	if err = tmp.Chmod(0600); err == nil {
		_, err = tmp.Write(append(raw, '\n'))
	}
	if err == nil {
		err = tmp.Sync()
	}
	closeErr := tmp.Close()
	if err != nil {
		return err
	}
	if closeErr != nil {
		return closeErr
	}
	if err = os.Rename(name, path); err != nil {
		return err
	}
	d, err := os.Open(dir)
	if err != nil {
		return err
	}
	defer d.Close()
	return d.Sync()
}
func randomRecordID() (string, error) {
	var b [16]byte
	if _, err := rand.Read(b[:]); err != nil {
		return "", err
	}
	return hex.EncodeToString(b[:]), nil
}
func nowUTC() string { return time.Now().UTC().Format(time.RFC3339Nano) }
func (s *proxyServer) beginSession(m message) (string, error) {
	var a struct {
		Request struct {
			Slug string `json:"slug"`
		} `json:"request"`
	}
	if err := json.Unmarshal(m.Params.Arguments, &a); err != nil {
		return "", err
	}
	if a.Request.Slug != "" && !kernelRef.MatchString(a.Request.Slug) {
		return "", errors.New("invalid notebook reference")
	}
	id, err := randomRecordID()
	if err != nil {
		return "", err
	}
	n := nowUTC()
	err = s.updateLedger(func(l *sessionLedger) error {
		l.Sessions = append(l.Sessions, sessionRecord{ID: id, Notebook: a.Request.Slug, State: "outcome_unknown", CreatedAt: n, UpdatedAt: n})
		return nil
	})
	return id, err
}
func contentObject(data []byte, ct string) map[string]any {
	raw, ok := extractJSONRPCPayload(ct, data)
	if !ok {
		return nil
	}
	var envelope struct {
		Result struct {
			Content []struct {
				Text string `json:"text"`
			} `json:"content"`
			Structured map[string]any `json:"structuredContent"`
			IsError    bool           `json:"isError"`
		} `json:"result"`
	}
	if json.Unmarshal(raw, &envelope) != nil || envelope.Result.IsError {
		return nil
	}
	if envelope.Result.Structured != nil {
		return envelope.Result.Structured
	}
	for _, c := range envelope.Result.Content {
		var v map[string]any
		if json.Unmarshal([]byte(c.Text), &v) == nil {
			return v
		}
	}
	return nil
}
func stringID(v any) string {
	switch x := v.(type) {
	case string:
		return x
	case float64:
		if x > 0 && x == float64(int64(x)) {
			return fmt.Sprintf("%.0f", x)
		}
	}
	return ""
}
func (s *proxyServer) finishSession(recordID string, data []byte, ct string) error {
	obj := contentObject(data, ct)
	if obj == nil {
		return nil
	}
	op, _ := obj["name"].(string)
	meta, _ := obj["metadata"].(map[string]any)
	id := stringID(meta["kernelSessionId"])
	if id == "" {
		id = stringID(meta["kernel_session_id"])
	}
	if !operationName.MatchString(op) || !sessionNumber.MatchString(id) || !strings.HasSuffix(op, "/"+id) {
		return nil
	}
	return s.updateLedger(func(l *sessionLedger) error {
		for i := range l.Sessions {
			if l.Sessions[i].ID == recordID {
				l.Sessions[i].SessionID = id
				l.Sessions[i].Operation = op
				l.Sessions[i].State = "submitted"
				l.Sessions[i].UpdatedAt = nowUTC()
				return nil
			}
		}
		return errors.New("session record missing")
	})
}
func (s *proxyServer) listSessions(w http.ResponseWriter, m message) {
	var a struct{}
	if err := json.Unmarshal(m.Params.Arguments, &a); err != nil {
		replyJSON(w, m.ID, map[string]any{"error": "invalid arguments"}, true)
		return
	}
	var result []sessionRecord
	err := s.readLedger(func(l *sessionLedger) error { result = append([]sessionRecord{}, l.Sessions...); return nil })
	if err != nil {
		replyJSON(w, m.ID, map[string]any{"error": "session ledger unavailable", "uncertainty": "No session status was checked."}, true)
		return
	}
	replyJSON(w, m.ID, map[string]any{"sessions": result, "note": "Persisted local observations only; query Kaggle to determine current state. outcome_unknown must not be blindly retried."}, false)
}
func (s *proxyServer) recoverSession(w http.ResponseWriter, m message) {
	var a struct {
		RecordID          string `json:"record_id"`
		IncludeConnection bool   `json:"include_connection"`
	}
	dec := json.NewDecoder(bytes.NewReader(m.Params.Arguments))
	dec.DisallowUnknownFields()
	if dec.Decode(&a) != nil || len(a.RecordID) != 32 {
		replyJSON(w, m.ID, map[string]any{"error": "invalid record_id"}, true)
		return
	}
	var rec sessionRecord
	err := s.readLedger(func(l *sessionLedger) error {
		for _, x := range l.Sessions {
			if x.ID == a.RecordID {
				rec = x
				return nil
			}
		}
		return errors.New("not found")
	})
	if err != nil || !operationName.MatchString(rec.Operation) {
		replyJSON(w, m.ID, map[string]any{"error": "operation not available", "uncertainty": "The remote outcome may be unknown; do not resubmit blindly."}, true)
		return
	}
	token, err := os.ReadFile(s.resolveTokenPath())
	if err != nil || strings.TrimSpace(string(token)) == "" {
		replyJSON(w, m.ID, map[string]any{"error": "Kaggle token unavailable"}, true)
		return
	}
	b, _ := json.Marshal(map[string]string{"name": rec.Operation})
	req, err := http.NewRequestWithContext(context.Background(), http.MethodPost, s.operationURL, bytes.NewReader(b))
	if err != nil {
		replyJSON(w, m.ID, map[string]any{"error": "cannot create request"}, true)
		return
	}
	req.Header.Set("Authorization", "Bearer "+strings.TrimSpace(string(token)))
	req.Header.Set("Content-Type", "application/json")
	resp, err := s.httpClient.Do(req)
	if err != nil {
		replyJSON(w, m.ID, map[string]any{"error": "operation lookup failed", "uncertainty": "Remote session state remains unknown."}, true)
		return
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil || resp.StatusCode != 200 || len(raw) >= 1<<20 {
		replyJSON(w, m.ID, map[string]any{"error": "operation lookup failed", "uncertainty": "Remote session state remains unknown."}, true)
		return
	}
	var obj map[string]any
	if json.Unmarshal(raw, &obj) != nil {
		replyJSON(w, m.ID, map[string]any{"error": "invalid operation response"}, true)
		return
	}
	done, _ := obj["done"].(bool)
	result := map[string]any{"record_id": rec.ID, "session_id": rec.SessionID, "operation": rec.Operation, "done": done}
	if obj["error"] != nil {
		result["operation_error"] = obj["error"]
	}
	if done && a.IncludeConnection && obj["response"] != nil {
		result["connection"] = obj["response"]
	}
	replyJSON(w, m.ID, result, false)
}

// markRejectedModels preserves the original content and reports an MCP error
// only when Kaggle explicitly returns nonempty invalid model sources. A saved
// version may already exist, so never suggest retrying the mutation blindly.
func markRejectedModels(data []byte, ct string) ([]byte, bool) {
	raw, ok := extractJSONRPCPayload(ct, data)
	if !ok {
		return nil, false
	}
	var obj map[string]any
	if json.Unmarshal(raw, &obj) != nil {
		return nil, false
	}
	result, ok := obj["result"].(map[string]any)
	if !ok {
		return nil, false
	}
	candidates := []map[string]any{}
	if structured, ok := result["structuredContent"].(map[string]any); ok {
		candidates = append(candidates, structured)
	}
	if content, ok := result["content"].([]any); ok {
		for _, v := range content {
			if c, ok := v.(map[string]any); ok {
				if text, ok := c["text"].(string); ok {
					var parsed map[string]any
					if json.Unmarshal([]byte(text), &parsed) == nil {
						candidates = append(candidates, parsed)
					}
				}
			}
		}
	}
	var rejected []any
	for _, v := range candidates {
		for _, key := range []string{"invalidModelSources", "invalid_model_sources"} {
			if items, ok := v[key].([]any); ok && len(items) > 0 {
				rejected = items
				break
			}
		}
	}
	if len(rejected) == 0 {
		return nil, false
	}
	content, _ := result["content"].([]any)
	warning, _ := json.Marshal(map[string]any{"error": "Kaggle rejected model input sources", "invalid_model_sources": rejected, "uncertainty": "A notebook version may have been saved or started. Inspect its state and inputs before retrying."})
	content = append(content, map[string]any{"type": "text", "text": string(warning)})
	result["content"] = content
	result["isError"] = true
	encoded, err := json.Marshal(obj)
	if err != nil {
		return nil, false
	}
	return encoded, true
}

func (s *proxyServer) registerSession(w http.ResponseWriter, m message) {
	var a struct {
		SessionID string `json:"session_id"`
		Operation string `json:"operation"`
		Notebook  string `json:"notebook"`
	}
	d := json.NewDecoder(bytes.NewReader(m.Params.Arguments))
	d.DisallowUnknownFields()
	if d.Decode(&a) != nil || !sessionNumber.MatchString(a.SessionID) || !operationName.MatchString(a.Operation) || !strings.HasSuffix(a.Operation, "/"+a.SessionID) || (a.Notebook != "" && !kernelRef.MatchString(a.Notebook)) {
		replyJSON(w, m.ID, map[string]any{"error": "invalid session or operation identifier"}, true)
		return
	}
	id, err := randomRecordID()
	if err != nil {
		replyJSON(w, m.ID, map[string]any{"error": "cannot create record identifier"}, true)
		return
	}
	var selected sessionRecord
	err = s.updateLedger(func(l *sessionLedger) error {
		for _, x := range l.Sessions {
			if x.Operation == a.Operation {
				selected = x
				return nil
			}
		}
		n := nowUTC()
		selected = sessionRecord{ID: id, Notebook: a.Notebook, SessionID: a.SessionID, Operation: a.Operation, State: "imported_unverified", CreatedAt: n, UpdatedAt: n}
		l.Sessions = append(l.Sessions, selected)
		return nil
	})
	if err != nil {
		replyJSON(w, m.ID, map[string]any{"error": "cannot persist session record"}, true)
		return
	}
	replyJSON(w, m.ID, map[string]any{"session": selected, "note": "Local record only; remote session was not changed or verified."}, false)
}

func (s *proxyServer) noteCancellation(m message) error {
	var args struct {
		Request map[string]any `json:"request"`
	}
	if err := json.Unmarshal(m.Params.Arguments, &args); err != nil {
		return err
	}
	id := stringID(args.Request["kernelSessionId"])
	if id == "" {
		id = stringID(args.Request["kernel_session_id"])
	}
	if !sessionNumber.MatchString(id) {
		return errors.New("invalid session id")
	}
	return s.updateLedger(func(l *sessionLedger) error {
		for i := range l.Sessions {
			if l.Sessions[i].SessionID == id {
				l.Sessions[i].State = "cancellation_requested"
				l.Sessions[i].UpdatedAt = nowUTC()
			}
		}
		return nil
	})
}

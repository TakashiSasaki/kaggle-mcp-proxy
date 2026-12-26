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
var stateMu sync.Mutex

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
	path := s.ledgerPath()
	return withStateLock(path, func() error {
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
		return storeJSON(path, ledger)
	})
}

// Serialize the small state transactions across threads and processes.
// A separate stable lock file survives atomic replacement of the state.
func withStateLock(path string, fn func() error) error {
	stateMu.Lock()
	defer stateMu.Unlock()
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
	return fn()
}

func storeJSON(path string, value any) error {
	dir := filepath.Dir(path)
	raw, err := json.MarshalIndent(value, "", "  ")
	if err != nil {
		return err
	}
	tmp, err := os.CreateTemp(dir, ".state-*")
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
	if decodeNumbers(raw, &envelope) != nil || envelope.Result.IsError {
		return nil
	}
	if envelope.Result.Structured != nil {
		return envelope.Result.Structured
	}
	for _, c := range envelope.Result.Content {
		var v map[string]any
		if decodeNumbers([]byte(c.Text), &v) == nil {
			return v
		}
	}
	return nil
}
func stringID(v any) string {
	switch x := v.(type) {
	case string:
		return x
	case json.Number:
		if n, err := x.Int64(); err == nil && n > 0 {
			return x.String()
		}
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
	replyJSON(w, m.ID, map[string]any{
		"sessions": result, "experiment_guide": experimentGuideLink(),
		"note": "Persisted local observations only; query Kaggle to determine current state. outcome_unknown must not be blindly retried.",
	}, false)
}
func (s *proxyServer) recoverSession(ctx context.Context, w http.ResponseWriter, m message) {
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
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, s.operationURL, bytes.NewReader(b))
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
	if json.Unmarshal(raw, &obj) != nil || obj == nil || (obj["name"] != nil && obj["name"] != rec.Operation) {
		replyJSON(w, m.ID, map[string]any{"error": "invalid operation response"}, true)
		return
	}
	if _, valid := obj["done"].(bool); obj["done"] != nil && !valid {
		replyJSON(w, m.ID, map[string]any{"error": "invalid operation status"}, true)
		return
	}
	result := sessionObservation(rec, obj, a.IncludeConnection, time.Now().UTC())
	replyJSON(w, m.ID, result, false)
}

// GetOperation remembers the creation even after a session ends. Its done
// flag cannot tell us whether that worker is still running. An imported
// record's timestamp is local registration time, not Kaggle acceptance.
func sessionObservation(rec sessionRecord, obj map[string]any, includeConnection bool, observed time.Time) map[string]any {
	done, _ := obj["done"].(bool)
	result := map[string]any{
		"record_id": rec.ID, "session_id": rec.SessionID, "operation": rec.Operation,
		"done": done, "local_state": rec.State, "observed_at": observed.Format(time.RFC3339Nano),
		"note": "This is an interactive creation operation. It cannot prove current session status, device allocation or quota release.",
	}
	if ack, err := time.Parse(time.RFC3339Nano, rec.UpdatedAt); err == nil && rec.State == "submitted" && !ack.After(observed) {
		result["seconds_since_acknowledgement"] = int64(observed.Sub(ack) / time.Second)
	}
	switch {
	case obj["error"] != nil:
		// Upstream messages can contain credentials and arbitrary notebook
		// data. Preserve only a numeric RPC code for diagnostics.
		failure := map[string]any{"details_omitted": true}
		if e, ok := obj["error"].(map[string]any); ok {
			if n, ok := e["code"].(float64); ok && n == float64(int32(n)) {
				failure["code"] = int32(n)
			}
		}
		result["operation_error"] = failure
		result["next"] = "Creation reported an error. Check this exact session and clean up if necessary before considering another request."
	case !done:
		result["next_read"] = map[string]any{"tool": "local_session_recover", "arguments": map[string]any{"record_id": rec.ID}}
		result["next"] = "Back off and poll the same operation. Check get_accelerator_quota again after cleanup. Its time_used can change during startup. Do not create a duplicate."
	case obj["response"] == nil:
		result["next"] = "Creation finished without connection data. Inspect the operation and session before any retry. Clean up your verified session if necessary."
	default:
		result["next"] = "Verify the session ID. Use a trusted Jupyter client with include_connection=true and check devices and mounts. Keep connection data secret. Delete your kernel and use cancel_notebook_session with your verified kernelSessionId when finished."
		if includeConnection {
			result["connection"] = obj["response"]
		}
	}
	if rec.State == "cancellation_requested" {
		delete(result, "next_read")
		result["next"] = "Cancellation was already requested. Check get_accelerator_quota and session state separately. A completed creation operation can outlive the worker."
	}
	return result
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

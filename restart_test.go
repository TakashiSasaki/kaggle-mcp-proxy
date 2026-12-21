package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

// A subprocess lets the tests exit abruptly at exact boundaries without
// involving a Kaggle account, the installed binary, or the production ledger.
func TestBatchProcessHelper(t *testing.T) {
	phase := os.Getenv("KAGGLE_PROXY_TEST_PHASE")
	if phase == "" {
		return
	}
	dir := os.Getenv("KAGGLE_PROXY_TEST_DIR")
	s := newDefaultServer()
	s.tokenPath = filepath.Join(dir, "test-token")
	s.statePath = filepath.Join(dir, "ledger", "sessions.json")
	s.upstreamURL = os.Getenv("KAGGLE_PROXY_TEST_ENDPOINT")
	if !strings.HasPrefix(s.upstreamURL, "http://127.0.0.1:") {
		t.Fatal("expected test server")
	}
	a := batchExample()
	if phase == "before-send" {
		if _, created, err := s.beginBatch(a); err != nil || !created {
			t.Fatal("intent", err)
		}
		os.Exit(31)
	}
	if phase == "during-send" {
		base := http.DefaultTransport
		s.httpClient.Transport = mockTransport(func(r *http.Request) (*http.Response, error) {
			response, err := base.RoundTrip(r)
			if err != nil || response.StatusCode != 200 || r.Header.Get("Mcp-Name") != "save_notebook" {
				return response, err
			}
			// Upstream has received the request. Do not read its body.
			os.Exit(32)
			return response, nil
		})
	}
	if phase == "before-reply" {
		// Crash on first attempted downstream byte, after durable recording.
		w := &exitWriter{ResponseRecorder: httptest.NewRecorder()}
		s.handler(w, httptest.NewRequest("POST", "/mcp", strings.NewReader(mcpBody("local_batch_submit", a))))
		t.Fatal("downstream never reached")
	}
	if strings.HasPrefix(phase, "recover-") {
		want := strings.TrimPrefix(phase, "recover-")
		_, env := callMCP(t, s, mcpBody("local_batch_lookup", map[string]any{"run_id": a.RunID, "refresh": false}))
		if rec := readReceipt(t, env); rec.State != want {
			t.Fatalf("reopened %s instead of %s", rec.State, want)
		}
	}
	_, env := callMCP(t, s, mcpBody("local_batch_submit", a))
	if phase == "during-send" {
		t.Fatal("process did not exit")
	}
	if !strings.Contains(env.Result.Content[0].Text, `"replayed":true`) {
		t.Fatal("request was reissued")
	}
}

type exitWriter struct{ *httptest.ResponseRecorder }

func (*exitWriter) Write([]byte) (int, error) {
	os.Exit(33)
	return 0, io.ErrClosedPipe
}

func TestBatchProcessRestart(t *testing.T) {
	executable, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	for _, test := range []struct {
		phase, observed string
		exit            int
		calls           int32
	}{
		{"before-send", "outcome_unknown", 31, 0},
		{"during-send", "outcome_unknown", 32, 1},
		{"before-reply", "submitted", 33, 1},
	} {
		t.Run(test.phase, func(t *testing.T) {
			dir := t.TempDir()
			if err := os.WriteFile(filepath.Join(dir, "test-token"), []byte("fake-test-key"), 0600); err != nil {
				t.Fatal(err)
			}
			var calls atomic.Int32
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.Header.Get("Mcp-Name") == modelFileTool {
					fmt.Fprint(w, `{"jsonrpc":"2.0","id":"kaggle-proxy","result":{"structuredContent":{"files":[{"name":"config.json"}]},"content":[]}}`)
					return
				}
				calls.Add(1)
				var m message
				if err := json.NewDecoder(r.Body).Decode(&m); err != nil || m.Params.Name != "save_notebook" {
					t.Error("bad request")
					return
				}
				var arg struct{ Request map[string]any }
				if err := json.Unmarshal(m.Params.Arguments, &arg); err != nil {
					t.Error(err)
					return
				}
				fmt.Fprintf(w, `{"jsonrpc":"2.0","id":"kaggle-proxy","result":{"structuredContent":{"ref":%q,"version_number":1},"content":[]}}`, arg.Request["slugNullable"])
			}))
			defer server.Close()
			run := func(phase string, expected int) {
				ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
				defer cancel()
				cmd := exec.CommandContext(ctx, executable, "-test.run=^TestBatchProcessHelper$")
				cmd.Env = append(os.Environ(), "KAGGLE_PROXY_TEST_DIR="+dir, "KAGGLE_PROXY_TEST_ENDPOINT="+server.URL, "KAGGLE_PROXY_TEST_PHASE="+phase)
				out, err := cmd.CombinedOutput()
				if cmd.ProcessState == nil || cmd.ProcessState.ExitCode() != expected {
					t.Fatalf("unexpected %s exit %v: %s", phase, err, out)
				}
			}
			run(test.phase, test.exit)
			run("recover-"+test.observed, 0)
			if calls.Load() != test.calls {
				t.Fatalf("expected %d calls across restart, got %d", test.calls, calls.Load())
			}
		})
	}
}

func TestGracefulStopRecordsInFlightReceipt(t *testing.T) {
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	a := batchExample()
	entered := make(chan struct{})
	release := make(chan struct{})
	s := batchProxyForTest(t, func(r *http.Request) (*http.Response, error) {
		ref := checkSave(t, r, a)
		close(entered)
		select {
		case <-release:
		case <-time.After(5 * time.Second):
			return nil, context.DeadlineExceeded
		}
		return fakeToolResponse(map[string]any{"ref": ref, "version_number": 1}), nil
	})
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	stop := make(chan error, 1)
	go func() { stop <- serve(ctx, &http.Server{Handler: http.HandlerFunc(s.handler)}, listener) }()
	done := make(chan error, 1)
	go func() {
		client := &http.Client{Timeout: 5 * time.Second}
		res, err := client.Post("http://"+listener.Addr().String()+"/mcp", "application/json", strings.NewReader(mcpBody("local_batch_submit", a)))
		if err == nil {
			defer res.Body.Close()
			var env mcpCallEnvelope
			err = json.NewDecoder(res.Body).Decode(&env)
			if err == nil && (env.Result == nil || env.Result.IsError) {
				err = fmt.Errorf("unsuccessful response")
			}
		}
		done <- err
	}()
	select {
	case <-entered:
	case <-time.After(3 * time.Second):
		t.Fatal("no dispatch")
	}
	cancel()
	select {
	case <-stop:
		t.Fatal("returned before active handler completed")
	case <-time.After(30 * time.Millisecond):
	}
	close(release)
	if err := <-done; err != nil {
		t.Fatal(err)
	}
	if err := <-stop; err != nil {
		t.Fatal(err)
	}
	_, env := callMCP(t, freshProxy(s), mcpBody("local_batch_lookup", map[string]any{"run_id": a.RunID, "refresh": false}))
	if readReceipt(t, env).State != "submitted" {
		t.Fatal("receipt lost while stopping")
	}
}

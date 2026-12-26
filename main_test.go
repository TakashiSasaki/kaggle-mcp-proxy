package main

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

type mcpCallEnvelope struct {
	JSONRPC string `json:"jsonrpc"`
	ID      any    `json:"id"`
	Result  *struct {
		Content []struct {
			Type string `json:"type"`
			Text string `json:"text"`
		} `json:"content"`
		StructuredContent json.RawMessage `json:"structuredContent"`
		IsError           bool            `json:"isError"`
	} `json:"result"`
	Error *struct {
		Code    int            `json:"code"`
		Message string         `json:"message"`
		Data    map[string]any `json:"data"`
	} `json:"error"`
}

func setupFakeKaggle(t *testing.T, scriptBody string) *proxyServer {
	t.Helper()
	home := t.TempDir()
	t.Setenv("HOME", home)
	dir := filepath.Join(home, ".local", "bin")
	if err := os.MkdirAll(dir, 0700); err != nil {
		t.Fatal(err)
	}
	bin := filepath.Join(dir, "kaggle")
	if err := os.WriteFile(bin, []byte(scriptBody), 0700); err != nil {
		t.Fatal(err)
	}
	s := newDefaultServer()
	s.kaggleBin = bin
	return s
}

func callMCP(t *testing.T, s *proxyServer, body string) (*httptest.ResponseRecorder, mcpCallEnvelope) {
	t.Helper()
	req := httptest.NewRequest(http.MethodPost, "/mcp", strings.NewReader(body))
	w := httptest.NewRecorder()
	s.handler(w, req)
	var env mcpCallEnvelope
	if err := json.Unmarshal(w.Body.Bytes(), &env); err != nil {
		t.Fatalf("failed to decode JSON-RPC response (status %d): %v\nbody: %s", w.Code, err, w.Body.String())
	}
	return w, env
}

func TestLocalInvalidReference(t *testing.T) {
	req := httptest.NewRequest("POST", "/mcp", strings.NewReader(`{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"local_kernel_delete","arguments":{"kernel":"--yes"}}}`))
	w := httptest.NewRecorder()
	handler(w, req)
	var v struct {
		Result struct {
			IsError bool `json:"isError"`
		} `json:"result"`
	}
	if json.Unmarshal(w.Body.Bytes(), &v) != nil || !v.Result.IsError {
		t.Fatalf("expected error: %s", w.Body.String())
	}
}

func TestReferenceValidation(t *testing.T) {
	for _, s := range []string{"a/b", "a/b/2"} {
		if !kernelRef.MatchString(s) {
			t.Fatal(s)
		}
	}
	for _, s := range []string{"a/../../b", "--help", "a/b;whoami"} {
		if kernelRef.MatchString(s) {
			t.Fatal(s)
		}
	}
}

func TestKernelMetadataReportsSourcesAndCleansScratch(t *testing.T) {
	s := setupFakeKaggle(t, "#!/bin/sh\nprintf '%s' \"$5\" > \"$HOME/scratch-path\"\nprintf '%s' '{\"kernel_sources\":[\"owner/artifact\"],\"machine_shape\":\"NvidiaTeslaT4\",\"private_unrelated\":\"secret\"}' > \"$5/kernel-metadata.json\"\n")
	_, env := callMCP(t, s, `{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"local_kernel_metadata","arguments":{"kernel":"owner/model/1"}}}`)
	if env.Result == nil || env.Result.IsError {
		t.Fatalf("metadata call failed: %+v", env)
	}
	var data map[string]any
	if err := json.Unmarshal(env.Result.StructuredContent, &data); err != nil {
		t.Fatal(err)
	}
	sources, ok := data["kernel_sources"].([]any)
	if !ok || len(sources) != 1 || sources[0] != "owner/artifact" || data["machine_shape"] != "NvidiaTeslaT4" {
		t.Fatalf("unexpected metadata: %#v", data)
	}
	if _, ok := data["private_unrelated"]; ok {
		t.Fatal("unexpected metadata field exposed")
	}
	path, err := os.ReadFile(filepath.Join(os.Getenv("HOME"), "scratch-path"))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(string(path)); !os.IsNotExist(err) {
		t.Fatalf("scratch directory not removed: %v", err)
	}
}

func TestKernelMetadataMissingIsError(t *testing.T) {
	s := setupFakeKaggle(t, "#!/bin/sh\nexit 0\n")
	_, env := callMCP(t, s, `{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"local_kernel_metadata","arguments":{"kernel":"owner/model"}}}`)
	if env.Result == nil || !env.Result.IsError {
		t.Fatalf("missing metadata should fail: %+v", env)
	}
}

func TestLiveLogs(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	dir := filepath.Join(home, ".local", "bin")
	if err := os.MkdirAll(dir, 0700); err != nil {
		t.Fatal(err)
	}
	script := "#!/bin/sh\nprintf 'stage: model loading\\n'\n"
	if err := os.WriteFile(filepath.Join(dir, "kaggle"), []byte(script), 0700); err != nil {
		t.Fatal(err)
	}
	req := httptest.NewRequest("POST", "/mcp", strings.NewReader(`{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"local_kernel_logs","arguments":{"kernel":"a/b"}}}`))
	w := httptest.NewRecorder()
	handler(w, req)
	if !strings.Contains(w.Body.String(), "stage: model loading") || strings.Contains(w.Body.String(), `"isError":true`) {
		t.Fatal(w.Body.String())
	}
}

func TestNormalizedKernelStatusStates(t *testing.T) {
	cases := []struct {
		name            string
		cliOutput       string
		wantScheduler   string
		wantOutcome     string
		wantTerminal    bool
		wantAppStatus   string
		wantFailureMsg  string
		wantRawStatus   string
		wantIsErrorTool bool
	}{
		{
			name:          "queued",
			cliOutput:     "owner/nb has status \"KernelWorkerStatus.QUEUED\"\n",
			wantScheduler: "QUEUED",
			wantOutcome:   "pending",
			wantTerminal:  false,
			wantAppStatus: "unknown",
			wantRawStatus: "KernelWorkerStatus.QUEUED",
		},
		{
			name:          "running",
			cliOutput:     "owner/nb has status \"KernelWorkerStatus.RUNNING\"\n",
			wantScheduler: "RUNNING",
			wantOutcome:   "running",
			wantTerminal:  false,
			wantAppStatus: "unknown",
			wantRawStatus: "KernelWorkerStatus.RUNNING",
		},
		{
			name:          "complete_keeps_application_unknown",
			cliOutput:     "owner/nb has status \"KernelWorkerStatus.COMPLETE\"\n",
			wantScheduler: "COMPLETE",
			wantOutcome:   "completed",
			wantTerminal:  true,
			wantAppStatus: "unknown",
			wantRawStatus: "KernelWorkerStatus.COMPLETE",
		},
		{
			name:           "error_is_valid_negative_observation",
			cliOutput:      "owner/nb has status \"KernelWorkerStatus.ERROR\"\nFailure message: \"CUDA out of memory\"\n",
			wantScheduler:  "ERROR",
			wantOutcome:    "error",
			wantTerminal:   true,
			wantAppStatus:  "failed",
			wantFailureMsg: "CUDA out of memory",
			wantRawStatus:  "KernelWorkerStatus.ERROR",
		},
		{
			name:          "cancel_requested",
			cliOutput:     "owner/nb has status \"KernelWorkerStatus.CANCEL_REQUESTED\"\n",
			wantScheduler: "CANCEL_REQUESTED",
			wantOutcome:   "cancelling",
			wantTerminal:  false,
			wantAppStatus: "unknown",
			wantRawStatus: "KernelWorkerStatus.CANCEL_REQUESTED",
		},
		{
			name:          "cancel_acknowledged",
			cliOutput:     "owner/nb has status \"KernelWorkerStatus.CANCEL_ACKNOWLEDGED\"\n",
			wantScheduler: "CANCEL_ACKNOWLEDGED",
			wantOutcome:   "cancelled",
			wantTerminal:  true,
			wantAppStatus: "cancelled",
			wantRawStatus: "KernelWorkerStatus.CANCEL_ACKNOWLEDGED",
		},
		{
			name:          "unrecognized_output_is_unknown",
			cliOutput:     "something unexpected from CLI\n",
			wantScheduler: "UNKNOWN",
			wantOutcome:   "unknown",
			wantTerminal:  false,
			wantAppStatus: "unknown",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			dataFile := filepath.Join(t.TempDir(), "status.txt")
			if err := os.WriteFile(dataFile, []byte(tc.cliOutput), 0600); err != nil {
				t.Fatal(err)
			}
			s := setupFakeKaggle(t, fmt.Sprintf("#!/bin/sh\ncat %q\n", dataFile))
			_, env := callMCP(t, s, `{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"local_kernel_status","arguments":{"kernel":"owner/nb"}}}`)
			if env.Result == nil || env.Result.IsError != tc.wantIsErrorTool {
				t.Fatalf("unexpected isError: %+v", env)
			}
			var got normalizedKernelStatus
			if err := json.Unmarshal([]byte(env.Result.Content[0].Text), &got); err != nil {
				t.Fatalf("decode status json: %v", err)
			}
			if got.SchedulerStatus != tc.wantScheduler ||
				got.SchedulerOutcome != tc.wantOutcome ||
				got.Terminal != tc.wantTerminal ||
				got.ApplicationStatus != tc.wantAppStatus ||
				got.ApplicationVerified ||
				got.FailureMessage != tc.wantFailureMsg ||
				got.RawStatus != tc.wantRawStatus {
				t.Fatalf("mismatch: got %+v", got)
			}
			if got.Uncertainty == "" || got.Source != "kaggle_cli_kernels_status" {
				t.Fatalf("missing source/uncertainty: %+v", got)
			}
		})
	}
}

func TestKernelStatusFailureAndTimeout(t *testing.T) {
	t.Run("cli_403_error", func(t *testing.T) {
		s := setupFakeKaggle(t, "#!/bin/sh\necho \"Permission 'kernels.get' was denied\" >&2\nexit 1\n")
		_, env := callMCP(t, s, `{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"local_kernel_status","arguments":{"kernel":"owner/nb"}}}`)
		if env.Result == nil || !env.Result.IsError {
			t.Fatalf("expected tool error: %+v", env)
		}
		var errOut localToolError
		if err := json.Unmarshal([]byte(env.Result.Content[0].Text), &errOut); err != nil {
			t.Fatal(err)
		}
		if errOut.ErrorKind != "auth_or_permission" || errOut.Source != "kaggle_cli_kernels_status" || errOut.Uncertainty == "" {
			t.Fatalf("unexpected error classification: %+v", errOut)
		}
	})

	t.Run("cli_timeout", func(t *testing.T) {
		s := setupFakeKaggle(t, "#!/bin/sh\nsleep 2\n")
		s.cliTimeout = 100 * time.Millisecond
		_, env := callMCP(t, s, `{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"local_kernel_status","arguments":{"kernel":"owner/nb"}}}`)
		if env.Result == nil || !env.Result.IsError {
			t.Fatalf("expected timeout error: %+v", env)
		}
		var errOut localToolError
		if err := json.Unmarshal([]byte(env.Result.Content[0].Text), &errOut); err != nil {
			t.Fatal(err)
		}
		if !errOut.TimedOut || errOut.ErrorKind != "cli_timeout" {
			t.Fatalf("expected cli_timeout, got %+v", errOut)
		}
	})
}

func TestCompletedSchedulerButFailedApplicationScenario(t *testing.T) {
	// Simulates a Kaggle notebook that caught an exception and exited 0:
	// scheduler reports COMPLETE, while logs show application_status="failed".
	s := setupFakeKaggle(t, `#!/bin/sh
if [ "$2" = "status" ]; then
  printf 'owner/nb has status "KernelWorkerStatus.COMPLETE"\n'
elif [ "$2" = "logs" ]; then
  printf '2026-12-08T00:00:01Z STAGE start\nRESULT {"application_status":"failed","summary":"GPU missing"}\n'
fi
`)
	_, statusEnv := callMCP(t, s, `{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"local_kernel_status","arguments":{"kernel":"owner/nb"}}}`)
	var statusGot normalizedKernelStatus
	if err := json.Unmarshal([]byte(statusEnv.Result.Content[0].Text), &statusGot); err != nil {
		t.Fatal(err)
	}
	if statusGot.SchedulerStatus != "COMPLETE" || statusGot.ApplicationStatus != "unknown" || statusGot.ApplicationVerified {
		t.Fatalf("COMPLETE must not mark application verified/success: %+v", statusGot)
	}

	_, logEnv := callMCP(t, s, `{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"local_kernel_logs","arguments":{"kernel":"owner/nb","mode":"persisted"}}}`)
	var logGot logSnapshotResult
	if err := json.Unmarshal([]byte(logEnv.Result.Content[0].Text), &logGot); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(logGot.Logs, `"application_status":"failed"`) {
		t.Fatalf("expected failure marker in logs: %+v", logGot)
	}
}

func TestLogsLongTruncatedLatestTailAndTailLines(t *testing.T) {
	// Emit >1KB of logs and request max_bytes=256 so earlier lines are dropped and latest lines are kept.
	s := setupFakeKaggle(t, `#!/bin/sh
i=1
while [ $i -le 120 ]; do
  printf 'line-%03d old-or-new payload\n' "$i"
  i=$((i+1))
done
`)
	_, env := callMCP(t, s, `{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"local_kernel_logs","arguments":{"kernel":"owner/nb","max_bytes":256}}}`)
	if env.Result == nil || env.Result.IsError {
		t.Fatalf("unexpected error: %+v", env)
	}
	var got logSnapshotResult
	if err := json.Unmarshal([]byte(env.Result.Content[0].Text), &got); err != nil {
		t.Fatal(err)
	}
	if !got.Truncated || !got.Incomplete || got.Empty || got.TruncationStrategy != "tail" {
		t.Fatalf("expected truncated/incomplete tail result: %+v", got)
	}
	if got.DroppedPrefixBytes <= 0 || got.ReturnedBytes > 256 || got.TotalStdoutBytes <= 256 {
		t.Fatalf("unexpected byte counts: %+v", got)
	}
	if strings.Contains(got.Logs, "line-001") {
		t.Fatalf("expected oldest line to be dropped, got: %q", got.Logs)
	}
	if !strings.Contains(got.Logs, "line-120") {
		t.Fatalf("expected latest line-120 in tail snapshot, got: %q", got.Logs)
	}

	// Test tail_lines parameter
	_, envLines := callMCP(t, s, `{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"local_kernel_logs","arguments":{"kernel":"owner/nb","max_bytes":8192,"tail_lines":3}}}`)
	var gotLines logSnapshotResult
	if err := json.Unmarshal([]byte(envLines.Result.Content[0].Text), &gotLines); err != nil {
		t.Fatal(err)
	}
	if !gotLines.Truncated || !gotLines.Incomplete {
		t.Fatalf("expected truncated/incomplete when tail_lines drops lines: %+v", gotLines)
	}
	if strings.Contains(gotLines.Logs, "line-117") || !strings.Contains(gotLines.Logs, "line-118") || !strings.Contains(gotLines.Logs, "line-120") {
		t.Fatalf("unexpected tail_lines output: %q", gotLines.Logs)
	}
}

func TestPersistedLogContent(t *testing.T) {
	const notice = "Warning: Looks like you're using an outdated `kaggle` version (installed: 2.2.5), please consider upgrading to the latest version (2.2.6)\n"
	for _, tc := range []struct {
		name, text string
		empty      bool
	}{
		{"cli_printed_empty_log", "\n", true},
		{"update_notice_only", notice + "\n", true},
		{"notice_and_worker", notice + "load 1.87\n", false},
		{"worker_warning", "Warning: something else\n", false},
		{"blank_lines", " \r\n\t\n", true},
		{"nonblank", " 0\n", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("MOCK_LOG_OUTPUT", tc.text)
			s := setupFakeKaggle(t, "#!/bin/sh\nprintf '%s' \"$MOCK_LOG_OUTPUT\"\n")
			_, env := callMCP(t, s, mcpBody("local_kernel_logs", map[string]string{"kernel": "owner/nb/1", "mode": "persisted"}))
			if env.Result == nil || env.Result.IsError {
				t.Fatalf("unexpected log error: %+v", env)
			}
			var got logSnapshotResult
			if err := json.Unmarshal(env.Result.StructuredContent, &got); err != nil {
				t.Fatal(err)
			}
			if got.Empty != tc.empty || got.Incomplete != tc.empty || got.TimedOut ||
				got.Logs != tc.text || got.ReturnedBytes != len(tc.text) || got.TotalStdoutBytes != int64(len(tc.text)) {
				t.Fatalf("unexpected log snapshot: %+v", got)
			}
		})
	}
}

func TestLogsTimeoutEmptyAndDisconnect(t *testing.T) {
	t.Run("timeout_with_partial_output", func(t *testing.T) {
		s := setupFakeKaggle(t, "#!/bin/sh\nprintf 'partial line\\n'\nsleep 2\n")
		s.defaultLogTimeout = 120 * time.Millisecond
		_, env := callMCP(t, s, `{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"local_kernel_logs","arguments":{"kernel":"owner/nb"}}}`)
		if env.Result == nil || env.Result.IsError {
			t.Fatalf("snapshot timeout should not be isError: %+v", env)
		}
		var got logSnapshotResult
		if err := json.Unmarshal([]byte(env.Result.Content[0].Text), &got); err != nil {
			t.Fatal(err)
		}
		if !got.TimedOut || !got.Incomplete || got.Empty || !strings.Contains(got.Logs, "partial line") {
			t.Fatalf("unexpected timeout snapshot: %+v", got)
		}
	})

	t.Run("timeout_with_empty_output", func(t *testing.T) {
		s := setupFakeKaggle(t, "#!/bin/sh\nsleep 2\n")
		s.defaultLogTimeout = 100 * time.Millisecond
		_, env := callMCP(t, s, `{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"local_kernel_logs","arguments":{"kernel":"owner/nb"}}}`)
		if env.Result == nil || env.Result.IsError {
			t.Fatalf("empty snapshot timeout should not be isError: %+v", env)
		}
		var got logSnapshotResult
		if err := json.Unmarshal([]byte(env.Result.Content[0].Text), &got); err != nil {
			t.Fatal(err)
		}
		if !got.TimedOut || !got.Incomplete || !got.Empty {
			t.Fatalf("unexpected empty timeout snapshot: %+v", got)
		}
	})

	t.Run("empty_exit_zero", func(t *testing.T) {
		s := setupFakeKaggle(t, "#!/bin/sh\nexit 0\n")
		_, env := callMCP(t, s, `{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"local_kernel_logs","arguments":{"kernel":"owner/nb"}}}`)
		var got logSnapshotResult
		if err := json.Unmarshal([]byte(env.Result.Content[0].Text), &got); err != nil {
			t.Fatal(err)
		}
		if got.TimedOut || !got.Empty || !got.Incomplete {
			t.Fatalf("expected empty & incomplete on zero output: %+v", got)
		}
	})

	t.Run("stream_disconnect_on_stderr", func(t *testing.T) {
		s := setupFakeKaggle(t, "#!/bin/sh\nprintf 'line 1\\n'\nprintf 'Log stream connection failed 5 times with no new data; giving up.\\n' >&2\n")
		_, env := callMCP(t, s, `{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"local_kernel_logs","arguments":{"kernel":"owner/nb"}}}`)
		var got logSnapshotResult
		if err := json.Unmarshal([]byte(env.Result.Content[0].Text), &got); err != nil {
			t.Fatal(err)
		}
		if !got.StreamDisconnected || !got.Incomplete || env.Result.IsError {
			t.Fatalf("expected stream_disconnected & incomplete with isError=false: %+v", got)
		}
	})

	t.Run("persisted_mode_and_versioned_logs", func(t *testing.T) {
		s := setupFakeKaggle(t, "#!/bin/sh\nprintf 'args:%s\\n' \"$*\"\n")
		_, env := callMCP(t, s, `{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"local_kernel_logs","arguments":{"kernel":"owner/nb","mode":"persisted"}}}`)
		var got logSnapshotResult
		if err := json.Unmarshal([]byte(env.Result.Content[0].Text), &got); err != nil {
			t.Fatal(err)
		}
		if got.Mode != "persisted" || strings.Contains(got.Logs, "-f") {
			t.Fatalf("expected persisted mode without -f: %+v", got)
		}

		_, verEnv := callMCP(t, s, `{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"local_kernel_logs","arguments":{"kernel":"owner/nb/2"}}}`)
		if verEnv.Result.IsError || !strings.Contains(verEnv.Result.Content[0].Text, "kernels logs -f owner/nb/2") {
			t.Fatalf("version not forwarded to log stream")
		}
		_, persisted := callMCP(t, s, `{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"local_kernel_logs","arguments":{"kernel":"owner/nb/2","mode":"persisted"}}}`)
		if persisted.Result.IsError || !strings.Contains(persisted.Result.Content[0].Text, "kernels logs owner/nb/2") {
			t.Fatalf("version not forwarded to persisted logs")
		}
	})
}

func TestDeleteDistinguishedFromCancelAndNoAutoRetry(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	dir := filepath.Join(home, ".local", "bin")
	if err := os.MkdirAll(dir, 0700); err != nil {
		t.Fatal(err)
	}
	countFile := filepath.Join(home, "calls.txt")
	script := fmt.Sprintf("#!/bin/sh\necho call >> %q\necho \"Kernel owner/nb deleted successfully\"\n", countFile)
	bin := filepath.Join(dir, "kaggle")
	if err := os.WriteFile(bin, []byte(script), 0700); err != nil {
		t.Fatal(err)
	}
	s := newDefaultServer()
	s.kaggleBin = bin

	// Versioned delete must be rejected upfront without invoking CLI.
	_, verEnv := callMCP(t, s, `{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"local_kernel_delete","arguments":{"kernel":"owner/nb/3"}}}`)
	if verEnv.Result == nil || !verEnv.Result.IsError || !strings.Contains(verEnv.Result.Content[0].Text, "cancel_notebook_session") {
		t.Fatalf("expected versioned delete rejection mentioning cancel_notebook_session: %+v", verEnv)
	}
	if _, err := os.Stat(countFile); !os.IsNotExist(err) {
		t.Fatalf("CLI should not have been called for versioned delete")
	}

	// Failing delete must NOT auto-retry.
	failScript := fmt.Sprintf("#!/bin/sh\necho failcall >> %q\necho \"503 Service Unavailable\" >&2\nexit 1\n", countFile)
	if err := os.WriteFile(bin, []byte(failScript), 0700); err != nil {
		t.Fatal(err)
	}
	_, failEnv := callMCP(t, s, `{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"local_kernel_delete","arguments":{"kernel":"owner/nb"}}}`)
	if failEnv.Result == nil || !failEnv.Result.IsError {
		t.Fatalf("expected delete failure: %+v", failEnv)
	}
	callsBytes, err := os.ReadFile(countFile)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Count(string(callsBytes), "failcall") != 1 {
		t.Fatalf("delete must not auto-retry, got %q", string(callsBytes))
	}

	// Successful delete clearly reports deletion vs cancellation.
	if err := os.WriteFile(bin, []byte(script), 0700); err != nil {
		t.Fatal(err)
	}
	_, okEnv := callMCP(t, s, `{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"local_kernel_delete","arguments":{"kernel":"owner/nb"}}}`)
	if okEnv.Result == nil || okEnv.Result.IsError {
		t.Fatalf("unexpected delete failure: %+v", okEnv)
	}
	var delGot deleteKernelResult
	if err := json.Unmarshal([]byte(okEnv.Result.Content[0].Text), &delGot); err != nil {
		t.Fatal(err)
	}
	if !delGot.Deleted || delGot.CancelledSession || delGot.Action != "delete_kernel" || delGot.Scope != "entire_notebook" {
		t.Fatalf("unexpected delete payload: %+v", delGot)
	}
}

func TestTailBufferUTF8Boundary(t *testing.T) {
	// Multi-byte UTF-8 rune ("あ" is 3 bytes) split across tail boundary must remain valid UTF-8.
	s := setupFakeKaggle(t, "#!/bin/sh\npython3 -c 'import sys; sys.stdout.write(\"x\"*250 + \"あ\"*10)'\n")
	_, env := callMCP(t, s, `{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"local_kernel_logs","arguments":{"kernel":"owner/nb","max_bytes":256}}}`)
	if env.Result == nil || env.Result.IsError {
		t.Fatalf("unexpected error: %+v", env)
	}
	var got logSnapshotResult
	if err := json.Unmarshal([]byte(env.Result.Content[0].Text), &got); err != nil {
		t.Fatal(err)
	}
	if !got.Truncated || !strings.HasSuffix(got.Logs, "あ") {
		t.Fatalf("expected truncated UTF-8 suffix preserved: %+v", got)
	}
}

func TestUpstreamProxyBehaviorComprehensive(t *testing.T) {
	tokenDir := t.TempDir()
	tokenPath := filepath.Join(tokenDir, "access_token")
	if err := os.WriteFile(tokenPath, []byte("secret-test-token\n"), 0600); err != nil {
		t.Fatal(err)
	}

	var calls int32
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		atomic.AddInt32(&calls, 1)
		if r.Header.Get("Authorization") != "Bearer secret-test-token" {
			http.Error(w, "unauthorized", http.StatusUnauthorized)
			return
		}
		var req message
		_ = json.NewDecoder(r.Body).Decode(&req)
		switch req.Method {
		case "tools/list":
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprint(w, ": ping\n\ndata: {\"jsonrpc\":\"2.0\",\"method\":\"notifications/progress\"}\n\nevent: message\ndata: {\"jsonrpc\":\"2.0\",\"id\":1,\ndata: \"result\":{\"tools\":[{\"name\":\"get_notebook_session_status\"}]}}\n\n")
		case "tools/call":
			if r.Header.Get("Mcp-Name") != req.Params.Name {
				http.Error(w, "incorrect Mcp-Name", http.StatusBadRequest)
				return
			}
			switch req.Params.Name {
			case "get_notebook_session_status":
				w.Header().Set("Content-Type", "application/json")
				fmt.Fprint(w, `{"jsonrpc":"2.0","id":2,"result":{"content":[{"type":"text","text":"{}"}],"isError":false}}`)
			case "save_notebook":
				w.Header().Set("Content-Type", "application/json")
				fmt.Fprint(w, `{"jsonrpc":"2.0","id":3,"result":{"content":[{"type":"text","text":"{\"error\":\"Maximum batch GPU session count of 2 reached\"}"}],"isError":false}}`)
			case "upstream_502_html":
				w.Header().Set("Content-Type", "text/html")
				w.WriteHeader(http.StatusBadGateway)
				fmt.Fprint(w, `<html>Bad Gateway</html>`)
			case "upstream_slow":
				time.Sleep(250 * time.Millisecond)
				w.Header().Set("Content-Type", "application/json")
				fmt.Fprint(w, `{"jsonrpc":"2.0","id":5,"result":{}}`)
			case "upstream_empty_200":
				w.WriteHeader(http.StatusOK)
			}
		}
	}))
	defer upstream.Close()

	s := newDefaultServer()
	s.upstreamURL = upstream.URL
	s.tokenPath = tokenPath
	s.httpClient = &http.Client{Timeout: 120 * time.Millisecond}

	// 1. tools/list SSE merges local additions alongside upstream tools
	wList, _ := callMCP(t, s, `{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}`)
	if wList.Code != http.StatusOK {
		t.Fatalf("tools/list status %d: %s", wList.Code, wList.Body.String())
	}
	var listResp struct {
		Result struct {
			Tools []struct {
				Name        string `json:"name"`
				Description string `json:"description"`
			} `json:"tools"`
		} `json:"result"`
	}
	if err := json.Unmarshal(wList.Body.Bytes(), &listResp); err != nil {
		t.Fatal(err)
	}
	names := map[string]bool{}
	for _, tool := range listResp.Result.Tools {
		names[tool.Name] = true
		if tool.Name == "get_notebook_session_status" {
			requireGuidance(t, tool.Description, "[Kaggle MCP bridge]", "QUEUED", "local_kernel_status")
		}
	}
	for _, want := range []string{"get_notebook_session_status", "local_kernel_logs", "local_kernel_status", "local_kernel_delete"} {
		if !names[want] {
			t.Fatalf("missing tool %s in %+v", want, names)
		}
	}

	// 2. Valid empty `{}` upstream status is NOT turned into an error
	wEmptyStatus, envEmpty := callMCP(t, s, `{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"get_notebook_session_status","arguments":{"request":{}}}}`)
	if wEmptyStatus.Code != http.StatusOK || envEmpty.Error != nil || envEmpty.Result == nil || envEmpty.Result.IsError || envEmpty.Result.Content[0].Text != "{}" {
		t.Fatalf("valid `{}` upstream result corrupted: status=%d body=%s", wEmptyStatus.Code, wEmptyStatus.Body.String())
	}
	// The upstream header must follow the JSON-RPC name, not a caller-supplied mismatch.
	request := httptest.NewRequest(http.MethodPost, "/mcp", strings.NewReader(`{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"get_notebook_session_status","arguments":{"request":{}}}}`))
	request.Header.Set("Mcp-Name", "wrong_tool")
	response := httptest.NewRecorder()
	s.handler(response, request)
	if response.Code != http.StatusOK {
		t.Fatalf("incorrect forwarded tool name: status=%d body=%s", response.Code, response.Body.String())
	}

	// 3. Preserve a domain rejection and flag it for MCP clients
	wSaveNeg, envSave := callMCP(t, s, `{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"save_notebook","arguments":{"request":{}}}}`)
	if wSaveNeg.Code != http.StatusOK || envSave.Error != nil || envSave.Result == nil || !envSave.Result.IsError || !strings.Contains(envSave.Result.Content[0].Text, "Maximum batch GPU session count") {
		t.Fatalf("valid negative upstream result corrupted: status=%d body=%s", wSaveNeg.Code, wSaveNeg.Body.String())
	}

	// 4. Upstream HTTP 502 HTML becomes structured JSON-RPC error with source & uncertainty and no secret leak
	w502, env502 := callMCP(t, s, `{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"upstream_502_html","arguments":{}}}`)
	if w502.Code != http.StatusBadGateway || env502.Error == nil || env502.Error.Data["source"] != "upstream_kaggle_mcp" || strings.Contains(w502.Body.String(), "secret-test-token") {
		t.Fatalf("unexpected 502 handling: status=%d body=%s", w502.Code, w502.Body.String())
	}

	// 5. Upstream timeout returns 504 JSON-RPC error and does NOT auto-retry
	beforeCalls := atomic.LoadInt32(&calls)
	wSlow, envSlow := callMCP(t, s, `{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"upstream_slow","arguments":{}}}`)
	afterCalls := atomic.LoadInt32(&calls)
	if afterCalls-beforeCalls != 1 {
		t.Fatalf("expected exactly 1 upstream attempt (no auto-retry), got %d", afterCalls-beforeCalls)
	}
	if wSlow.Code != http.StatusGatewayTimeout || envSlow.Error == nil || envSlow.Error.Data["timed_out"] != true {
		t.Fatalf("unexpected timeout response: status=%d body=%s", wSlow.Code, wSlow.Body.String())
	}

	// 6. Empty HTTP 200 on tools/call returns 502 JSON-RPC error
	wEmpty200, envEmpty200 := callMCP(t, s, `{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"upstream_empty_200","arguments":{}}}`)
	if wEmpty200.Code != http.StatusBadGateway || envEmpty200.Error == nil {
		t.Fatalf("expected 502 on empty upstream 200: status=%d body=%s", wEmpty200.Code, wEmpty200.Body.String())
	}

	// 7. Missing token returns 503 JSON-RPC error without disclosing token contents
	sNoTok := newDefaultServer()
	sNoTok.upstreamURL = upstream.URL
	sNoTok.tokenPath = filepath.Join(tokenDir, "missing_token")
	wTok, envTok := callMCP(t, sNoTok, `{"jsonrpc":"2.0","id":7,"method":"tools/list","params":{}}`)
	if wTok.Code != http.StatusServiceUnavailable || envTok.Error == nil || envTok.Error.Data["source"] != "local_proxy" {
		t.Fatalf("unexpected missing token response: status=%d body=%s", wTok.Code, wTok.Body.String())
	}
}

func TestFollowInterpreterIsIsolated(t *testing.T) {
	s := setupFakeKaggle(t, "#!/bin/sh\necho normal\n")
	python := filepath.Join(t.TempDir(), "python")
	if err := os.WriteFile(python, []byte(`#!/bin/sh
test "$1" = -I && test "$2" = -c && test "$4 $5 $6 $7" = "kernels logs -f owner/nb/1" || exit 2
echo live
`), 0700); err != nil {
		t.Fatal(err)
	}
	t.Setenv("KAGGLE_PROXY_FOLLOW_PYTHON", python)
	for mode, want := range map[string]string{"follow": "live", "persisted": "normal"} {
		_, env := callMCP(t, s, mcpBody("local_kernel_logs", map[string]string{"kernel": "owner/nb/1", "mode": mode}))
		var got logSnapshotResult
		if env.Result == nil || env.Result.IsError || json.Unmarshal(env.Result.StructuredContent, &got) != nil || strings.TrimSpace(got.Logs) != want {
			t.Fatal(mode, got)
		}
	}
}

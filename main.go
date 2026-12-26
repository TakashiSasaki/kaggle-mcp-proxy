package main

import (
	"bytes"
	"context"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"syscall"
	"time"
)

//go:embed scripts/follow_logs.py
var followLogsScript string

var version = "dev"

const (
	defaultUpstreamURL   = "https://www.kaggle.com/mcp"
	defaultLogSeconds    = 10
	minLogSeconds        = 1
	maxLogSeconds        = 120
	defaultMaxLogBytes   = 16384
	minMaxLogBytes       = 256
	maxMaxLogBytes       = 131072
	maxTailLines         = 5000
	defaultCLITimeout    = 30 * time.Second
	defaultHTTPTimeout   = 120 * time.Second
	maxRequestBodyBytes  = 4 << 20
	maxResponseBodyBytes = 16 << 20
)

// Match only the complete CLI update notice. Preserve all raw bytes for callers.
var cliUpdateNotice = regexp.MustCompile("^Warning: Looks like you're using an outdated `kaggle` version " +
	`\(installed: [0-9]+(\.[0-9]+)+\), please consider upgrading to the latest version \([0-9]+(\.[0-9]+)+\)$`)

var kernelRef = regexp.MustCompile(`^[A-Za-z0-9_][A-Za-z0-9_-]*/[A-Za-z0-9_-]+(?:/[1-9][0-9]*)?$`)

var additions = []map[string]any{
	experimentGuideTool,
	modelCatalogTool,
	kernelResultTool,
	batchSubmitTool,
	batchLookupTool,
	datasetCreateTool,
	datasetLookupTool,
	{
		"name":        "local_session_register",
		"description": "Import a verified creation operation and matching session_id only if absent from local_sessions_list. This saves a local record for local_session_recover. It does not start or verify remote work.",
		"inputSchema": map[string]any{"type": "object", "properties": map[string]any{
			"session_id": map[string]any{"type": "string", "description": "Numeric kernelSessionId as a string. Never guess it from a notebook ID."},
			"operation":  map[string]any{"type": "string", "description": "Exact operations/create-kernel-session/<session_id> from Kaggle."},
			"notebook":   map[string]any{"type": "string", "description": "Known owner/notebook reference, if available."},
		}, "required": []string{"session_id", "operation"}, "additionalProperties": false},
		"annotations": map[string]any{"readOnlyHint": false, "idempotentHint": true, "openWorldHint": false},
	},
	{
		"name":        "local_sessions_list",
		"description": "Find local interactive receipts after create_notebook_session or a disconnect. Match the operation and notebook before passing record_id to local_session_recover. State is historical. Do not resubmit an outcome_unknown. For a batch run_id use local_batch_lookup. See experiment_guide for Jupyter cleanup and file staging.",
		"inputSchema": map[string]any{"type": "object", "properties": map[string]any{}, "additionalProperties": false},
		"annotations": map[string]any{"readOnlyHint": true, "idempotentHint": true, "openWorldHint": false},
	},
	{
		"name":        "local_session_recover",
		"description": "Poll an interactive creation operation from local_sessions_list. While pending, follow next_read with backoff. Check local_state, done and operation_error before connecting. A finished creation can outlive the worker. Verify devices in Jupyter. Keep connection data secret. Delete your kernel and call cancel_notebook_session with the verified session ID when finished. This read never restarts a session.",
		"inputSchema": map[string]any{"type": "object", "properties": map[string]any{
			"record_id":          map[string]any{"type": "string", "description": "32-character local_sessions_list record_id for this creation operation."},
			"include_connection": map[string]any{"type": "boolean", "description": "Default false. Enable only in a trusted client connecting to Jupyter. Both the URL path and token are credentials. Never log or display them."},
		}, "required": []string{"record_id"}, "additionalProperties": false},
		"annotations": map[string]any{"readOnlyHint": true, "idempotentHint": true, "openWorldHint": true},
	},
	{
		"name":        "local_kernel_metadata",
		"description": "Read saved notebook metadata via Kaggle CLI. Shape and accelerator flags describe the request. Verify the actual device in the worker. Attached notebook versions may be missing, so verify mounted input hashes. Does not expose or stop session IDs.",
		"inputSchema": map[string]any{"type": "object", "properties": map[string]any{"kernel": map[string]any{"type": "string", "description": "owner/notebook or owner/notebook/version"}}, "required": []string{"kernel"}, "additionalProperties": false},
		"annotations": map[string]any{"readOnlyHint": true, "idempotentHint": true, "openWorldHint": true},
	},
	{
		"name":        "local_kernel_logs",
		"description": "Read owner/notebook/version via Kaggle CLI. Use follow to watch logs (10s snapshot) or persisted after completion. This cannot execute cells. For interactive code use create_notebook_session and a trusted Jupyter client. Check empty, incomplete and truncated. Logs can lag. Confirm status via local_kernel_status and compare the RESULT digest with local_kernel_result.",
		"inputSchema": map[string]any{
			"type": "object",
			"properties": map[string]any{
				"kernel": map[string]any{
					"type":        "string",
					"description": "owner/notebook or owner/notebook/version (positive numeric version)",
				},
				"mode": map[string]any{
					"type":        "string",
					"enum":        []string{"follow", "persisted"},
					"description": "follow (default, streams live logs with -f for up to snapshot_seconds) or persisted (one-shot persisted log for completed runs)",
				},
				"snapshot_seconds": map[string]any{
					"type":        "integer",
					"minimum":     minLogSeconds,
					"maximum":     maxLogSeconds,
					"description": "Bounded wait window in seconds for follow mode (default 10). Only bounds this snapshot call, not the Kaggle job.",
				},
				"max_bytes": map[string]any{
					"type":        "integer",
					"minimum":     minMaxLogBytes,
					"maximum":     maxMaxLogBytes,
					"description": "Maximum log bytes returned from the tail of the output (default 16384).",
				},
				"tail_lines": map[string]any{
					"type":        "integer",
					"minimum":     1,
					"maximum":     maxTailLines,
					"description": "Optional maximum number of trailing lines to return from the tail buffer.",
				},
			},
			"required":             []string{"kernel"},
			"additionalProperties": false,
		},
		"annotations": map[string]any{
			"readOnlyHint":   true,
			"idempotentHint": true,
			"openWorldHint":  true,
		},
	},
	{
		"name":        "local_kernel_status",
		"description": "Poll scheduler_status for owner/notebook/version via Kaggle CLI. QUEUED is pending and can outlast timeout_seconds by hours, especially on TPU. Back off and recheck the same version. Do not resubmit or cancel solely due to a wait. ERROR and CANCEL_* are scheduler states. RUNNING does not prove device use. After COMPLETE check local_kernel_result for report.success, actual device and outputs.",
		"inputSchema": map[string]any{
			"type": "object",
			"properties": map[string]any{
				"kernel": map[string]any{
					"type":        "string",
					"description": "owner/notebook or owner/notebook/version",
				},
			},
			"required":             []string{"kernel"},
			"additionalProperties": false,
		},
		"annotations": map[string]any{
			"readOnlyHint":   true,
			"idempotentHint": true,
			"openWorldHint":  true,
		},
	},
	{
		"name":        "local_kernel_delete",
		"description": "Permanently delete an entire notebook (owner/notebook) via Kaggle CLI. Destructive and irreversible. Never use for an individual version or to stop work. To cancel your session use cancel_notebook_session with its verified kernelSessionId.",
		"inputSchema": map[string]any{
			"type": "object",
			"properties": map[string]any{
				"kernel": map[string]any{
					"type":        "string",
					"description": "owner/notebook (version suffixes are rejected; deletion targets the entire notebook)",
				},
			},
			"required":             []string{"kernel"},
			"additionalProperties": false,
		},
		"annotations": map[string]any{
			"readOnlyHint":    false,
			"destructiveHint": true,
			"idempotentHint":  false,
			"openWorldHint":   true,
		},
	},
}

type proxyServer struct {
	upstreamURL       string
	kaggleBin         string
	tokenPath         string
	httpClient        *http.Client
	defaultLogTimeout time.Duration
	cliTimeout        time.Duration
	defaultMaxBytes   int
	statePath         string
	operationURL      string
}

func newDefaultServer() *proxyServer {
	return &proxyServer{
		upstreamURL:       defaultUpstreamURL,
		operationURL:      "https://api.kaggle.com/v1/common.OperationsService/GetOperation",
		httpClient:        &http.Client{Timeout: defaultHTTPTimeout, CheckRedirect: rejectRedirect},
		defaultLogTimeout: defaultLogSeconds * time.Second,
		cliTimeout:        defaultCLITimeout,
		defaultMaxBytes:   defaultMaxLogBytes,
	}
}

var defaultServer = newDefaultServer()

func (s *proxyServer) resolveKaggleBin() string {
	if s.kaggleBin != "" {
		return s.kaggleBin
	}
	return filepath.Join(os.Getenv("HOME"), ".local/bin/kaggle")
}

func (s *proxyServer) resolveTokenPath() string {
	if s.tokenPath != "" {
		return s.tokenPath
	}
	return filepath.Join(os.Getenv("HOME"), ".kaggle/access_token")
}

type message struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id"`
	Method  string          `json:"method"`
	Params  struct {
		Name      string          `json:"name"`
		Arguments json.RawMessage `json:"arguments"`
	} `json:"params"`
}

type normalizedKernelStatus struct {
	Kernel              string `json:"kernel"`
	Source              string `json:"source"`
	SchedulerStatus     string `json:"scheduler_status"`
	RawStatus           string `json:"raw_status,omitempty"`
	SchedulerOutcome    string `json:"scheduler_outcome"`
	Terminal            bool   `json:"terminal"`
	ApplicationStatus   string `json:"application_status"`
	ApplicationVerified bool   `json:"application_verified"`
	FailureMessage      string `json:"failure_message,omitempty"`
	Uncertainty         string `json:"uncertainty"`
	RawOutput           string `json:"raw_output"`
	Stderr              string `json:"stderr,omitempty"`
}

type logSnapshotResult struct {
	Kernel             string `json:"kernel"`
	Source             string `json:"source"`
	Mode               string `json:"mode"`
	SnapshotSeconds    int    `json:"snapshot_seconds,omitempty"`
	TimedOut           bool   `json:"timed_out"`
	Incomplete         bool   `json:"incomplete"`
	Empty              bool   `json:"empty"`
	Truncated          bool   `json:"truncated"`
	TruncationStrategy string `json:"truncation_strategy"`
	MaxBytes           int    `json:"max_bytes"`
	TailLines          *int   `json:"tail_lines,omitempty"`
	TotalStdoutBytes   int64  `json:"total_stdout_bytes"`
	ReturnedBytes      int    `json:"returned_bytes"`
	DroppedPrefixBytes int64  `json:"dropped_prefix_bytes"`
	StreamDisconnected bool   `json:"stream_disconnected,omitempty"`
	Logs               string `json:"logs"`
	Stderr             string `json:"stderr,omitempty"`
	Uncertainty        string `json:"uncertainty"`
}

type deleteKernelResult struct {
	Kernel           string `json:"kernel"`
	Action           string `json:"action"`
	Scope            string `json:"scope"`
	Deleted          bool   `json:"deleted"`
	CancelledSession bool   `json:"cancelled_session"`
	Source           string `json:"source"`
	RawOutput        string `json:"raw_output"`
	Stderr           string `json:"stderr,omitempty"`
	Note             string `json:"note"`
}

type localToolError struct {
	Tool        string `json:"tool"`
	Kernel      string `json:"kernel,omitempty"`
	Source      string `json:"source"`
	Error       string `json:"error"`
	ErrorKind   string `json:"error_kind"`
	TimedOut    bool   `json:"timed_out,omitempty"`
	ExitCode    *int   `json:"exit_code,omitempty"`
	Stdout      string `json:"stdout,omitempty"`
	Stderr      string `json:"stderr,omitempty"`
	Uncertainty string `json:"uncertainty"`
}

type tailBuffer struct {
	mu    sync.Mutex
	limit int
	total int64
	buf   []byte
}

func newTailBuffer(limit int) *tailBuffer {
	if limit <= 0 {
		limit = defaultMaxLogBytes
	}
	return &tailBuffer{limit: limit}
}

func (b *tailBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	n := len(p)
	b.total += int64(n)
	if n >= b.limit {
		b.buf = append(b.buf[:0], p[n-b.limit:]...)
		return n, nil
	}
	if len(b.buf)+n <= b.limit {
		b.buf = append(b.buf, p...)
		return n, nil
	}
	drop := len(b.buf) + n - b.limit
	copy(b.buf, b.buf[drop:])
	b.buf = append(b.buf[:len(b.buf)-drop], p...)
	return n, nil
}

func (b *tailBuffer) snapshot() (text string, totalBytes int64, droppedBytes int64, truncated bool) {
	b.mu.Lock()
	defer b.mu.Unlock()
	totalBytes = b.total
	out := append([]byte(nil), b.buf...)
	droppedBytes = totalBytes - int64(len(out))
	if droppedBytes > 0 {
		// Advance past any split leading UTF-8 continuation bytes so output remains valid UTF-8.
		skipped := 0
		for skipped < 3 && len(out) > 0 && (out[0]&0xC0) == 0x80 {
			out = out[1:]
			skipped++
		}
		droppedBytes += int64(skipped)
		truncated = true
	}
	return string(out), totalBytes, droppedBytes, truncated
}

func applyTailLines(s string, maxLines int) (string, bool) {
	if maxLines <= 0 || s == "" {
		return s, false
	}
	end := len(s)
	if s[end-1] == '\n' {
		end--
	}
	lines := 1
	for i := end - 1; i >= 0; i-- {
		if s[i] == '\n' {
			if lines == maxLines {
				return s[i+1:], true
			}
			lines++
		}
	}
	return s, false
}

func replyJSON(w http.ResponseWriter, id json.RawMessage, payload any, fail bool) {
	w.Header().Set("Content-Type", "application/json")
	raw, err := json.Marshal(payload)
	if err != nil {
		raw = []byte(`{"error":"Unable to encode the tool response","error_kind":"encoding_error"}`)
		fail = true
	}
	// A connector can supply its own generic error_code when the structured
	// object is absent. Preserve the exact domain error and any receipt for
	// clients reading either representation.
	res := map[string]any{
		"content":           []any{map[string]any{"type": "text", "text": string(raw)}},
		"structuredContent": json.RawMessage(raw),
		"isError":           fail,
	}
	stampResult(res)
	respID := id
	if len(bytes.TrimSpace(respID)) == 0 {
		respID = json.RawMessage("null")
	}
	_ = json.NewEncoder(w).Encode(map[string]any{
		"jsonrpc": "2.0",
		"id":      respID,
		"result":  res,
	})
}

func writeJSONRPCError(w http.ResponseWriter, status int, id json.RawMessage, code int, msg string, data map[string]any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	respID := id
	if len(bytes.TrimSpace(respID)) == 0 {
		respID = json.RawMessage("null")
	}
	errObj := map[string]any{
		"code":    code,
		"message": msg,
	}
	if data != nil {
		errObj["data"] = data
	}
	_ = json.NewEncoder(w).Encode(map[string]any{
		"jsonrpc": "2.0",
		"id":      respID,
		"error":   errObj,
	})
}

func parseKernelStatusOutput(kernel, stdout, stderr string) normalizedKernelStatus {
	var rawStatus string
	var failureMessage string
	lines := strings.Split(strings.ReplaceAll(stdout, "\r\n", "\n"), "\n")
	for i, line := range lines {
		if rawStatus == "" {
			if idx := strings.Index(line, `has status "`); idx >= 0 {
				rest := line[idx+len(`has status "`):]
				if end := strings.LastIndex(rest, `"`); end >= 0 {
					rawStatus = rest[:end]
				}
			}
		}
		if failureMessage == "" && strings.HasPrefix(line, `Failure message: "`) {
			rest := strings.TrimPrefix(line, `Failure message: "`)
			if strings.HasSuffix(rest, `"`) && len(rest) >= 1 {
				failureMessage = rest[:len(rest)-1]
			} else {
				tail := strings.TrimRight(strings.Join(lines[i:], "\n"), "\n")
				tail = strings.TrimPrefix(tail, `Failure message: "`)
				if end := strings.LastIndex(tail, `"`); end >= 0 {
					failureMessage = tail[:end]
				} else {
					failureMessage = tail
				}
			}
		}
	}

	norm := strings.ToUpper(strings.TrimSpace(rawStatus))
	norm = strings.TrimPrefix(norm, "KERNELWORKERSTATUS.")

	res := normalizedKernelStatus{
		Kernel:              kernel,
		Source:              "kaggle_cli_kernels_status",
		RawStatus:           rawStatus,
		ApplicationStatus:   "unknown",
		ApplicationVerified: false,
		FailureMessage:      failureMessage,
		RawOutput:           stdout,
		Stderr:              stderr,
	}

	switch norm {
	case "QUEUED":
		res.SchedulerStatus = "QUEUED"
		res.SchedulerOutcome = "pending"
		res.Terminal = false
		res.Uncertainty = "Job is queued in Kaggle scheduler; remaining quota or submission does not guarantee accelerator allocation or start time."
	case "NEW_SCRIPT":
		res.SchedulerStatus = "NEW_SCRIPT"
		res.SchedulerOutcome = "pending"
		res.Terminal = false
		res.Uncertainty = "Kernel is in NEW_SCRIPT state and has not completed execution."
	case "RUNNING":
		res.SchedulerStatus = "RUNNING"
		res.SchedulerOutcome = "running"
		res.Terminal = false
		res.Uncertainty = "Job is running on a Kaggle worker; requested accelerator allocation and application progress must be verified via logs and outputs."
	case "COMPLETE":
		res.SchedulerStatus = "COMPLETE"
		res.SchedulerOutcome = "completed"
		res.Terminal = true
		res.Uncertainty = "Kaggle scheduler COMPLETE only indicates the worker process exited; it does not verify application success, caught exceptions, or accelerator computation. Inspect outputs and logs."
	case "ERROR":
		res.SchedulerStatus = "ERROR"
		res.SchedulerOutcome = "error"
		res.Terminal = true
		res.ApplicationStatus = "failed"
		res.Uncertainty = "Kaggle worker reported ERROR; inspect failure_message and logs to distinguish notebook exceptions from infrastructure failures."
	case "CANCEL_REQUESTED":
		res.SchedulerStatus = "CANCEL_REQUESTED"
		res.SchedulerOutcome = "cancelling"
		res.Terminal = false
		res.Uncertainty = "Cancellation was requested; worker release is not yet confirmed terminal."
	case "CANCEL_ACKNOWLEDGED":
		res.SchedulerStatus = "CANCEL_ACKNOWLEDGED"
		res.SchedulerOutcome = "cancelled"
		res.Terminal = true
		res.ApplicationStatus = "cancelled"
		res.Uncertainty = "Kaggle scheduler acknowledged cancellation; verify accelerator quota or outputs separately if needed."
	default:
		res.SchedulerStatus = "UNKNOWN"
		res.SchedulerOutcome = "unknown"
		res.Terminal = false
		res.Uncertainty = "Could not parse a recognized Kaggle scheduler status from CLI output; remote job state is unknown."
	}
	return res
}

func classifyCLIError(tool, kernel, source string, err error, timedOut bool, stdout, stderr, uncertainty string) localToolError {
	combined := stdout + "\n" + stderr + "\n" + err.Error()
	kind := "cli_failed"
	var exitCode *int
	var exitErr *exec.ExitError
	if errors.As(err, &exitErr) {
		code := exitErr.ExitCode()
		exitCode = &code
	}
	switch {
	case timedOut:
		kind = "cli_timeout"
	case errors.Is(err, exec.ErrNotFound) || os.IsNotExist(err):
		kind = "cli_not_found"
	case strings.Contains(combined, "401") || strings.Contains(combined, "403") || strings.Contains(combined, "Permission 'kernels.get' was denied") || strings.Contains(combined, "Unauthorized"):
		kind = "auth_or_permission"
	case strings.Contains(combined, "404") || strings.Contains(combined, "Not Found"):
		kind = "not_found"
	case strings.Contains(combined, "429") || strings.Contains(combined, "500") || strings.Contains(combined, "502") || strings.Contains(combined, "503") || strings.Contains(combined, "504"):
		kind = "upstream_http"
	}
	return localToolError{
		Tool:        tool,
		Kernel:      kernel,
		Source:      source,
		Error:       err.Error(),
		ErrorKind:   kind,
		TimedOut:    timedOut,
		ExitCode:    exitCode,
		Stdout:      stdout,
		Stderr:      stderr,
		Uncertainty: uncertainty,
	}
}

func (s *proxyServer) runCommandBounded(ctx context.Context, maxBytes int, args ...string) (stdout, stderr string, stdoutTotal, stdoutDropped int64, stdoutTruncated bool, err error) {
	bin := s.resolveKaggleBin()
	if python := os.Getenv("KAGGLE_PROXY_FOLLOW_PYTHON"); filepath.IsAbs(python) && len(args) == 4 && args[0] == "kernels" && args[1] == "logs" && args[2] == "-f" {
		bin = python
		args = append([]string{"-I", "-c", followLogsScript}, args...)
	}
	cmd := exec.CommandContext(ctx, bin, args...)
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	cmd.Cancel = func() error {
		if cmd.Process != nil {
			return syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL)
		}
		return nil
	}
	cmd.WaitDelay = 2 * time.Second
	outBuf := newTailBuffer(maxBytes)
	errBuf := newTailBuffer(defaultMaxLogBytes)
	cmd.Stdout = outBuf
	cmd.Stderr = errBuf
	err = cmd.Run()
	stdout, stdoutTotal, stdoutDropped, stdoutTruncated = outBuf.snapshot()
	stderr, _, _, _ = errBuf.snapshot()
	return stdout, stderr, stdoutTotal, stdoutDropped, stdoutTruncated, err
}

func (s *proxyServer) runLocal(ctx context.Context, w http.ResponseWriter, m message) {
	switch m.Params.Name {
	case "local_experiment_guide":
		experimentGuide(w, m)
	case "local_model_catalog":
		s.modelCatalog(ctx, w, m)
	case "local_kernel_result":
		s.kernelResult(ctx, w, m)
	case "local_dataset_create":
		s.datasetCreate(ctx, w, m)
	case "local_dataset_lookup":
		s.datasetLookup(w, m)
	case "local_batch_submit":
		s.batchSubmit(ctx, w, m)
	case "local_batch_lookup":
		s.batchLookup(ctx, w, m)
	case "local_sessions_list":
		s.listSessions(w, m)
	case "local_session_recover":
		s.recoverSession(ctx, w, m)
	case "local_session_register":
		s.registerSession(w, m)
	case "local_kernel_logs":
		s.runLocalLogs(ctx, w, m)
	case "local_kernel_status":
		s.runLocalStatus(ctx, w, m)
	case "local_kernel_metadata":
		s.runLocalMetadata(w, m)
	case "local_kernel_delete":
		s.runLocalDelete(w, m)
	default:
		replyJSON(w, m.ID, localToolError{
			Tool:        m.Params.Name,
			Source:      "local_proxy",
			Error:       "Unknown local tool",
			ErrorKind:   "unknown_tool",
			Uncertainty: "No local execution was performed.",
		}, true)
	}
}

func (s *proxyServer) runLocalMetadata(w http.ResponseWriter, m message) {
	var a struct {
		Kernel string `json:"kernel"`
	}
	d := json.NewDecoder(bytes.NewReader(m.Params.Arguments))
	d.DisallowUnknownFields()
	if err := d.Decode(&a); err != nil || !kernelRef.MatchString(a.Kernel) {
		replyJSON(w, m.ID, localToolError{Tool: "local_kernel_metadata", Source: "local_proxy_validation", Error: "Invalid kernel reference", ErrorKind: "invalid_argument", Uncertainty: "No CLI command was executed."}, true)
		return
	}
	dir, err := os.MkdirTemp("", "kaggle-metadata-*")
	if err != nil {
		replyJSON(w, m.ID, localToolError{Tool: "local_kernel_metadata", Kernel: a.Kernel, Source: "local_proxy", Error: "Unable to create temporary directory", ErrorKind: "local_error"}, true)
		return
	}
	defer os.RemoveAll(dir)
	ctx, cancel := context.WithTimeout(context.Background(), s.cliTimeout)
	defer cancel()
	_, stderr, _, _, _, err := s.runCommandBounded(ctx, defaultMaxLogBytes, "kernels", "pull", a.Kernel, "-p", dir, "-m")
	if err != nil {
		replyJSON(w, m.ID, localToolError{Tool: "local_kernel_metadata", Kernel: a.Kernel, Source: "kaggle_cli_kernels_pull", Error: "Metadata retrieval failed", ErrorKind: "cli_error", Uncertainty: "No notebook input verification was performed.", Stderr: stderr}, true)
		return
	}
	data, err := os.ReadFile(filepath.Join(dir, "kernel-metadata.json"))
	if err != nil || len(data) > 1<<20 {
		replyJSON(w, m.ID, localToolError{Tool: "local_kernel_metadata", Kernel: a.Kernel, Source: "kaggle_cli_kernels_pull", Error: "Metadata missing or too large", ErrorKind: "invalid_response"}, true)
		return
	}
	var metadata map[string]any
	if json.Unmarshal(data, &metadata) != nil {
		replyJSON(w, m.ID, localToolError{Tool: "local_kernel_metadata", Kernel: a.Kernel, Source: "kaggle_cli_kernels_pull", Error: "Metadata is not valid JSON", ErrorKind: "invalid_response"}, true)
		return
	}
	result := map[string]any{"kernel": a.Kernel, "source": "kaggle_cli_kernels_pull", "uncertainty": "CLI metadata may omit input versions; verify mounted artifact hashes and runtime devices separately."}
	for _, key := range []string{"id", "id_no", "title", "kernel_type", "language", "is_private", "enable_gpu", "enable_tpu", "enable_internet", "machine_shape", "kernel_sources", "dataset_sources", "competition_sources", "model_sources", "docker_image"} {
		if value, ok := metadata[key]; ok {
			result[key] = value
		}
	}
	replyJSON(w, m.ID, result, false)
}

func (s *proxyServer) runLocalLogs(parent context.Context, w http.ResponseWriter, m message) {
	var a struct {
		Kernel          string `json:"kernel"`
		Mode            string `json:"mode"`
		SnapshotSeconds *int   `json:"snapshot_seconds"`
		MaxBytes        *int   `json:"max_bytes"`
		TailLines       *int   `json:"tail_lines"`
	}
	d := json.NewDecoder(bytes.NewReader(m.Params.Arguments))
	d.DisallowUnknownFields()
	if err := d.Decode(&a); err != nil || !kernelRef.MatchString(a.Kernel) {
		replyJSON(w, m.ID, localToolError{
			Tool:        "local_kernel_logs",
			Kernel:      a.Kernel,
			Source:      "local_proxy_validation",
			Error:       "Invalid arguments; expected owner/notebook[/version]",
			ErrorKind:   "invalid_argument",
			Uncertainty: "No CLI command was executed.",
		}, true)
		return
	}
	mode := a.Mode
	if mode == "" {
		mode = "follow"
	}
	if mode != "follow" && mode != "persisted" {
		replyJSON(w, m.ID, localToolError{
			Tool:        "local_kernel_logs",
			Kernel:      a.Kernel,
			Source:      "local_proxy_validation",
			Error:       "Invalid mode; expected follow or persisted",
			ErrorKind:   "invalid_argument",
			Uncertainty: "No CLI command was executed.",
		}, true)
		return
	}
	snapshotDuration := s.defaultLogTimeout
	snapshotSec := int(snapshotDuration / time.Second)
	if snapshotSec <= 0 {
		snapshotSec = defaultLogSeconds
	}
	if a.SnapshotSeconds != nil {
		if *a.SnapshotSeconds < minLogSeconds || *a.SnapshotSeconds > maxLogSeconds {
			replyJSON(w, m.ID, localToolError{
				Tool:        "local_kernel_logs",
				Kernel:      a.Kernel,
				Source:      "local_proxy_validation",
				Error:       fmt.Sprintf("snapshot_seconds must be between %d and %d", minLogSeconds, maxLogSeconds),
				ErrorKind:   "invalid_argument",
				Uncertainty: "No CLI command was executed.",
			}, true)
			return
		}
		snapshotSec = *a.SnapshotSeconds
		snapshotDuration = time.Duration(snapshotSec) * time.Second
	}
	maxBytes := s.defaultMaxBytes
	if maxBytes <= 0 {
		maxBytes = defaultMaxLogBytes
	}
	if a.MaxBytes != nil {
		if *a.MaxBytes < minMaxLogBytes || *a.MaxBytes > maxMaxLogBytes {
			replyJSON(w, m.ID, localToolError{
				Tool:        "local_kernel_logs",
				Kernel:      a.Kernel,
				Source:      "local_proxy_validation",
				Error:       fmt.Sprintf("max_bytes must be between %d and %d", minMaxLogBytes, maxMaxLogBytes),
				ErrorKind:   "invalid_argument",
				Uncertainty: "No CLI command was executed.",
			}, true)
			return
		}
		maxBytes = *a.MaxBytes
	}
	if a.TailLines != nil && (*a.TailLines < 1 || *a.TailLines > maxTailLines) {
		replyJSON(w, m.ID, localToolError{
			Tool:        "local_kernel_logs",
			Kernel:      a.Kernel,
			Source:      "local_proxy_validation",
			Error:       fmt.Sprintf("tail_lines must be between 1 and %d", maxTailLines),
			ErrorKind:   "invalid_argument",
			Uncertainty: "No CLI command was executed.",
		}, true)
		return
	}

	args := []string{"kernels", "logs"}
	source := "kaggle_cli_logs_persisted"
	timeout := s.cliTimeout
	if mode == "follow" {
		args = append(args, "-f")
		source = "kaggle_cli_logs_follow"
		timeout = snapshotDuration
	}
	args = append(args, a.Kernel)

	ctx, cancel := context.WithTimeout(parent, timeout)
	defer cancel()
	stdout, stderr, totalBytes, droppedBytes, bufTruncated, err := s.runCommandBounded(ctx, maxBytes, args...)
	timedOut := errors.Is(ctx.Err(), context.DeadlineExceeded)
	if err != nil && !timedOut {
		replyJSON(w, m.ID, classifyCLIError(
			"local_kernel_logs",
			a.Kernel,
			source,
			err,
			false,
			stdout,
			stderr,
			"Log retrieval failed; this does not establish whether the Kaggle job succeeded, failed, or is still running.",
		), true)
		return
	}

	logs := stdout
	linesDropped := false
	if a.TailLines != nil {
		var trimmed string
		trimmed, linesDropped = applyTailLines(logs, *a.TailLines)
		droppedBytes += int64(len(logs) - len(trimmed))
		logs = trimmed
	}
	truncated := bufTruncated || linesDropped
	// Kaggle CLI 2.2.5 prints a newline even when the saved log is absent.
	// Preserve the original log and byte counts, but report no usable text.
	content := strings.TrimSpace(logs)
	empty := content == "" || cliUpdateNotice.MatchString(content)
	streamDisconnected := strings.Contains(stderr, "giving up") || strings.Contains(stderr, "Log stream connection failed")
	incomplete := timedOut || truncated || empty || streamDisconnected

	var reasons []string
	if timedOut {
		reasons = append(reasons, fmt.Sprintf("snapshot window (%ds) elapsed while streaming live logs; the Kaggle job may still be running and additional logs may follow", snapshotSec))
	}
	if truncated {
		reasons = append(reasons, fmt.Sprintf("output truncated to latest %d bytes (%d prefix bytes omitted)", len(logs), droppedBytes))
	}
	if empty {
		reasons = append(reasons, "no notebook text was found beyond whitespace or a CLI update notice. Check scheduler status separately")
	}
	if streamDisconnected {
		reasons = append(reasons, "Kaggle CLI log stream disconnected after retry failures before end-of-log")
	}
	uncertainty := "Bounded log snapshot reached stream/command end within limits; logs alone do not prove application or accelerator success unless explicitly verified."
	if len(reasons) > 0 {
		uncertainty = "Incomplete log snapshot: " + strings.Join(reasons, "; ") + "."
	}

	res := logSnapshotResult{
		Kernel:             a.Kernel,
		Source:             source,
		Mode:               mode,
		TimedOut:           timedOut,
		Incomplete:         incomplete,
		Empty:              empty,
		Truncated:          truncated,
		TruncationStrategy: "tail",
		MaxBytes:           maxBytes,
		TailLines:          a.TailLines,
		TotalStdoutBytes:   totalBytes,
		ReturnedBytes:      len(logs),
		DroppedPrefixBytes: droppedBytes,
		StreamDisconnected: streamDisconnected,
		Logs:               logs,
		Stderr:             stderr,
		Uncertainty:        uncertainty,
	}
	if mode == "follow" {
		res.SnapshotSeconds = snapshotSec
	}
	replyJSON(w, m.ID, res, false)
}

func (s *proxyServer) runLocalStatus(ctx context.Context, w http.ResponseWriter, m message) {
	var a struct {
		Kernel string `json:"kernel"`
	}
	d := json.NewDecoder(bytes.NewReader(m.Params.Arguments))
	d.DisallowUnknownFields()
	if err := d.Decode(&a); err != nil || !kernelRef.MatchString(a.Kernel) {
		replyJSON(w, m.ID, localToolError{
			Tool:        "local_kernel_status",
			Kernel:      a.Kernel,
			Source:      "local_proxy_validation",
			Error:       "Invalid kernel reference; expected owner/notebook[/version]",
			ErrorKind:   "invalid_argument",
			Uncertainty: "No CLI command was executed.",
		}, true)
		return
	}
	status, failure := s.kernelStatus(ctx, a.Kernel)
	if failure != nil {
		replyJSON(w, m.ID, failure, true)
		return
	}
	replyJSON(w, m.ID, status, false)
}

func (s *proxyServer) kernelStatus(ctx context.Context, kernel string) (normalizedKernelStatus, *localToolError) {
	ctx, cancel := context.WithTimeout(ctx, s.cliTimeout)
	defer cancel()
	stdout, stderr, _, _, _, err := s.runCommandBounded(ctx, defaultMaxLogBytes, "kernels", "status", kernel)
	timedOut := errors.Is(ctx.Err(), context.DeadlineExceeded)
	if err != nil {
		failure := classifyCLIError(
			"local_kernel_status",
			kernel,
			"kaggle_cli_kernels_status",
			err,
			timedOut,
			stdout,
			stderr,
			"Status query failed or timed out; remote Kaggle job state is unknown. Do not assume failure or auto-retry non-idempotent job submissions.",
		)
		return normalizedKernelStatus{}, &failure
	}
	return parseKernelStatusOutput(kernel, stdout, stderr), nil
}

func (s *proxyServer) runLocalDelete(w http.ResponseWriter, m message) {
	var a struct {
		Kernel string `json:"kernel"`
	}
	d := json.NewDecoder(bytes.NewReader(m.Params.Arguments))
	d.DisallowUnknownFields()
	if err := d.Decode(&a); err != nil || !kernelRef.MatchString(a.Kernel) {
		replyJSON(w, m.ID, localToolError{
			Tool:        "local_kernel_delete",
			Kernel:      a.Kernel,
			Source:      "local_proxy_validation",
			Error:       "Invalid kernel reference; expected owner/notebook",
			ErrorKind:   "invalid_argument",
			Uncertainty: "No deletion was performed.",
		}, true)
		return
	}
	if strings.Count(a.Kernel, "/") != 1 {
		replyJSON(w, m.ID, localToolError{
			Tool:        "local_kernel_delete",
			Kernel:      a.Kernel,
			Source:      "local_proxy_validation",
			Error:       "Kaggle CLI does not support deleting individual kernel versions; pass owner/notebook to permanently delete the entire notebook, or use cancel_notebook_session with a kernelSessionId to cancel a running session",
			ErrorKind:   "invalid_argument",
			Uncertainty: "No deletion or cancellation was performed.",
		}, true)
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), s.cliTimeout)
	defer cancel()
	stdout, stderr, _, _, _, err := s.runCommandBounded(ctx, defaultMaxLogBytes, "kernels", "delete", a.Kernel, "--yes")
	timedOut := errors.Is(ctx.Err(), context.DeadlineExceeded)
	if err != nil {
		replyJSON(w, m.ID, classifyCLIError(
			"local_kernel_delete",
			a.Kernel,
			"kaggle_cli_kernels_delete",
			err,
			timedOut,
			stdout,
			stderr,
			"Deletion command failed or timed out; notebook deletion state is unknown. Do not auto-retry without checking local_kernel_status or get_notebook_info.",
		), true)
		return
	}
	replyJSON(w, m.ID, deleteKernelResult{
		Kernel:           a.Kernel,
		Action:           "delete_kernel",
		Scope:            "entire_notebook",
		Deleted:          true,
		CancelledSession: false,
		Source:           "kaggle_cli_kernels_delete",
		RawOutput:        stdout,
		Stderr:           stderr,
		Note:             "Permanent notebook deletion completed. This removes the entire notebook resource and is distinct from cancel_notebook_session (which cancels a running session by kernelSessionId).",
	}, false)
}

func extractSSEPayloads(data []byte) [][]byte {
	normalized := strings.ReplaceAll(string(data), "\r\n", "\n")
	blocks := strings.Split(normalized, "\n\n")
	var payloads [][]byte
	for _, block := range blocks {
		var dataLines []string
		for _, line := range strings.Split(block, "\n") {
			if strings.HasPrefix(line, "data:") {
				val := strings.TrimPrefix(line, "data:")
				val = strings.TrimPrefix(val, " ")
				dataLines = append(dataLines, val)
			}
		}
		if len(dataLines) > 0 {
			joined := strings.TrimSpace(strings.Join(dataLines, "\n"))
			if joined != "" {
				payloads = append(payloads, []byte(joined))
			}
		}
	}
	return payloads
}

func extractJSONRPCPayload(contentType string, data []byte) ([]byte, bool) {
	isResponse := func(p []byte) (hasJSONRPC bool, hasOutcome bool) {
		var probe map[string]any
		if json.Unmarshal(p, &probe) != nil {
			return false, false
		}
		_, hasJSONRPC = probe["jsonrpc"]
		_, hasResult := probe["result"]
		_, hasError := probe["error"]
		return hasJSONRPC, hasResult || hasError
	}
	if strings.Contains(strings.ToLower(contentType), "text/event-stream") {
		var fallback []byte
		for _, p := range extractSSEPayloads(data) {
			hasJSONRPC, hasOutcome := isResponse(p)
			if hasOutcome {
				return p, true
			}
			if hasJSONRPC && fallback == nil {
				fallback = p
			}
		}
		if fallback != nil {
			return fallback, true
		}
		return nil, false
	}
	trimmed := bytes.TrimSpace(data)
	if len(trimmed) == 0 {
		return nil, false
	}
	hasJSONRPC, hasOutcome := isResponse(trimmed)
	if hasOutcome || hasJSONRPC {
		return trimmed, true
	}
	return nil, false
}

func (s *proxyServer) handler(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "POST required", http.StatusMethodNotAllowed)
		return
	}
	b, err := io.ReadAll(io.LimitReader(r.Body, maxRequestBodyBytes))
	if err != nil || len(b) >= maxRequestBodyBytes {
		http.Error(w, "request too large", http.StatusRequestEntityTooLarge)
		return
	}
	var m message
	if json.Unmarshal(b, &m) != nil {
		http.Error(w, "invalid JSON", http.StatusBadRequest)
		return
	}
	if serveSkill(w, m, b) {
		return
	}
	if m.Method == "tools/call" && strings.HasPrefix(m.Params.Name, "local_") {
		s.runLocal(r.Context(), w, m)
		return
	}
	if m.Method == "tools/call" && m.Params.Name == "save_notebook" && s.checkSaveModels(r.Context(), w, m) {
		return
	}
	tokenBytes, err := os.ReadFile(s.resolveTokenPath())
	token := strings.TrimSpace(string(tokenBytes))
	if err != nil || token == "" {
		writeJSONRPCError(w, http.StatusServiceUnavailable, m.ID, -32001, "Kaggle token unavailable", map[string]any{
			"source":      "local_proxy",
			"uncertainty": "Local Kaggle access token could not be read; upstream MCP was not contacted.",
		})
		return
	}
	sendCtx := r.Context()
	if sendCtx.Err() != nil {
		return
	}
	var recordID string
	if m.Method == "tools/call" && m.Params.Name == "create_notebook_session" {
		recordID, err = s.beginSession(m)
		if err != nil {
			writeJSONRPCError(w, http.StatusServiceUnavailable, m.ID, -32001, "cannot persist session intent", map[string]any{"source": "local_proxy", "uncertainty": "Kaggle was not contacted; session was not created."})
			return
		}
	}
	if recordID != "" || (m.Method == "tools/call" && m.Params.Name == "cancel_notebook_session") {
		// Keep a single dispatched create/cancel alive long enough to record
		// the reply after a client disconnect. Never retry the mutation.
		if sendCtx.Err() != nil {
			return
		}
		var cancel context.CancelFunc
		sendCtx, cancel = context.WithTimeout(context.WithoutCancel(sendCtx), defaultHTTPTimeout)
		defer cancel()
	}
	req, err := s.upstreamRequest(sendCtx, b, token, m.Params.Name)
	if err != nil {
		writeJSONRPCError(w, http.StatusInternalServerError, m.ID, -32603, "failed to construct upstream request", map[string]any{
			"source":      "local_proxy",
			"uncertainty": "Upstream MCP was not contacted.",
		})
		return
	}
	for _, name := range []string{"MCP-Protocol-Version", "Mcp-Method"} {
		if value := r.Header.Get(name); value != "" {
			req.Header.Set(name, value)
		}
	}
	resp, err := s.httpClient.Do(req)
	if err != nil {
		status := http.StatusBadGateway
		timedOut := errors.Is(err, context.DeadlineExceeded)
		var netErr net.Error
		if errors.As(err, &netErr) && netErr.Timeout() {
			timedOut = true
		}
		if timedOut && r.Context().Err() == nil {
			status = http.StatusGatewayTimeout
		}
		writeJSONRPCError(w, status, m.ID, -32002, "upstream unavailable", map[string]any{
			"source":      "upstream_kaggle_mcp",
			"timed_out":   timedOut,
			"uncertainty": "Upstream request failed or timed out before a complete response; remote state is uncertain for non-idempotent operations. Verify status before retrying.",
		})
		return
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(io.LimitReader(resp.Body, maxResponseBodyBytes))
	if err != nil || len(data) >= maxResponseBodyBytes {
		writeJSONRPCError(w, http.StatusBadGateway, m.ID, -32002, "upstream response unreadable or too large", map[string]any{
			"source":      "upstream_kaggle_mcp",
			"uncertainty": "Upstream response was truncated or failed during read; remote state is uncertain.",
		})
		return
	}
	if m.Method == "tools/call" && handleModelRead(w, m, data, resp.Header.Get("Content-Type"), resp.StatusCode) {
		return
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		if raw, ok := extractJSONRPCPayload(resp.Header.Get("Content-Type"), data); ok {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(resp.StatusCode)
			_, _ = w.Write(raw)
			return
		}
		writeJSONRPCError(w, resp.StatusCode, m.ID, -32002, fmt.Sprintf("upstream returned HTTP %d", resp.StatusCode), map[string]any{
			"source":               "upstream_kaggle_mcp",
			"upstream_http_status": resp.StatusCode,
			"uncertainty":          "Upstream returned a non-2xx non-JSON-RPC HTTP response; verify job/session state before retrying non-idempotent operations.",
		})
		return
	}
	if recordID != "" {
		if err := s.finishSession(recordID, data, resp.Header.Get("Content-Type")); err != nil {
			log.Printf("session record update failed for %s", recordID)
			details := map[string]any{"record_id": recordID, "uncertainty": "Do not retry creation without checking Kaggle. Original operation response was not durably recorded."}
			if obj := contentObject(data, resp.Header.Get("Content-Type")); obj != nil {
				if op, ok := obj["name"].(string); ok && operationName.MatchString(op) {
					details["operation"] = op
				}
				if meta, ok := obj["metadata"].(map[string]any); ok {
					if id := stringID(meta["kernelSessionId"]); sessionNumber.MatchString(id) {
						details["session_id"] = id
					}
				}
			}
			writeJSONRPCError(w, http.StatusBadGateway, m.ID, -32002, "session may have been created but could not be recorded", details)
			return
		}
	}
	if m.Method == "tools/call" && m.Params.Name == "cancel_notebook_session" {
		if obj := contentObject(data, resp.Header.Get("Content-Type")); obj != nil && obj["error"] == nil {
			if err := s.noteCancellation(m); err != nil {
				log.Printf("session cancellation observation could not be persisted")
			}
		}
	}
	if m.Method == "tools/call" && m.Params.Name == "get_notebook_session_status" {
		if s.emptyStatusFallback(r.Context(), w, m, data, resp.Header.Get("Content-Type")) {
			return
		}
	}
	if m.Method == "tools/call" && m.Params.Name == "save_notebook" {
		if changed, ok := markSaveErrors(data, resp.Header.Get("Content-Type")); ok {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write(changed)
			return
		}
		if changed, ok := s.verifySavedModels(m, data, resp.Header.Get("Content-Type")); ok {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write(changed)
			return
		}
	}
	if m.Method == "initialize" || m.Method == "server/discover" {
		if changed, ok := identifyProxy(data, resp.Header.Get("Content-Type")); ok {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write(changed)
			return
		}
	}
	if m.Method == "resources/list" {
		var request struct {
			Params struct {
				Cursor string `json:"cursor"`
			} `json:"params"`
		}
		if json.Unmarshal(b, &request) == nil && request.Params.Cursor == "" {
			if changed, ok := addSkillResources(data, resp.Header.Get("Content-Type")); ok {
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write(changed)
				return
			}
		}
	}
	if m.Method == "tools/list" {
		raw, ok := extractJSONRPCPayload(resp.Header.Get("Content-Type"), data)
		if !ok {
			writeJSONRPCError(w, http.StatusBadGateway, m.ID, -32002, "invalid upstream tools/list response", map[string]any{
				"source":      "upstream_kaggle_mcp",
				"uncertainty": "Upstream returned HTTP 200 for tools/list without a valid JSON-RPC payload.",
			})
			return
		}
		var obj map[string]any
		if decodeNumbers(raw, &obj) == nil {
			if result, ok := obj["result"].(map[string]any); ok {
				if list, ok := result["tools"].([]any); ok {
					addBridgeGuidance(list)
					for _, t := range additions {
						list = append(list, t)
					}
					result["tools"] = list
					if result["resultType"] == "complete" {
						stampResult(result)
					}
					w.Header().Set("Content-Type", "application/json")
					_ = json.NewEncoder(w).Encode(obj)
					return
				}
			}
			if _, hasErr := obj["error"]; hasErr {
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write(raw)
				return
			}
		}
		writeJSONRPCError(w, http.StatusBadGateway, m.ID, -32002, "unexpected upstream tools/list schema", map[string]any{
			"source":      "upstream_kaggle_mcp",
			"uncertainty": "Upstream tools/list response did not contain result.tools or error.",
		})
		return
	}
	if m.Method == "tools/call" && len(bytes.TrimSpace(data)) == 0 {
		writeJSONRPCError(w, http.StatusBadGateway, m.ID, -32002, "empty upstream tools/call response", map[string]any{
			"source":      "upstream_kaggle_mcp",
			"uncertainty": "Upstream returned HTTP 200 with an empty body; note this differs from a valid `{}` JSON result inside a JSON-RPC payload.",
		})
		return
	}
	if ct := resp.Header.Get("Content-Type"); ct != "" {
		w.Header().Set("Content-Type", ct)
	}
	w.WriteHeader(resp.StatusCode)
	_, _ = w.Write(data)
}

func handler(w http.ResponseWriter, r *http.Request) {
	defaultServer.handler(w, r)
}

func main() {
	if len(os.Args) > 1 && os.Args[1] == "--version" {
		fmt.Println(version)
		return
	}
	addr := os.Getenv("KAGGLE_PROXY_ADDR")
	if addr == "" {
		addr = "127.0.0.1:8791"
	}
	if !strings.HasPrefix(addr, "127.0.0.1:") {
		log.Fatal("only 127.0.0.1 is supported")
	}
	mux := http.NewServeMux()
	mux.HandleFunc("/mcp", withBufferedJSON(handler))
	mux.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) { fmt.Fprintf(w, "kaggle-mcp-proxy %s\n", version) })
	log.Printf("kaggle-mcp-proxy %s listening on %s", version, addr)
	s := &http.Server{Addr: addr, Handler: mux, ReadHeaderTimeout: 5 * time.Second}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	listener, err := net.Listen("tcp", addr)
	if err != nil {
		log.Fatal(err)
	}
	if err := serve(ctx, s, listener); err != nil {
		log.Fatal(err)
	}
}

// Allow accepted submissions to finish recording receipts during a normal
// service restart. A hard kill still leaves the durable intent for lookup.
func serve(ctx context.Context, s *http.Server, listener net.Listener) error {
	stopped := make(chan error, 1)
	go func() { stopped <- s.Serve(listener) }()
	select {
	case err := <-stopped:
		return err
	case <-ctx.Done():
		drain, cancel := context.WithTimeout(context.Background(), defaultHTTPTimeout+5*time.Second)
		defer cancel()
		return s.Shutdown(drain)
	}
}

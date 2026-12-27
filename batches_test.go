package main

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func batchExample() batchArgs {
	return batchArgs{
		Owner: "owner", RunID: "agent-20261220-a", Shape: "NvidiaTeslaT4", Timeout: 180,
		Code:        "print('hello-secret-marker')\n",
		batchInputs: batchInputs{Models: []string{"google/example/transformers/test/1"}, Datasets: []string{"a/b"}, Kernels: []string{"a/c/2"}},
	}
}

// Exercise the real read-before-save sequence in the submission/recovery
// tests. Keep the dispatch counters and disconnect injection on writes only.
func batchProxyForTest(t *testing.T, save mockTransport) *proxyServer {
	t.Helper()
	return proxyForTest(t, func(r *http.Request) (*http.Response, error) {
		if r.Header.Get("Mcp-Name") == modelFileTool {
			name, req := decodeInternalCall(t, r)
			if name != modelFileTool || req["ownerSlug"] != "google" || req["modelSlug"] != "example" || req["framework"] != "Transformers" ||
				req["instanceSlug"] != "test" || req["versionNumber"] != float64(1) || req["pageSize"] != float64(1) {
				t.Errorf("bad model check: %v", req)
			}
			return fakeToolResponse(map[string]any{"files": []any{map[string]any{"name": "config.json"}}}), nil
		}
		return save(r)
	})
}

func readReceipt(t *testing.T, env mcpCallEnvelope) batchRecord {
	t.Helper()
	var res struct {
		Receipt batchRecord `json:"receipt"`
	}
	if env.Result == nil || json.Unmarshal([]byte(env.Result.Content[0].Text), &res) != nil || res.Receipt.RunID == "" {
		t.Fatalf("receipt missing: %+v", env)
	}
	return res.Receipt
}

func freshProxy(s *proxyServer) *proxyServer {
	n := newDefaultServer()
	n.tokenPath = s.tokenPath
	n.statePath = s.statePath
	n.httpClient = s.httpClient
	n.kaggleBin = s.kaggleBin
	return n
}

func checkSave(t *testing.T, r *http.Request, a batchArgs) string {
	t.Helper()
	name, p := decodeInternalCall(t, r)
	ref, _ := p["slugNullable"].(string)
	if name != "save_notebook" || !strings.HasPrefix(ref, a.Owner+"/mcp-") || p["newTitleNullable"] != strings.ReplaceAll(strings.TrimPrefix(ref, a.Owner+"/"), "-", " ") || p["kernelExecutionTypeNullable"] != "SaveAndRunAll" || p["isPrivateNullable"] != true || p["enableInternetNullable"] != false || p["sessionTimeoutSecondsNullable"] != float64(a.Timeout) || p["textNullable"] != a.Code || p["machineShapeNullable"] != a.Shape || p["enableGpuNullable"] != true || p["enableTpuNullable"] != false {
		t.Errorf("unexpected save: %v", p)
	}
	for _, field := range []string{"modelDataSources", "datasetDataSources", "kernelDataSources"} {
		if items, ok := p[field].([]any); !ok || len(items) != 1 {
			t.Errorf("missing %s", field)
		}
	}
	return ref
}

func TestBatchIntentConflictAndRestart(t *testing.T) {
	a := batchExample()
	var sends atomic.Int32
	var ledger string
	s := batchProxyForTest(t, func(r *http.Request) (*http.Response, error) {
		sends.Add(1)
		ref := checkSave(t, r, a)
		raw, err := os.ReadFile(ledger)
		if err != nil || !strings.Contains(string(raw), "outcome_unknown") || !strings.Contains(string(raw), ref) {
			t.Error("intent not on disk before dispatch")
		}
		return fakeToolResponse(map[string]any{"ref": "/code/" + ref, "version_number": 1}), nil
	})
	dir := filepath.Dir(s.ledgerPath())
	ledger = filepath.Join(dir, "batches.json")
	body := mcpBody("local_batch_submit", a)
	_, env := callMCP(t, s, body)
	rec := readReceipt(t, env)
	if env.Result.IsError || rec.State != "submitted" || rec.Version != 1 || rec.SourceHash != digest([]byte(a.Code)) || rec.InputHash != a.batchInputs.hash() {
		t.Fatalf("bad receipt %+v", rec)
	}
	for path, mode := range map[string]os.FileMode{dir: 0700, ledger: 0600, ledger + ".lock": 0600} {
		info, err := os.Stat(path)
		if err != nil || info.Mode().Perm() != mode {
			t.Errorf("bad mode %s: %v", path, err)
		}
	}
	raw, _ := os.ReadFile(ledger)
	for _, v := range []string{"hello-secret-marker", "test-kaggle-token", "google/example", "https://"} {
		if strings.Contains(string(raw), v) {
			t.Fatalf("payload in ledger: %s", raw)
		}
	}
	// Discard the original response. Reopen without any in-memory cache.
	s = freshProxy(s)
	_, lookup := callMCP(t, s, mcpBody("local_batch_lookup", map[string]any{"run_id": a.RunID, "refresh": false}))
	requireGuideInReply(t, lookup)
	if readReceipt(t, lookup) != rec || strings.Contains(lookup.Result.Content[0].Text, "observation") {
		t.Fatal("lost receipt")
	}
	_, again := callMCP(t, s, body)
	if again.Result.IsError || !strings.Contains(again.Result.Content[0].Text, `"replayed":true`) || readReceipt(t, again) != rec {
		t.Fatal("replay did not return original receipt")
	}
	for _, edit := range []func(*batchArgs){
		func(a *batchArgs) { a.Code += "print(2)" }, func(a *batchArgs) { a.Timeout++ }, func(a *batchArgs) { a.Shape = "TpuV5E8" },
		func(a *batchArgs) { a.Internet = true }, func(a *batchArgs) { a.Owner = "different" }, func(a *batchArgs) { a.Models = nil },
	} {
		different := a
		edit(&different)
		_, conflict := callMCP(t, s, mcpBody("local_batch_submit", different))
		if !conflict.Result.IsError || !strings.Contains(conflict.Result.Content[0].Text, "run_id_conflict") {
			t.Fatal("conflicting request was accepted")
		}
	}
	if sends.Load() != 1 {
		t.Fatalf("%d upstream requests", sends.Load())
	}
}

func TestConcurrentBatchSubmissionsAndDisconnect(t *testing.T) {
	a := batchExample()
	var calls atomic.Int32
	dispatched := make(chan struct{})
	release := make(chan struct{})
	s := batchProxyForTest(t, func(r *http.Request) (*http.Response, error) {
		if calls.Add(1) != 1 {
			return nil, errors.New("unexpected repeat")
		}
		ref := checkSave(t, r, a)
		close(dispatched)
		select {
		case <-release:
		case <-time.After(5 * time.Second):
			return nil, errors.New("test timeout")
		}
		if r.Context().Err() != nil {
			t.Error("disconnect discarded upstream receipt")
		}
		return fakeToolResponse(map[string]any{"ref": ref, "versionNumber": "1"}), nil
	})
	body := mcpBody("local_batch_submit", a)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	done := make(chan struct{})
	go func() {
		defer close(done)
		req := httptest.NewRequest("POST", "/mcp", strings.NewReader(body)).WithContext(ctx)
		s.handler(httptest.NewRecorder(), req)
	}()
	select {
	case <-dispatched:
	case <-time.After(3 * time.Second):
		t.Fatal("no dispatch")
	}
	cancel()
	var wg sync.WaitGroup
	for i := 0; i < 12; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			_, env := callMCP(t, freshProxy(s), body)
			if !env.Result.IsError || readReceipt(t, env).State != "outcome_unknown" {
				t.Error("duplicate claimed success during dispatch")
			}
		}()
	}
	wg.Wait()
	close(release)
	<-done
	_, env := callMCP(t, freshProxy(s), body)
	if env.Result.IsError || readReceipt(t, env).State != "submitted" || calls.Load() != 1 {
		t.Fatal("expected a single submitted run")
	}
}

func TestBatchFailuresBlockRepeat(t *testing.T) {
	a := batchExample()
	for _, scenario := range []string{"before_send", "lost_upstream_response", "upstream_http", "bad_id", "different_ref", "save_error", "rejected_inputs", "ledger_lost"} {
		t.Run(scenario, func(t *testing.T) {
			count := 0
			var ledger string
			s := batchProxyForTest(t, func(r *http.Request) (*http.Response, error) {
				count++
				ref := checkSave(t, r, a)
				obj := map[string]any{"ref": ref, "version_number": 1}
				switch scenario {
				case "lost_upstream_response":
					return nil, errors.New("sensitive URL")
				case "upstream_http":
					return fakeHTTP(502, "sensitive URL"), nil
				case "bad_id":
					return fakeHTTP(200, `{"jsonrpc":"2.0","id":"other","result":{}}`), nil
				case "different_ref":
					obj["ref"] = "another/notebook"
				case "save_error":
					obj["error"] = "sensitive URL"
				case "rejected_inputs":
					obj["invalid_dataset_sources"] = []string{"a/b"}
				case "ledger_lost":
					if err := os.WriteFile(ledger, []byte("corrupt"), 0600); err != nil {
						t.Fatal(err)
					}
				}
				return fakeToolResponse(obj), nil
			})
			ledger = filepath.Join(filepath.Dir(s.ledgerPath()), "batches.json")
			expect := 1
			if scenario == "before_send" {
				if _, created, err := s.beginBatch(a); err != nil || !created {
					t.Fatal("cannot write intent")
				}
				expect = 0
			}
			for i := 0; i < 2; i++ {
				w, env := callMCP(t, freshProxy(s), mcpBody("local_batch_submit", a))
				if !env.Result.IsError || strings.Contains(w.Body.String(), "sensitive URL") {
					t.Fatalf("unhandled %s: %s", scenario, w.Body.String())
				}
				if string(env.Result.StructuredContent) != env.Result.Content[0].Text {
					t.Fatalf("lost structured receipt for %s", scenario)
				}
				if scenario == "ledger_lost" {
					if i == 0 && !strings.Contains(w.Body.String(), "receipt_not_persisted") {
						t.Error("missing receipt warning")
					}
					continue
				}
				entry := readReceipt(t, env)
				if scenario == "save_error" || scenario == "rejected_inputs" {
					if entry.State != "save_error" || entry.Version != 1 {
						t.Errorf("lost version or error: %+v", entry)
					}
				} else if entry.State != "outcome_unknown" || entry.Version != 0 {
					t.Errorf("false success: %+v", entry)
				}
			}
			if count != expect {
				t.Fatalf("got %d submissions, wanted %d", count, expect)
			}
		})
	}
}

func TestBatchValidationAndCorruptState(t *testing.T) {
	s := proxyForTest(t, func(*http.Request) (*http.Response, error) {
		t.Error("unexpected submission")
		return nil, errors.New("attempted")
	})
	for _, edit := range []func(*batchArgs){
		func(a *batchArgs) { a.RunID = "bad/id" }, func(a *batchArgs) { a.Owner = "../other" }, func(a *batchArgs) { a.Code = " " },
		func(a *batchArgs) { a.Timeout = 0 }, func(a *batchArgs) { a.Shape = "Unknown" }, func(a *batchArgs) { a.Models = []string{"owner/m/tf/variant"} },
		func(a *batchArgs) { a.Datasets = []string{"bad"} }, func(a *batchArgs) { a.Kernels = []string{"a/b/0"} },
	} {
		a := batchExample()
		edit(&a)
		_, env := callMCP(t, s, mcpBody("local_batch_submit", a))
		if !env.Result.IsError || !strings.Contains(env.Result.Content[0].Text, "invalid_argument") {
			t.Fatal("invalid request accepted")
		}
	}
	_, env := callMCP(t, s, mcpBody("local_batch_lookup", map[string]string{"run_id": "missing-id"}))
	if !env.Result.IsError || !strings.Contains(env.Result.Content[0].Text, "run_id_not_found") {
		t.Error("missing lookup")
	}
	path := filepath.Join(filepath.Dir(s.ledgerPath()), "batches.json")
	for _, corrupt := range []string{"broken", `{"version":1}`, `{"version":2,"batches":{}}`, `{"version":1,"batches":{"test":{}}}`, `{"version":1,"batches":{},"batches":{}}`} {
		if err := os.WriteFile(path, []byte(corrupt), 0600); err != nil {
			t.Fatal(err)
		}
		_, env := callMCP(t, s, mcpBody("local_batch_submit", batchExample()))
		raw, err := os.ReadFile(path)
		if err != nil || string(raw) != corrupt || !env.Result.IsError {
			t.Error("corrupt ledger overwritten")
		}
	}
}

func TestStructuredToolFailures(t *testing.T) {
	s := proxyForTest(t, func(*http.Request) (*http.Response, error) {
		t.Fatal("unexpected network request")
		return nil, errors.New("unexpected")
	})
	for _, tc := range []struct {
		tool string
		args map[string]string
		kind string
	}{
		{"local_batch_lookup", map[string]string{"run_id": "missing-test"}, "run_id_not_found"},
		{"local_kernel_result", map[string]string{"kernel": "missing/version"}, "invalid_argument"},
		{"local_batch_submit", map[string]string{"run_id": "too"}, "invalid_argument"},
		{"local_kernel_status", map[string]string{"kernel": "invalid"}, "invalid_argument"},
	} {
		_, env := callMCP(t, s, mcpBody(tc.tool, tc.args))
		r := env.Result
		if r == nil || !r.IsError || len(r.Content) != 1 || string(r.StructuredContent) != r.Content[0].Text ||
			!strings.Contains(r.Content[0].Text, `"error_kind":"`+tc.kind+`"`) {
			t.Errorf("%s missing structured failure: %+v", tc.tool, r)
		}
	}
}

func TestBatchObserveUnknownOutcome(t *testing.T) {
	a := batchExample()
	var ref string
	variant := ""
	s := proxyForTest(t, func(r *http.Request) (*http.Response, error) {
		name, req := decodeInternalCall(t, r)
		if name != "get_notebook_info" || req["userName"] != a.Owner || req["kernelSlug"] != strings.TrimPrefix(ref, a.Owner+"/") || req["versionLabel"] != "v1" {
			t.Errorf("unexpected reconciliation request: %s %#v", name, req)
		}
		meta := map[string]any{"ref": ref, "current_version_number": 1, "language": "python", "kernel_type": "script", "is_private": true, "enable_internet": false, "machine_shape": a.Shape,
			"enable_gpu": true, "enable_tpu": false,
			"model_data_sources": []string{"google/example/Transformers/test/1"}, "kernel_data_sources": a.Kernels, "dataset_data_sources": a.Datasets}
		src := a.Code
		switch variant {
		case "different_code":
			src += " # changed"
		case "different_version":
			meta["current_version_number"] = 2
		case "private_missing":
			delete(meta, "is_private")
		case "device_changed":
			meta["machine_shape"] = "None"
		case "gpu_disabled":
			meta["enable_gpu"] = false
		case "tpu_flag_missing":
			delete(meta, "enable_tpu")
		case "inputs_changed":
			delete(meta, "model_data_sources")
		case "unversioned", "unversioned_and_changed":
			meta["kernel_data_sources"] = []string{"a/c"}
			if variant == "unversioned_and_changed" {
				delete(meta, "model_data_sources")
			}
		case "different_input_version":
			meta["kernel_data_sources"] = []string{"a/c/3"}
		case "unexpected_competition":
			meta["competition_data_sources"] = []string{"other"}
		case "unavailable":
			return nil, errors.New("private endpoint")
		}
		return fakeToolResponse(map[string]any{"metadata": meta, "blob": map[string]any{"source": src}}), nil
	})
	rec, _, err := s.beginBatch(a)
	if err != nil {
		t.Fatal(err)
	}
	ref = rec.Notebook
	bin := filepath.Join(t.TempDir(), "kaggle")
	s.kaggleBin = bin
	if err := os.WriteFile(bin, []byte("#!/bin/sh\ntest \"$*\" = \"kernels status "+ref+"/1\" || exit 2\necho 'nb has status \"KernelWorkerStatus.QUEUED\"'\n"), 0700); err != nil {
		t.Fatal(err)
	}
	for _, variant = range []string{"matching", "different_code", "different_version", "private_missing", "device_changed",
		"gpu_disabled", "tpu_flag_missing", "inputs_changed", "unversioned", "unversioned_and_changed",
		"different_input_version", "unexpected_competition", "unavailable"} {
		w, env := callMCP(t, freshProxy(s), mcpBody("local_batch_lookup", map[string]any{"run_id": rec.RunID, "include_result": true}))
		if readReceipt(t, env) != rec || strings.Contains(w.Body.String(), "hello-secret") || strings.Contains(w.Body.String(), "private endpoint") {
			t.Errorf("receipt changed or content exposed: %s", w.Body.String())
		}
		var data struct {
			Observation map[string]any
			Skipped     string `json:"result_skipped"`
		}
		if json.Unmarshal(env.Result.StructuredContent, &data) != nil || data.Observation["metadata_verified"] != (variant == "matching") {
			t.Fatalf("%s: %+v", variant, data)
		}
		wantSkip := "metadata_unverified"
		if variant == "matching" {
			wantSkip = "scheduler_not_complete"
		}
		if data.Skipped != wantSkip {
			t.Errorf("%s: unexpected result skip %s", variant, data.Skipped)
		}
		if strings.Contains(w.Body.String(), "local_kernel_status") != (variant == "matching") || data.Observation["seconds_since_acknowledgement"] != nil {
			t.Fatalf("unexpected next action or age for unknown save: %s", w.Body.String())
		}
		if strings.Contains(w.Body.String(), "cancellation_guidance") != (variant == "matching") {
			t.Fatalf("%s: cancellation guidance must require a verified version", variant)
		}
		if variant == "matching" && (data.Observation["scheduler_status"] != "QUEUED" || data.Observation["terminal"] != false) {
			t.Fatal("missing CLI status")
		}
		if (data.Observation["inputs_match_without_kernel_versions"] == true) != (variant == "unversioned") ||
			(data.Observation["kernel_sources_without_version"] != nil) != strings.HasPrefix(variant, "unversioned") {
			t.Errorf("%s: bad notebook input diagnosis %+v", variant, data)
		}
		if (variant == "gpu_disabled" || variant == "tpu_flag_missing") && data.Observation["accelerator_flags_match"] != false {
			t.Errorf("misleading accelerator flags: %+v", data)
		}
		if (variant == "different_code" || variant == "different_version" || variant == "unavailable") && data.Observation["scheduler_status"] != nil {
			t.Fatal("linked the wrong notebook")
		}
	}
}

func TestVersionlessDigestDoesNotChangeRequestedInputs(t *testing.T) {
	a := batchExample()
	a.Kernels = []string{"a/c/2", "a/d", "b/e/12"}
	before := a.batchInputs.hash()
	other := a
	other.Kernels = []string{"b/e", "a/c", "a/d"}
	if got := a.withoutKernelVersionsHash(); got != other.batchInputs.hash() || got == before ||
		a.batchInputs.hash() != before || other.withoutKernelVersionsHash() != "" {
		t.Fatal("diagnostic digest changed the inputs or dropped a notebook")
	}
}

func TestBatchShapeAndPrivacy(t *testing.T) {
	for _, shape := range batchShapes {
		a := batchExample()
		a.Shape = shape
		p := a.saveRequest("owner/new-test")
		if !a.valid() || p["isPrivateNullable"] != true || p["enableInternetNullable"] != false || p["enableGpuNullable"] != strings.HasPrefix(shape, "Nvidia") || p["enableTpuNullable"] != strings.HasPrefix(shape, "Tpu") {
			t.Fatal("incorrect device routing", shape)
		}
		if (shape == "None") != (p["machineShapeNullable"] == nil) {
			t.Fatal("incorrect CPU shape")
		}
	}
}

func TestBatchLookupResult(t *testing.T) {
	a := batchExample()
	var ref, body string
	var requests int
	s := proxyForTest(t, func(r *http.Request) (*http.Response, error) {
		if r.URL.Host == "www.kaggleusercontent.com" {
			return fakeHTTP(200, body), nil
		}
		name, req := decodeInternalCall(t, r)
		if name == "download_notebook_output" {
			requests++
			if req["versionNumber"] != float64(1) || req["filePath"] != "result.json" || req["ownerSlug"].(string)+"/"+req["kernelSlug"].(string) != ref {
				t.Errorf("wrong result request %v", req)
			}
			return fakeToolResponse(map[string]any{"url": "https://www.kaggleusercontent.com/private-link"}), nil
		}
		if name != "get_notebook_info" {
			t.Errorf("unexpected call %s", name)
		}
		return fakeToolResponse(map[string]any{"metadata": map[string]any{"ref": ref, "current_version_number": 1, "language": "python", "kernel_type": "script", "is_private": true, "enable_internet": false, "machine_shape": a.Shape, "enable_gpu": true, "enable_tpu": false, "model_data_sources": a.Models, "kernel_data_sources": a.Kernels, "dataset_data_sources": a.Datasets}, "blob": map[string]any{"source": a.Code}}), nil
	})
	rec, _, err := s.beginBatch(a)
	if err != nil {
		t.Fatal(err)
	}
	ref = rec.Notebook
	s.kaggleBin = filepath.Join(t.TempDir(), "kaggle")
	writeStatus := func(status string) {
		t.Helper()
		if err := os.WriteFile(s.kaggleBin, []byte("#!/bin/sh\ntest \"$*\" = \"kernels status "+ref+"/1\" || exit 2\necho 'nb has status \"KernelWorkerStatus."+status+"\"'\n"), 0700); err != nil {
			t.Fatal(err)
		}
	}
	args := map[string]any{"run_id": rec.RunID}
	for _, state := range []string{"QUEUED", "RUNNING"} {
		writeStatus(state)
		_, poll := callMCP(t, s, mcpBody("local_batch_lookup", map[string]any{"run_id": rec.RunID, "include_result": true}))
		var data struct {
			Next string
			Poll struct {
				Tool      string
				Arguments map[string]string
			} `json:"next_read"`
			Progress struct {
				Tool      string
				Arguments map[string]any
			} `json:"progress_read"`
			Stop    map[string]string `json:"cancellation_guidance"`
			Skipped string            `json:"result_skipped"`
		}
		if poll.Result == nil || poll.Result.IsError || json.Unmarshal(poll.Result.StructuredContent, &data) != nil ||
			data.Poll.Tool != "local_kernel_status" || data.Poll.Arguments["kernel"] != ref+"/1" ||
			data.Skipped != "scheduler_not_complete" || requests != 0 {
			t.Fatalf("unexpected %s reads: %+v", state, data)
		}
		if len(data.Stop) != 3 || data.Stop["kernel"] != ref+"/1" || data.Stop["notebook_url"] != "https://www.kaggle.com/code/"+ref {
			t.Fatalf("wrong cancellation target for %s: %+v", state, data.Stop)
		}
		requireGuidance(t, data.Stop["instructions"], "authorized", "exact version", "does not cancel", "Never guess kernelSessionId", "CANCEL_ACKNOWLEDGED")
		if state == "QUEUED" {
			if data.Progress.Tool != "" {
				t.Fatal("unexpected log probe while queued")
			}
			continue
		}
		opts := data.Progress.Arguments
		if data.Progress.Tool != "local_kernel_logs" || opts["kernel"] != ref+"/1" || opts["mode"] != "follow" ||
			opts["snapshot_seconds"] != float64(5) || opts["max_bytes"] != float64(4096) || !strings.Contains(data.Next, "untrusted") {
			t.Fatalf("missing bounded progress hint: %+v", data)
		}
	}
	for _, state := range []string{"CANCEL_REQUESTED", "CANCEL_ACKNOWLEDGED", "ERROR", "COMPLETE"} {
		writeStatus(state)
		_, poll := callMCP(t, s, mcpBody("local_batch_lookup", args))
		var data map[string]any
		if poll.Result == nil || poll.Result.IsError || json.Unmarshal(poll.Result.StructuredContent, &data) != nil ||
			data["cancellation_guidance"] != nil || data["progress_read"] != nil || requests != 0 {
			t.Fatalf("unexpected cancellation or log action for %s: %+v", state, data)
		}
		if state == "CANCEL_REQUESTED" {
			next, _ := data["next_read"].(map[string]any)
			fields, _ := next["arguments"].(map[string]any)
			text, _ := data["next"].(string)
			if next["tool"] != "local_kernel_status" || fields["kernel"] != ref+"/1" {
				t.Fatalf("pending cancellation lost its version: %+v", data)
			}
			requireGuidance(t, text, "Do not repeat", "CANCEL_ACKNOWLEDGED", "quota")
		} else if state != "COMPLETE" && data["next_read"] != nil {
			t.Fatalf("unexpected read after %s", state)
		}
	}
	writeStatus("COMPLETE")
	_, initial := callMCP(t, s, mcpBody("local_batch_lookup", args))
	var fallback struct {
		Requested *bool  `json:"result_requested"`
		Skipped   string `json:"result_skipped"`
		Next      struct {
			Tool      string
			Arguments map[string]string
		} `json:"next_read"`
	}
	if json.Unmarshal(initial.Result.StructuredContent, &fallback) != nil || fallback.Requested == nil || *fallback.Requested ||
		fallback.Skipped != "not_requested" || fallback.Next.Tool != "local_kernel_result" ||
		fallback.Next.Arguments["kernel"] != ref+"/1" || fallback.Next.Arguments["expected_run_id"] != rec.RunID {
		t.Fatalf("unexpected fallback: %+v", fallback)
	}
	args["include_result"] = true
	args["refresh"] = false
	w, _ := callMCP(t, s, mcpBody("local_batch_lookup", args))
	if requests != 0 || !strings.Contains(w.Body.String(), "invalid_argument") {
		t.Fatal(w.Body.String())
	}
	delete(args, "refresh")
	for _, tc := range []struct{ value, want string }{{"true", "success"}, {"false", "failure"}, {`"true"`, "unknown"}, {"null", "unknown"}, {"wrong", "run_id_mismatch"}} {
		body = `{"run_id":"` + rec.RunID + `","success":` + tc.value + `}`
		if tc.value == "wrong" {
			body = `{"run_id":"other","success":true,"secret":"wrong-job"}`
		}
		w, env := callMCP(t, s, mcpBody("local_batch_lookup", args))
		var got struct {
			Result struct {
				Status string `json:"reported_status"`
			}
			Error struct {
				Kind string `json:"error_kind"`
			} `json:"result_error"`
			Verified bool `json:"application_verified"`
		}
		if readReceipt(t, env) != rec || json.Unmarshal(env.Result.StructuredContent, &got) != nil || got.Verified || got.Result.Status+got.Error.Kind != tc.want || strings.Contains(w.Body.String(), "wrong-job") || strings.Contains(w.Body.String(), "private-link") {
			t.Fatal(w.Body.String())
		}
	}
}

func TestBatchSessionLimitRecovery(t *testing.T) {
	for _, tc := range []struct {
		message, kind string
		limit         int
		toolError     bool
	}{
		{"Maximum batch GPU session count of 2 reached", "batch_gpu_session_limit", 2, false},
		{"Maximum batch TPU session count of 1 reached.", "batch_tpu_session_limit", 1, true},
		{"Maximum batch GPU session count of 2 reached https://private-link", "save_error", 0, false},
		{"Maximum batch GPU session count of 2 reached private-link", "outcome_unknown", 0, true},
	} {
		sends := 0
		s := batchProxyForTest(t, func(r *http.Request) (*http.Response, error) {
			sends++
			_, p := decodeInternalCall(t, r)
			if tc.toolError {
				return upstreamRejection(tc.message), nil
			}
			return fakeToolResponse(map[string]any{"ref": p["slugNullable"], "version_number": 1, "error": tc.message}), nil
		})
		for i := 0; i < 2; i++ {
			got := catalogResult(t, freshProxy(s), "local_batch_submit", batchExample(), tc.kind)
			rec := got["receipt"].(map[string]any)
			if got["replayed"] != (i == 1) || (tc.limit > 0 && (rec["session_limit"] != float64(tc.limit) || rec["problem"] != tc.kind)) || (!tc.toolError && rec["version_number"] != float64(1)) {
				t.Fatal(got)
			}
			raw, _ := json.Marshal(got)
			if strings.Contains(string(raw), "private-link") {
				t.Fatal("retained arbitrary save text")
			}
		}
		if sends != 1 {
			t.Fatal("replayed a save")
		}
	}
}

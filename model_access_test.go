package main

import (
	"encoding/json"
	"errors"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const gatedSource = "metaresearch/llama-2/pytorch/13b/1"
const missingConsent = "User has not consented to terms of use."

func upstreamRejection(text string) *http.Response {
	b, _ := json.Marshal(map[string]any{"jsonrpc": "2.0", "id": "kaggle-proxy", "result": map[string]any{"content": []any{map[string]string{"type": "text", "text": text}}, "isError": true}})
	res := fakeHTTP(200, "event: message\ndata: "+string(b)+"\n\n")
	res.Header.Set("Content-Type", "text/event-stream")
	return res
}

func TestMissingConsentVersusOtherFailures(t *testing.T) {
	for _, tc := range []struct {
		name, kind, access string
		response           *http.Response
	}{
		{"consent", consentRequired, "consent_required", upstreamRejection(missingConsent)},
		{"structured", consentRequired, "consent_required", fakeToolResponse(map[string]any{"error": map[string]string{"message": missingConsent}})},
		{"json-error", consentRequired, "consent_required", upstreamRejection(`{"error":"User has not consented to terms of use."}`)},
		{"rpc", consentRequired, "consent_required", fakeHTTP(403, `{"jsonrpc":"2.0","id":"kaggle-proxy","error":{"code":-1,"message":"User has not consented to terms of use."}}`)},
		{"wrong-id", "upstream_rpc_error", "unknown", fakeHTTP(200, `{"jsonrpc":"2.0","id":"other","error":{"message":"User has not consented to terms of use."}}`)},
		{"not-found", "model_not_found", "not_found", upstreamRejection("Not found")},
		{"permission", "model_access_denied", "denied", upstreamRejection("Permission denied.")},
		{"auth", "authentication_required", "authentication_required", upstreamRejection("Unauthenticated")},
		{"http-forbidden", "upstream_http_403", "denied", fakeHTTP(403, "private-marker")},
		{"http-auth", "upstream_http_401", "authentication_required", fakeHTTP(401, "private-marker")},
		{"http-404", "upstream_http_404", "not_found", fakeHTTP(404, "private-marker")},
		{"http-server", "upstream_http_503", "unknown", fakeHTTP(503, "private-marker")},
		{"network", "upstream_unavailable", "unknown", nil},
		{"unconfirmed", "model_files_unconfirmed", "unknown", fakeToolResponse(map[string]any{})},
		{"missing-name", "model_files_unconfirmed", "unknown", fakeToolResponse(map[string]any{"files": []any{map[string]any{"size": 1}}})},
		{"reported-error", "upstream_tool_error", "unknown", fakeToolResponse(map[string]any{"error": "private-marker", "files": []any{map[string]any{"name": "config.json"}}})},
		{"unrecognized", "upstream_tool_error", "unknown", upstreamRejection("private-marker " + missingConsent)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			calls := 0
			s := proxyForTest(t, func(r *http.Request) (*http.Response, error) {
				calls++
				name, p := decodeInternalCall(t, r)
				if name != modelFileTool || p["framework"] != "PyTorch" || p["ownerSlug"] != "metaresearch" || p["modelSlug"] != "llama-2" || p["instanceSlug"] != "13b" || p["versionNumber"] != float64(1) {
					t.Fatal("wrong metadata lookup", p)
				}
				if tc.response == nil {
					return nil, errors.New("private-marker")
				}
				return tc.response, nil
			})
			got := catalogResult(t, s, catalogName, map[string]any{"model_source": gatedSource}, tc.kind)
			if calls != 1 || got["access_status"] != tc.access || got["model_source"] != gatedSource ||
				(got["user_action_required"] == true) != (tc.kind == consentRequired) || (got["agreement_required"] == true) != (tc.kind == consentRequired) {
				t.Fatal(got)
			}
			if tc.kind == consentRequired && (got["model_url"] != "https://www.kaggle.com/models/metaresearch/llama-2" || !strings.Contains(got["next_step"].(string), "account owner")) {
				t.Fatal(got)
			}
		})
	}
}

func TestConsentDenialBeforeSaveAndRecovery(t *testing.T) {
	a := batchExample()
	a.Models = []string{testSource, testSource, gatedSource}
	checks, saves := 0, 0
	allowed := false
	s := proxyForTest(t, func(r *http.Request) (*http.Response, error) {
		name, p := decodeInternalCall(t, r)
		switch name {
		case modelFileTool:
			checks++
			if p["pageSize"] != float64(1) {
				t.Fatal("preflight should request one file")
			}
			if p["ownerSlug"] == "metaresearch" && !allowed {
				return upstreamRejection(missingConsent), nil
			}
			return fakeToolResponse(map[string]any{"files": []any{map[string]any{"name": missingConsent, "size": "1"}}}), nil
		case "save_notebook":
			saves++
			if !allowed || checks != 4 {
				t.Fatalf("unexpected save after %d checks", checks)
			}
			pins := p["modelDataSources"].([]any)
			if len(pins) != 3 || pins[0] != testSource || pins[1] != testSource || pins[2] != gatedSource {
				t.Fatalf("changed attachments %v", pins)
			}
			return fakeToolResponse(map[string]any{"ref": p["slugNullable"], "version_number": 1}), nil
		default:
			t.Fatalf("unexpected call: %s", name)
		}
		return nil, nil
	})
	failure := catalogResult(t, s, "local_batch_submit", a, consentRequired)
	if failure["model_index"] != float64(2) || failure["model_source"] != gatedSource || failure["run_id"] != a.RunID ||
		failure["stage"] != "model_access_check" || failure["submitted"] != false || failure["receipt"] != nil || checks != 2 || saves != 0 {
		t.Fatalf("bad rejection %v", failure)
	}
	ledger := filepath.Join(filepath.Dir(s.ledgerPath()), "batches.json")
	if _, err := os.Stat(ledger); !os.IsNotExist(err) {
		t.Fatal("denial consumed run_id")
	}
	allowed = true
	accept := catalogResult(t, s, "local_batch_submit", a, "")
	if accept["replayed"] != false || accept["receipt"].(map[string]any)["state"] != "submitted" {
		t.Fatal(accept)
	}
	allowed = false
	replay := catalogResult(t, freshProxy(s), "local_batch_submit", a, "")
	if replay["replayed"] != true || saves != 1 || checks != 4 {
		t.Fatal("replay must not check files again or save twice")
	}
	a.Timeout++
	catalogResult(t, s, "local_batch_submit", a, "run_id_conflict")
	if checks != 4 || saves != 1 {
		t.Fatal("conflict contacted Kaggle")
	}
}

// Another client can persist an intent while this client's read is in flight.
// Its receipt must take precedence over a later "not submitted" observation.
func TestConcurrentSubmissionDuringFailedModelCheck(t *testing.T) {
	for _, conflict := range []bool{false, true} {
		a := batchExample()
		other := a
		if conflict {
			other.Timeout++
		}
		var s *proxyServer
		s = proxyForTest(t, func(r *http.Request) (*http.Response, error) {
			name, _ := decodeInternalCall(t, r)
			if name != modelFileTool {
				t.Fatal("unexpected dispatch")
			}
			if _, newlyCreated, err := freshProxy(s).beginBatch(other); err != nil || !newlyCreated {
				t.Fatal("concurrent intent", err)
			}
			return upstreamRejection(missingConsent), nil
		})
		kind := "outcome_unknown"
		if conflict {
			kind = "run_id_conflict"
		}
		out := catalogResult(t, s, "local_batch_submit", a, kind)
		if out["submitted"] != nil || !conflict && out["replayed"] != true {
			t.Fatal(out)
		}
	}
}

func TestDirectModelToolsAndSaveConsent(t *testing.T) {
	for _, name := range []string{modelFileTool, "download_model_variation_version", "save_notebook"} {
		t.Run(name, func(t *testing.T) {
			s := proxyForTest(t, func(r *http.Request) (*http.Response, error) {
				if r.Header.Get("Mcp-Name") == "save_notebook" {
					t.Fatal("must stop before dispatch")
				}
				return upstreamRejection(missingConsent), nil
			})
			req := map[string]any{"ownerSlug": "metaresearch", "modelSlug": "llama-2", "framework": "PyTorch", "instanceSlug": "13b", "versionNumber": 1}
			if name == "save_notebook" {
				for _, key := range []string{"modelDataSources", "modelDataSourcesSetter"} {
					got := catalogResult(t, s, name, map[string]any{"request": map[string]any{key: []string{"legacy/path", gatedSource}}}, consentRequired)
					if got["submitted"] != false || got["model_index"] != float64(1) {
						t.Fatal(got)
					}
				}
				return
			}
			out := catalogResult(t, s, name, map[string]any{"request": req}, consentRequired)
			if out["model_source"] != gatedSource || out["access_status"] != "consent_required" {
				t.Fatal(out)
			}
		})
	}
}

func TestSaveTimeDenialPreservesVersionAndNeverReissues(t *testing.T) {
	for _, structured := range []bool{true, false} {
		sends := 0
		s := batchProxyForTest(t, func(r *http.Request) (*http.Response, error) {
			sends++
			_, p := decodeInternalCall(t, r)
			if !structured {
				return upstreamRejection(missingConsent), nil
			}
			return fakeToolResponse(map[string]any{"ref": p["slugNullable"], "version_number": 1, "error": missingConsent}), nil
		})
		for i := 0; i < 2; i++ {
			got := catalogResult(t, s, "local_batch_submit", batchExample(), saveConsentRequired)
			rec := got["receipt"].(map[string]any)
			if rec["problem"] != saveConsentRequired || got["submitted"] != nil || got["user_action_required"] != true || got["replayed"] != (i == 1) {
				t.Fatal(got)
			}
			if structured && (rec["version_number"] != float64(1) || rec["state"] != "save_error") {
				t.Fatalf("lost saved version: %v", rec)
			}
			if !structured && rec["state"] != "outcome_unknown" {
				t.Fatalf("cannot assume no version was saved: %v", rec)
			}
		}
		if sends != 1 {
			t.Fatal("save repeated")
		}
	}
}

func TestModelReferenceAndNoModelPath(t *testing.T) {
	a := batchExample()
	for _, pin := range []string{"a/./tf/v/1", "a/../tf/v/1", "a/b/other/../1", "a/b/other/./1", "a/b.a/t/v/00", "a/b.a/t/v/1/sub", "a//tf/v/1", "a/x..y/t/v/1", "a/b/gguf/v/1?x"} {
		a.Models = []string{pin}
		if a.valid() {
			t.Errorf("invalid pin %q", pin)
		}
	}
	a.Models = []string{"a/m/newlyadded/v/1"}
	s := proxyForTest(t, func(r *http.Request) (*http.Response, error) {
		name, p := decodeInternalCall(t, r)
		if name != "save_notebook" || p["modelDataSources"] != nil {
			t.Fatal("unexpected upstream contact", name)
		}
		return fakeToolResponse(map[string]any{"ref": p["slugNullable"], "version_number": 1}), nil
	})
	catalogResult(t, s, "local_batch_submit", a, "invalid_model_source")
	a.Models = nil
	catalogResult(t, s, "local_batch_submit", a, "")
}

package main

import (
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestReportedTiming(t *testing.T) {
	const ack = "2026-12-20T23:48:24Z"
	const start = "2026-12-22T15:25:35+09:00"
	const end = "2026-12-22T06:26:26Z"
	observed, _ := time.Parse(time.RFC3339, end)
	trial := func(a, b, c string) map[string]any {
		raw := func(s string) json.RawMessage { x, _ := json.Marshal(s); return x }
		return reportTiming(map[string]json.RawMessage{"started": raw(b), "finished": raw(c)}, a, observed)
	}
	if got := trial(ack, start, end); got["seconds_to_script_start"] != float64(110231) || got["script_seconds"] != float64(51) {
		t.Fatal(got)
	}
	if got := trial("2026-12-22T06:16:32.341893Z", start, end); got["seconds_to_script_start"] != 542.658 {
		t.Fatal(got)
	}
	for _, s := range []string{"", "2026-12-20T23:48:24", "2026-12-21T12:45:11+24:00",
		"0001-01-01T00:00:00+09:00", "9999-12-31T23:59:59-09:00", "private text"} {
		if got := trial(ack, s, end); got != nil {
			t.Fatal(got)
		}
	}
	if got := trial("", start, end); got["seconds_to_script_start"] != nil || got["script_seconds"] != float64(51) {
		t.Fatal(got)
	}
	if got := trial(ack, start, ""); got["seconds_to_script_start"] != float64(110231) || got["script_seconds"] != nil {
		t.Fatal(got)
	}
	for _, got := range []map[string]any{trial(end, start, end), trial(ack, end, start), trial(ack, start, "2026-12-23T01:02:03Z")} {
		if got["clock_order_inconsistent"] != true || got["script_seconds"] != nil || got["seconds_to_script_start"] != nil {
			t.Fatal(got)
		}
	}
}

func TestVersionedResultRecoversOnlyExactStartupTime(t *testing.T) {
	const link = "https://www.kaggleusercontent.com/private/example?auth=test"
	args := batchExample()
	report := `{"run_id":"` + args.RunID + `","success":false,"started":"2020-12-26T04:56:11Z","finished":"2020-12-26T04:57:11Z","generation_completed":true,"answer_correct":false}`
	calls := 0
	s := proxyForTest(t, func(r *http.Request) (*http.Response, error) {
		calls++
		if r.Method == http.MethodPost {
			return fakeToolResponse(map[string]string{"url": link}), nil
		}
		return fakeHTTP(200, report), nil
	})
	rec, _, err := s.beginBatch(args)
	if err != nil {
		t.Fatal(err)
	}
	check := func(kernel, file string, withID, delay bool) {
		t.Helper()
		request := map[string]any{"kernel": kernel, "file_name": file}
		if withID {
			request["expected_run_id"] = args.RunID
		}
		before := calls
		_, env := callMCP(t, s, mcpBody("local_kernel_result", request))
		var out struct {
			Timing   map[string]any `json:"reported_timing"`
			Next     string
			Verified bool `json:"application_verified"`
		}
		if calls-before != 2 || env.Result == nil || env.Result.IsError || json.Unmarshal(env.Result.StructuredContent, &out) != nil || out.Verified || out.Timing["script_seconds"] != float64(60) {
			t.Fatalf("unexpected read: %+v", out)
		}
		requireGuidance(t, out.Next, "completed generation", "failed answer check")
		if delay {
			if out.Timing["seconds_to_script_start"] != 3031.386 || out.Timing["acknowledgement_source"] != "local_batch_receipt" || out.Timing["acknowledged_at"] != rec.Updated {
				t.Fatalf("delay or provenance: %v", out.Timing)
			}
		} else if out.Timing["seconds_to_script_start"] != nil || out.Timing["acknowledged_at"] != nil || out.Timing["acknowledgement_source"] != nil {
			t.Fatalf("assigned an unrelated timestamp: %v", out.Timing)
		}
	}
	kernel := rec.Notebook + "/1"
	check(kernel, "result.json", true, false) // unacknowledged intent
	rec.State = "submitted"
	rec.Version = 1
	rec.Updated = "2020-12-26T04:05:39.61394034Z"
	if err := s.finishBatch(rec); err != nil {
		t.Fatal(err)
	}
	check(kernel, "result.json", true, true)
	check(kernel, "result.json", false, false)
	check("owner/unrelated/1", "result.json", true, false)
	check(rec.Notebook+"/2", "result.json", true, false)
	check(kernel, "other.json", true, false)
	if err := os.WriteFile(filepath.Join(filepath.Dir(s.ledgerPath()), "batches.json"), []byte("{"), 0600); err != nil {
		t.Fatal(err)
	}
	check(kernel, "result.json", true, false) // receipt access is optional
}

func TestVersionedResultGuidanceUsesBooleanEvidence(t *testing.T) {
	var report string
	s := proxyForTest(t, func(r *http.Request) (*http.Response, error) {
		if r.Method == http.MethodPost {
			return fakeToolResponse(map[string]string{"url": "https://www.kaggleusercontent.com/private/example"}), nil
		}
		return fakeHTTP(200, report), nil
	})
	for _, tc := range []struct{ body, hint string }{
		{`"success":false,"generation_completed":true,"gpu_activity":false`, "GPU check"},
		{`"success":false,"generation_completed":true,"gpu_placement_verified":false`, "GPU check"},
		{`"success":false,"generation_completed":true,"answers_correct":false`, "failed answer"},
		{`"success":false,"generation_completed":true,"answers_correct":"false"`, "task-specific"},
		{`"success":false,"generation_completed":"true","answer_correct":false`, ""},
		{`"success":true,"generation_completed":true`, ""},
		{`"success":true,"generation_completed":true,"tasks_completed":1,"tasks_graded":0,"tasks_correct":0,"answers_correct":null,"results":[{"passed":null}]`, "ungraded"},
		{`"success":true,"generation_completed":true,"tasks_completed":2,"answers_correct":null,"results":[{"passed":true},{"passed":null}]`, "ungraded"},
		{`"success":true,"generation_completed":true,"tasks_completed":1,"answers_correct":true,"results":[{"passed":false}]`, "inconsistent"},
		{`"success":true,"generation_completed":true,"tasks_completed":1,"answers_correct":true,"results":[{"passed":true}]`, ""},
		{`"generation_completed":true`, ""},
	} {
		report = "{" + tc.body + "}"
		_, env := callMCP(t, s, mcpBody("local_kernel_result", map[string]string{"kernel": "owner/test/1"}))
		var got struct{ Next string }
		if env.Result == nil || env.Result.IsError || json.Unmarshal(env.Result.StructuredContent, &got) != nil || (tc.hint == "" && got.Next != "") || !strings.Contains(got.Next, tc.hint) {
			t.Errorf("guidance for %s: %+v", report, got)
		}
	}
}

func TestTaskGradingChecksCountsAndBooleanVerdicts(t *testing.T) {
	for _, tc := range []struct{ extra, status string }{
		{`"tasks_completed":2,"answers_correct":true,"results":[{"passed":true},{"passed":true}]`, "complete"},
		{`"tasks_completed":2,"answers_correct":false,"results":[{"passed":false},{"passed":true}]`, "complete"},
		{`"tasks_completed":2,"answers_correct":false,"results":[{"passed":false},{"passed":null}]`, "partial"},
		{`"tasks_completed":2,"answers_correct":null,"results":[{"passed":null},{"passed":null}]`, "ungraded"},
		{`"tasks_completed":2,"tasks_graded":2,"answers_correct":null,"results":[{"passed":true},{"passed":null}]`, "inconsistent"},
		{`"tasks_completed":2,"tasks_correct":0,"answers_correct":true,"results":[{"passed":true},{"passed":true}]`, "inconsistent"},
		{`"tasks_completed":2,"answers_correct":true,"results":[{"passed":"true"},{"passed":true}]`, "inconsistent"},
		{`"tasks_completed":2,"answers_correct":true,"results":[{},{"passed":true}]`, "inconsistent"},
		{`"tasks_completed":2,"answers_correct":true,"results":[{"passed":true}]`, "inconsistent"},
		{`"tasks_completed":"2","answers_correct":true,"results":[]`, "inconsistent"},
		{`"success":true,"tasks_completed":1,"answers_correct":false,"results":[{"passed":false}]`, "inconsistent"},
		{`"answer_correct":true`, ""},
	} {
		var report map[string]json.RawMessage
		if err := json.Unmarshal([]byte(`{"generation_completed":true,`+tc.extra+`}`), &report); err != nil {
			t.Fatal(err)
		}
		got := taskGrading(report)
		if tc.status == "" && got == nil {
			continue
		}
		if got["status"] != tc.status {
			t.Fatalf("%s: %v", tc.extra, got)
		}
		if tc.status == "partial" && (got["graded"] != 1 || got["completed"] != 2 || got["correct"] != 0) {
			t.Fatalf("bad counts: %v", got)
		}
	}
}

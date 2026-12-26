package main

import (
	"encoding/json"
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

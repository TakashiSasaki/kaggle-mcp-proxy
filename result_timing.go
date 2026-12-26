package main

import (
	"encoding/json"
	"math"
	"regexp"
	"time"
)

// Only parse the explicit, timezone-bearing timestamps used by the example
// scripts. A receipt clock and a worker clock may differ.
var timestampShape = regexp.MustCompile(`^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}([.][0-9]{1,9})?(Z|[+-]([01][0-9]|2[0-3]):[0-5][0-9])$`)

func workerTime(raw json.RawMessage) (time.Time, bool) {
	var value string
	if json.Unmarshal(raw, &value) != nil || !timestampShape.MatchString(value) {
		return time.Time{}, false
	}
	instant, err := time.Parse(time.RFC3339Nano, value)
	instant = instant.UTC()
	return instant, err == nil && instant.Year() > 0 && instant.Year() <= 9999
}

// Round the interval once. Truncating both endpoints to milliseconds
// first can disagree with the history reader by a millisecond.
func elapsedSeconds(start, end time.Time) float64 {
	return math.RoundToEven(float64(end.UnixMicro()-start.UnixMicro())/1000) / 1000
}

func reportTiming(report map[string]json.RawMessage, ack string, observed time.Time) map[string]any {
	start, ok := workerTime(report["started"])
	if !ok {
		return nil
	}
	end, hasEnd := workerTime(report["finished"])
	accepted, err := time.Parse(time.RFC3339Nano, ack)
	result := map[string]any{"script_started_at": start.Format(time.RFC3339Nano)}
	if err == nil {
		result["acknowledged_at"] = accepted.UTC().Format(time.RFC3339Nano)
		result["acknowledgement_source"] = "local_batch_receipt"
	}
	if hasEnd {
		result["script_finished_at"] = end.Format(time.RFC3339Nano)
	}
	if start.After(observed) || (hasEnd && (end.Before(start) || end.After(observed))) || (err == nil && start.Before(accepted)) {
		result["clock_order_inconsistent"] = true
		return result
	}
	if err == nil {
		result["seconds_to_script_start"] = elapsedSeconds(accepted, start)
	}
	if hasEnd {
		result["script_seconds"] = elapsedSeconds(start, end)
	}
	return result
}

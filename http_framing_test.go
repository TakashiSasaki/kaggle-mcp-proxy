package main

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"testing"
)

func TestBufferedJSONResponseWriter(t *testing.T) {
	t.Run("large json sets Content-Length and suppresses chunked", func(t *testing.T) {
		body, _ := json.Marshal(map[string]string{"text": strings.Repeat("桜", 30000)})
		srv := httptest.NewServer(withBufferedJSON(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json; charset=utf-8")
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write(body[:16384])
			if f, ok := w.(http.Flusher); ok {
				f.Flush()
			}
			_, _ = w.Write(body[16384:])
		}))
		defer srv.Close()

		req, _ := http.NewRequest(http.MethodPost, srv.URL, bytes.NewReader([]byte("{}")))
		req.Close = true
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatalf("request failed: %v", err)
		}
		defer resp.Body.Close()
		got, err := io.ReadAll(resp.Body)
		if err != nil {
			t.Fatalf("read failed: %v", err)
		}
		if len(resp.TransferEncoding) != 0 {
			t.Fatalf("unexpected Transfer-Encoding: %v", resp.TransferEncoding)
		}
		if gotCL, wantCL := resp.Header.Get("Content-Length"), strconv.Itoa(len(body)); gotCL != wantCL {
			t.Fatalf("Content-Length = %q, want %q", gotCL, wantCL)
		}
		if !bytes.Equal(got, body) {
			t.Fatalf("body length = %d, want %d", len(got), len(body))
		}
	})

	t.Run("sse passes through unbuffered", func(t *testing.T) {
		rec := httptest.NewRecorder()
		bw := &bufferedJSONResponseWriter{ResponseWriter: rec, maxBytes: 1024}
		defer bw.finish()
		bw.Header().Set("Content-Type", "text/event-stream")
		bw.WriteHeader(http.StatusOK)
		_, _ = bw.Write([]byte("data: hi\n\n"))
		bw.Flush()
		if !bw.passthrough || rec.Header().Get("Content-Length") != "" {
			t.Fatalf("expected SSE passthrough, passthrough=%v cl=%q", bw.passthrough, rec.Header().Get("Content-Length"))
		}
	})

	t.Run("202 accepted and oversized json pass through", func(t *testing.T) {
		rec := httptest.NewRecorder()
		bw := &bufferedJSONResponseWriter{ResponseWriter: rec, maxBytes: 1024}
		defer bw.finish()
		bw.WriteHeader(http.StatusAccepted)
		if !bw.passthrough || rec.Code != http.StatusAccepted {
			t.Fatalf("expected 202 passthrough")
		}

		rec2 := httptest.NewRecorder()
		bw2 := &bufferedJSONResponseWriter{ResponseWriter: rec2, maxBytes: 8}
		defer bw2.finish()
		bw2.Header().Set("Content-Type", "application/json")
		bw2.WriteHeader(http.StatusOK)
		_, _ = bw2.Write([]byte(`{"hello":`))
		_, _ = bw2.Write([]byte(`"world"}`))
		if !bw2.passthrough || rec2.Body.String() != `{"hello":"world"}` {
			t.Fatalf("expected oversized passthrough, got %q", rec2.Body.String())
		}
	})
}

package main

import (
	"bytes"
	"net/http"
	"strconv"
	"strings"
)

const maxBufferedJSONResponseBytes = 16 << 20

// bufferedJSONResponseWriter buffers finite application/json responses so Go's
// net/http emits an explicit Content-Length header instead of Transfer-Encoding: chunked.
type bufferedJSONResponseWriter struct {
	http.ResponseWriter
	buf         bytes.Buffer
	maxBytes    int
	wroteHeader bool
	passthrough bool
	statusCode  int
}

func (w *bufferedJSONResponseWriter) WriteHeader(code int) {
	if w.wroteHeader {
		return
	}
	w.wroteHeader = true
	w.statusCode = code
	ct := strings.ToLower(strings.TrimSpace(w.Header().Get("Content-Type")))
	mediaType := ct
	if idx := strings.IndexByte(ct, ';'); idx >= 0 {
		mediaType = strings.TrimSpace(ct[:idx])
	}
	if code == http.StatusNoContent || code == http.StatusNotModified || code == http.StatusAccepted || (code >= 100 && code < 200) || mediaType != "application/json" {
		w.passthrough = true
		w.ResponseWriter.WriteHeader(code)
	}
}

func (w *bufferedJSONResponseWriter) Write(p []byte) (int, error) {
	if !w.wroteHeader {
		w.WriteHeader(http.StatusOK)
	}
	if w.passthrough {
		return w.ResponseWriter.Write(p)
	}
	if w.buf.Len()+len(p) > w.maxBytes {
		w.passthrough = true
		w.ResponseWriter.WriteHeader(w.statusCode)
		if w.buf.Len() > 0 {
			if _, err := w.ResponseWriter.Write(w.buf.Bytes()); err != nil {
				w.buf.Reset()
				return 0, err
			}
			w.buf.Reset()
		}
		return w.ResponseWriter.Write(p)
	}
	return w.buf.Write(p)
}

func (w *bufferedJSONResponseWriter) Flush() {
	if w.passthrough {
		if flusher, ok := w.ResponseWriter.(http.Flusher); ok {
			flusher.Flush()
		}
	}
}

func (w *bufferedJSONResponseWriter) finish() {
	if !w.wroteHeader || w.passthrough {
		return
	}
	w.Header().Del("Transfer-Encoding")
	w.Header().Set("Content-Length", strconv.Itoa(w.buf.Len()))
	w.ResponseWriter.WriteHeader(w.statusCode)
	if w.buf.Len() > 0 {
		_, _ = w.ResponseWriter.Write(w.buf.Bytes())
	}
}

func withBufferedJSON(next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			next(w, r)
			return
		}
		bw := &bufferedJSONResponseWriter{
			ResponseWriter: w,
			maxBytes:       maxBufferedJSONResponseBytes,
		}
		defer bw.finish()
		next(bw, r)
	}
}

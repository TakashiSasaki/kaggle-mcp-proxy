package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"time"
)

var version = "dev"
var client = &http.Client{Timeout: 45 * time.Second}
var kernelRef = regexp.MustCompile(`^[A-Za-z0-9_-]+/[A-Za-z0-9_-]+(?:/[0-9]+)?$`)
var additions = []map[string]any{
	{"name": "local_kernel_logs", "description": "Read available live notebook logs for up to 10 seconds via Kaggle CLI. Empty output does not prove no progress; version suffixes are not supported.", "inputSchema": map[string]any{"type": "object", "properties": map[string]any{"kernel": map[string]any{"type": "string", "description": "owner/notebook"}}, "required": []string{"kernel"}, "additionalProperties": false}, "annotations": map[string]any{"readOnlyHint": true}},
	{"name": "local_kernel_status", "description": "Get the current notebook run status via Kaggle CLI. QUEUED does not mean execution succeeded.", "inputSchema": map[string]any{"type": "object", "properties": map[string]any{"kernel": map[string]any{"type": "string", "description": "owner/notebook or owner/notebook/version"}}, "required": []string{"kernel"}, "additionalProperties": false}, "annotations": map[string]any{"readOnlyHint": true}},
	{"name": "local_kernel_delete", "description": "Delete the specified Kaggle notebook or version. This is a destructive operation.", "inputSchema": map[string]any{"type": "object", "properties": map[string]any{"kernel": map[string]any{"type": "string", "description": "owner/notebook or owner/notebook/version"}}, "required": []string{"kernel"}, "additionalProperties": false}, "annotations": map[string]any{"readOnlyHint": false, "destructiveHint": true}},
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

func reply(w http.ResponseWriter, id json.RawMessage, text string, fail bool) {
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]any{"jsonrpc": "2.0", "id": id, "result": map[string]any{"content": []any{map[string]any{"type": "text", "text": text}}, "isError": fail}})
}
func runLocal(w http.ResponseWriter, m message) {
	var a struct {
		Kernel string `json:"kernel"`
	}
	d := json.NewDecoder(bytes.NewReader(m.Params.Arguments))
	d.DisallowUnknownFields()
	if d.Decode(&a) != nil || !kernelRef.MatchString(a.Kernel) {
		reply(w, m.ID, "Invalid kernel reference; expected owner/notebook[/version]", true)
		return
	}
	if m.Params.Name == "local_kernel_logs" {
		if strings.Count(a.Kernel, "/") != 1 {
			reply(w, m.ID, "Version-specific logs are not supported", true)
			return
		}
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		cmd := exec.CommandContext(ctx, filepath.Join(os.Getenv("HOME"), ".local/bin/kaggle"), "kernels", "logs", "-f", a.Kernel)
		var out limitedBuffer
		cmd.Stdout = &out
		cmd.Stderr = &out
		err := cmd.Run()
		if err != nil && ctx.Err() == nil {
			reply(w, m.ID, fmt.Sprintf("CLI failed: %v\n%s", err, out.String()), true)
			return
		}
		reply(w, m.ID, fmt.Sprintf("Live log snapshot (up to 10 seconds; may be incomplete):\n%s", out.String()), false)
		return
	}
	args := []string{"kernels", "status", a.Kernel}
	if m.Params.Name == "local_kernel_delete" {
		args = []string{"kernels", "delete", a.Kernel, "--yes"}
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, filepath.Join(os.Getenv("HOME"), ".local/bin/kaggle"), args...)
	out, err := cmd.CombinedOutput()
	if len(out) > 16384 {
		out = out[:16384]
	}
	if err != nil {
		reply(w, m.ID, fmt.Sprintf("CLI failed: %v\n%s", err, out), true)
		return
	}
	reply(w, m.ID, string(out), false)
}

type limitedBuffer struct{ bytes.Buffer }

func (b *limitedBuffer) Write(p []byte) (int, error) {
	n := len(p)
	remaining := 16384 - b.Len()
	if remaining > 0 {
		if len(p) > remaining {
			p = p[:remaining]
		}
		_, _ = b.Buffer.Write(p)
	}
	return n, nil
}
func handler(w http.ResponseWriter, r *http.Request) {
	if r.Method != "POST" {
		http.Error(w, "POST required", 405)
		return
	}
	b, err := io.ReadAll(io.LimitReader(r.Body, 4<<20))
	if err != nil || len(b) >= 4<<20 {
		http.Error(w, "request too large", 413)
		return
	}
	var m message
	if json.Unmarshal(b, &m) != nil {
		http.Error(w, "invalid JSON", 400)
		return
	}
	if m.Method == "tools/call" && (m.Params.Name == "local_kernel_status" || m.Params.Name == "local_kernel_delete" || m.Params.Name == "local_kernel_logs") {
		runLocal(w, m)
		return
	}
	token, err := os.ReadFile(filepath.Join(os.Getenv("HOME"), ".kaggle/access_token"))
	if err != nil {
		http.Error(w, "Kaggle token unavailable", 503)
		return
	}
	req, err := http.NewRequestWithContext(r.Context(), "POST", "https://www.kaggle.com/mcp", bytes.NewReader(b))
	if err != nil {
		http.Error(w, "request failed", 500)
		return
	}
	req.Header.Set("Authorization", "Bearer "+strings.TrimSpace(string(token)))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "application/json, text/event-stream")
	resp, err := client.Do(req)
	if err != nil {
		http.Error(w, "upstream unavailable", 502)
		return
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(io.LimitReader(resp.Body, 16<<20))
	if err != nil || len(data) >= 16<<20 {
		http.Error(w, "upstream response too large", 502)
		return
	}
	if m.Method == "tools/list" && resp.StatusCode == 200 {
		raw := data
		if strings.Contains(resp.Header.Get("Content-Type"), "text/event-stream") {
			for _, line := range strings.Split(string(data), "\n") {
				if strings.HasPrefix(line, "data: ") {
					raw = []byte(strings.TrimPrefix(line, "data: "))
					break
				}
			}
		}
		var obj map[string]any
		if json.Unmarshal(raw, &obj) == nil {
			if result, ok := obj["result"].(map[string]any); ok {
				if list, ok := result["tools"].([]any); ok {
					for _, t := range additions {
						list = append(list, t)
					}
					result["tools"] = list
					w.Header().Set("Content-Type", "application/json")
					json.NewEncoder(w).Encode(obj)
					return
				}
			}
		}
	}
	w.Header().Set("Content-Type", resp.Header.Get("Content-Type"))
	w.WriteHeader(resp.StatusCode)
	w.Write(data)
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
	mux.HandleFunc("/mcp", handler)
	mux.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) { fmt.Fprintf(w, "kaggle-mcp-proxy %s\n", version) })
	log.Printf("kaggle-mcp-proxy %s listening on %s", version, addr)
	s := &http.Server{Addr: addr, Handler: mux, ReadHeaderTimeout: 5 * time.Second}
	log.Fatal(s.ListenAndServe())
}

package main

import (
	"encoding/json"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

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

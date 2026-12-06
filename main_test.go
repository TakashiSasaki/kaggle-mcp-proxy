package main

import (
	"encoding/json"
	"net/http/httptest"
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

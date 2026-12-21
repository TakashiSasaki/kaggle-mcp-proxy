package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestVerifySavedModelInputs(t *testing.T) {
	dir := t.TempDir()
	p := filepath.Join(dir, "metadata.json")
	bin := filepath.Join(dir, "kaggle")
	script := "#!/bin/sh\ntest \"$3\" = a/b/6 || exit 42\nwhile [ \"$1\" != \"-p\" ]; do shift; done\ncp \"$MODEL_TEST_METADATA\" \"$2/kernel-metadata.json\"\n"
	if err := os.WriteFile(bin, []byte(script), 0700); err != nil {
		t.Fatal(err)
	}
	t.Setenv("MODEL_TEST_METADATA", p)
	s := newDefaultServer()
	s.kaggleBin = bin
	m := message{}
	m.Params.Arguments = json.RawMessage(`{"request":{"modelDataSources":["google/gemma-4/gguf/example/2"]}}`)
	upstream := []byte(`{"jsonrpc":"2.0","id":1,"result":{"content":[{"type":"text","text":"{\"ref\":\"/code/a/b\",\"version_number\":6}"}]}}`)
	os.WriteFile(p, []byte(`{"model_sources":[]}`), 0600)
	got, ok := s.verifySavedModels(m, upstream, "application/json")
	if !ok || !strings.Contains(string(got), "not present") || !strings.Contains(string(got), "version may exist") {
		t.Fatalf("missing input not detected: %s", got)
	}
	os.WriteFile(p, []byte(`{"model_sources":["google/gemma-4/Gguf/example/2"]}`), 0600)
	if _, ok = s.verifySavedModels(m, upstream, "application/json"); ok {
		t.Fatal("matching input was rejected")
	}
	os.Remove(p)
	got, ok = s.verifySavedModels(m, upstream, "application/json")
	if !ok || !strings.Contains(string(got), "verification unavailable") {
		t.Fatalf("failed metadata check falsely passed: %s", got)
	}
}

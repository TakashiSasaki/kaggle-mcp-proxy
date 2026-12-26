package main

import (
	"context"
	"encoding/json"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

func uploadExample() map[string]any {
	text := "private-fixture\n日本語\n"
	return map[string]any{"owner": "example", "upload_id": "trial-12345", "file_count": 2,
		"files": []map[string]string{
			{"name": "table.csv", "encoding": "utf8", "content": text, "sha256": digest([]byte(text))},
			{"name": "data.bin", "encoding": "base64", "content": "AP8=", "sha256": digest([]byte{0, 255})},
		}}
}

func uploadProxy(t *testing.T, end string) *proxyServer {
	t.Helper()
	root := t.TempDir()
	t.Setenv("UPLOAD_TEST", root)
	t.Setenv("TMPDIR", root)
	t.Setenv("EXPECTED_REF", datasetRef("example", "trial-12345"))
	s := setupFakeKaggle(t, `#!/bin/sh
set -eu
if [ "$*" = "config view" ]; then
    echo "- username: example"
    echo "- proxy: private-proxy"
    exit 0
fi
echo "$4" >> "$UPLOAD_TEST/created"
[ "$#" = 6 ]
[ "$1 $2 $3 $5 $6" = "datasets create --path --keep-tabular --quiet" ]
[ "$(stat -c '%a' "$4")" = 700 ]
cd "$4"
[ "$(ls -A | wc -l)" = 3 ]
for file in table.csv data.bin dataset-metadata.json; do
  [ "$(stat -c '%a' "$file")" = 600 ]
done
grep -Fq "$EXPECTED_REF" dataset-metadata.json
grep -Fq '"name":"unknown"' dataset-metadata.json
printf 'private-fixture\n日本語\n' | cmp - table.csv
printf '\000\377' | cmp - data.bin
echo 'sensitive-error' >&2
`+end)
	s.statePath = filepath.Join(root, "state", "sessions.json")
	return s
}

const successUpload = `echo "Your private Dataset is being created. Please check progress at https://www.kaggle.com/datasets/$EXPECTED_REF"
`

func assertDispatchOnce(t *testing.T) {
	t.Helper()
	paths, err := os.ReadFile(filepath.Join(os.Getenv("UPLOAD_TEST"), "created"))
	if err != nil || strings.Count(string(paths), "\n") != 1 {
		t.Fatalf("dispatch count: %q, %v", paths, err)
	}
	if _, err := os.Stat(strings.TrimSpace(string(paths))); !os.IsNotExist(err) {
		t.Fatal("temporary files left behind")
	}
}

func TestDatasetPrivateCreateLookupAndReplay(t *testing.T) {
	s := uploadProxy(t, successUpload)
	args := uploadExample()
	lookup := mcpBody("local_dataset_lookup", map[string]string{"upload_id": "trial-12345"})
	_, missing := callMCP(t, s, lookup)
	if !missing.Result.IsError || !strings.Contains(missing.Result.Content[0].Text, "upload_id_not_found") {
		t.Fatal("untracked upload")
	}
	body := mcpBody("local_dataset_create", args)
	files := args["files"].([]map[string]string)
	files[0], files[1] = files[1], files[0]
	for i, msg := range []string{body, lookup, mcpBody("local_dataset_create", args)} {
		w, env := callMCP(t, freshProxy(s), msg)
		var got struct {
			Receipt    datasetReceipt
			Dispatched bool
			Next       struct {
				Tool      string
				Arguments struct{ Request map[string]string }
			} `json:"next_read"`
		}
		if env.Result.IsError || json.Unmarshal(env.Result.StructuredContent, &got) != nil || got.Dispatched != (i == 0) ||
			got.Receipt.State != "submitted" || got.Receipt.Dataset != os.Getenv("EXPECTED_REF") || got.Receipt.Count != 2 ||
			got.Receipt.Size != len("private-fixture\n日本語\n")+2 || !hexDigest.MatchString(got.Receipt.Manifest) ||
			got.Next.Tool != "get_dataset_status" || got.Next.Arguments.Request["ownerSlug"]+"/"+got.Next.Arguments.Request["datasetSlug"] != got.Receipt.Dataset {
			t.Fatalf("unexpected upload receipt %s", w.Body.String())
		}
		path := s.uploadPath("trial-12345")
		raw, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		for _, marker := range []string{"sensitive-error", "private-fixture", "private-proxy", "table.csv", "AP8=", "https://"} {
			if strings.Contains(w.Body.String()+string(raw), marker) {
				t.Errorf("leaked %s", marker)
			}
		}
		for file, mode := range map[string]os.FileMode{path: 0600, path + ".lock": 0600, filepath.Dir(path): 0700} {
			if fi, e := os.Stat(file); e != nil || fi.Mode().Perm() != mode {
				t.Errorf("unsafe mode %s", file)
			}
		}
	}
	files[0]["name"] = "other.bin"
	_, conflict := callMCP(t, s, mcpBody("local_dataset_create", args))
	if !conflict.Result.IsError || !strings.Contains(conflict.Result.Content[0].Text, "upload_id_conflict") {
		t.Fatal("conflicting request")
	}
	if err := os.WriteFile(s.uploadPath("trial-12345"), []byte("{}"), 0600); err != nil {
		t.Fatal(err)
	}
	_, broken := callMCP(t, s, body)
	if !broken.Result.IsError || !strings.Contains(broken.Result.Content[0].Text, "upload_ledger_unavailable") {
		t.Fatal("broken record was ignored")
	}
	assertDispatchOnce(t)
}

func TestDatasetRefuseAmbiguousInputs(t *testing.T) {
	s := uploadProxy(t, successUpload)
	valid := mcpBody("local_dataset_create", uploadExample())
	for key, replacement := range map[string][]string{
		"table.csv":         {"../table.csv", "Tables/a", "-p", "Dataset-Metadata.json", "datapackage.json", "Data.bin", "kaggle.json", ".secret", "a b", strings.Repeat("x", 97)},
		"AP8=":              {"AP8", "AP9=", "AP8=\\n", "", "AAA="},
		"trial-12345":       {"../bad-id", "short", "TRIAL-12345"},
		`"file_count":2`:    {`"file_count":1`, `"file_count":33`, `"file_count":null`, `"file_count":2,"public":true`},
		`"encoding":"utf8"`: {`"Encoding":"utf8"`, `"encoding":"hex"`, `"encoding":"utf8","encoding":"utf8"`, `"encoding":"utf8","path":"/tmp/test"`},
		"private-fixture":   {"altered"},
		"example":           {"another"},
	} {
		for _, sub := range replacement {
			raw := strings.Replace(valid, key, sub, 1)
			if raw == valid {
				t.Fatal("ineffective test", key)
			}
			_, env := callMCP(t, s, raw)
			if !env.Result.IsError {
				t.Errorf("accepted %q", sub)
			}
		}
	}
	if _, err := os.Stat(s.uploadPath("trial-12345")); !os.IsNotExist(err) {
		t.Fatal("invalid intent stored")
	}
	if _, err := os.Stat(filepath.Join(os.Getenv("UPLOAD_TEST"), "created")); !os.IsNotExist(err) {
		t.Fatal("invalid inputs dispatched")
	}
}

func TestDatasetByteLimit(t *testing.T) {
	for _, n := range []int{maxUploadBytes - 2, maxUploadBytes - 1} {
		args := uploadExample()
		f := args["files"].([]map[string]string)[0]
		f["content"] = strings.Repeat("a", n)
		f["sha256"] = digest([]byte(f["content"]))
		raw, _ := json.Marshal(args)
		var a datasetArgs
		if json.Unmarshal(raw, &a) != nil {
			t.Fatal("bad fixture")
		}
		if _, _, ok := a.decode(); ok != (n == maxUploadBytes-2) {
			t.Errorf("accepted=%t for %d bytes", ok, n+2)
		}
	}
}

func TestDatasetUncertainCLIReplyNeverRedispatches(t *testing.T) {
	for _, end := range []string{`echo 'Dataset creation error: sensitive-error'`, `exit 1`,
		strings.Replace(successUpload, "private", "public", 1), strings.Replace(successUpload, "$EXPECTED_REF", "example/other", 1),
		successUpload + successUpload, successUpload + "exit 1\n"} {
		s := uploadProxy(t, end)
		for i := 0; i < 2; i++ {
			w, env := callMCP(t, freshProxy(s), mcpBody("local_dataset_create", uploadExample()))
			if !env.Result.IsError || !strings.Contains(w.Body.String(), "outcome_unknown") || strings.Contains(w.Body.String(), "sensitive-error") {
				t.Fatalf("unconfirmed upload %s", w.Body.String())
			}
		}
		assertDispatchOnce(t)
	}
}

func TestDatasetDisconnectAndParallelDuplicates(t *testing.T) {
	s := uploadProxy(t, `while [ ! -f "$UPLOAD_TEST/finish" ]; do sleep 0.02; done
`+successUpload)
	root := os.Getenv("UPLOAD_TEST")
	body := mcpBody("local_dataset_create", uploadExample())
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	req := httptest.NewRequest("POST", "/mcp", strings.NewReader(body)).WithContext(ctx)
	out := httptest.NewRecorder()
	var wg sync.WaitGroup
	wg.Add(1)
	go func() { defer wg.Done(); s.handler(out, req) }()
	defer func() { _ = os.WriteFile(filepath.Join(root, "finish"), nil, 0600); wg.Wait() }()
	deadline := time.Now().Add(4 * time.Second)
	for {
		if _, e := os.Stat(filepath.Join(root, "created")); e == nil {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("no dispatch")
		}
		time.Sleep(10 * time.Millisecond)
	}
	cancel()
	for i := 0; i < 4; i++ {
		w, env := callMCP(t, freshProxy(s), body)
		if !env.Result.IsError || !strings.Contains(w.Body.String(), "outcome_unknown") {
			t.Fatal("concurrent retry dispatched")
		}
	}
	if err := os.WriteFile(filepath.Join(root, "finish"), nil, 0600); err != nil {
		t.Fatal(err)
	}
	wg.Wait()
	if !strings.Contains(out.Body.String(), "submitted") {
		t.Fatal("lost detached response")
	}
	_, done := callMCP(t, freshProxy(s), body)
	if done.Result.IsError {
		t.Fatal("detached receipt not persisted")
	}
	assertDispatchOnce(t)
}

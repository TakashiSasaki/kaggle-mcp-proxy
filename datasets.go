package main

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
)

const maxUploadBytes = 1 << 20

var (
	uploadFilename    = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$`)
	uploadIDSchema    = map[string]any{"type": "string", "description": "New non-secret upload ID. Keep it for local_dataset_lookup. Separate from a batch run_id.", "pattern": runIDPattern.String(), "minLength": 8, "maxLength": 48}
	datasetCreateTool = map[string]any{
		"name":        "local_dataset_create",
		"description": "Create one new private Kaggle Dataset using the host CLI. Flat arguments. Send 1–32 small non-secret files inline, at most 1 MiB decoded total. No host paths, updates or public uploads. Count and SHA-256 checks catch dropped files or changed bytes. Save upload_id before calling. Recover via local_dataset_lookup after a disconnect. Never blindly resubmit. Follow next_read until READY, verify get_dataset_info.is_private and list_dataset_files, then use receipt.dataset in local_batch_submit.dataset_sources or save_notebook request.datasetDataSources with QuickSave before create_notebook_session. Verify hashes inside the worker. For larger inputs use kaggle datasets create directly.",
		"inputSchema": map[string]any{"type": "object", "additionalProperties": false, "required": []string{"upload_id", "owner", "file_count", "files"},
			"properties": map[string]any{
				"upload_id":  uploadIDSchema,
				"owner":      map[string]any{"type": "string", "description": "Must match the authenticated CLI username.", "pattern": ownerPattern.String(), "maxLength": 64},
				"file_count": map[string]any{"type": "integer", "description": "Number of original files before calling the tool. Reject truncated arrays.", "minimum": 1, "maximum": 32},
				"files": map[string]any{"type": "array", "minItems": 1, "maxItems": 32,
					"items": map[string]any{"type": "object", "additionalProperties": false, "required": []string{"name", "encoding", "content", "sha256"},
						"properties": map[string]any{
							"name":     map[string]any{"type": "string", "pattern": uploadFilename.String(), "description": "Unique flat ASCII file name, no metadata files. No credential files."},
							"encoding": map[string]any{"type": "string", "enum": []string{"utf8", "base64"}},
							"content":  map[string]any{"type": "string", "minLength": 1, "description": "Literal UTF-8 text or canonical padded base64. Never send secrets."},
							"sha256":   map[string]any{"type": "string", "description": "SHA-256 of the original decoded bytes as 64 hex digits.", "pattern": hexDigest.String()},
						}}},
			}},
		"annotations": map[string]any{"readOnlyHint": false, "destructiveHint": false, "idempotentHint": true, "openWorldHint": true},
	}
	datasetLookupTool = map[string]any{
		"name":        "local_dataset_lookup",
		"description": "Read the retained local_dataset_create receipt by upload_id without uploading or sending the files again. submitted means the CLI reported creation, not READY. For outcome_unknown check the exact dataset via next_read, get_dataset_info and list_dataset_files. Confirm version, privacy and file hashes before attachment. No network requests.",
		"inputSchema": map[string]any{"type": "object", "additionalProperties": false, "required": []string{"upload_id"}, "properties": map[string]any{"upload_id": uploadIDSchema}},
		"annotations": map[string]any{"readOnlyHint": true, "idempotentHint": true, "openWorldHint": false},
	}
)

type datasetArgs struct {
	ID    string            `json:"upload_id"`
	Owner string            `json:"owner"`
	Count int               `json:"file_count"`
	Files []json.RawMessage `json:"files"`
}

type datasetReceipt struct {
	ID       string `json:"upload_id"`
	Dataset  string `json:"dataset"`
	State    string `json:"state"`
	Count    int    `json:"file_count"`
	Size     int    `json:"input_bytes"`
	Manifest string `json:"manifest_sha256"`
	Created  string `json:"created_at"`
	Updated  string `json:"updated_at"`
}

func datasetRef(owner, id string) string {
	return owner + "/mcp-inputs-" + digest([]byte(owner + "/" + id))[:24]
}

// Reject ambiguous names, client truncation and metadata injection before
// writing any bytes. Use exactly the same integrity check for binary and text.
func (a datasetArgs) decode() (datasetReceipt, map[string][]byte, bool) {
	var rec datasetReceipt
	if !validRunID(a.ID) || !ownerPattern.MatchString(a.Owner) || len(a.Owner) > 64 || a.Count != len(a.Files) || a.Count < 1 || a.Count > 32 {
		return rec, nil, false
	}
	files := make(map[string][]byte)
	seen := map[string]bool{"dataset-metadata.json": true, "datapackage.json": true, "kaggle.json": true, "access_token": true, "access_token_cache.json": true}
	var manifest []string
	for _, raw := range a.Files {
		var f struct {
			Name     string `json:"name"`
			Encoding string `json:"encoding"`
			Content  string `json:"content"`
			SHA      string `json:"sha256"`
		}
		var file message
		file.Params.Arguments = raw
		if !strictArguments(file, &f) || !uploadFilename.MatchString(f.Name) || seen[strings.ToLower(f.Name)] || f.Content == "" {
			return rec, nil, false
		}
		seen[strings.ToLower(f.Name)] = true
		var b []byte
		switch f.Encoding {
		case "utf8":
			b = []byte(f.Content)
		case "base64":
			var err error
			b, err = base64.StdEncoding.Strict().DecodeString(f.Content)
			if err != nil || base64.StdEncoding.EncodeToString(b) != f.Content {
				return rec, nil, false
			}
		default:
			return rec, nil, false
		}
		rec.Size += len(b)
		if rec.Size > maxUploadBytes || !hexDigest.MatchString(f.SHA) || digest(b) != strings.ToLower(f.SHA) {
			return rec, nil, false
		}
		files[f.Name] = b
		manifest = append(manifest, strings.ToLower(f.SHA)+"  "+f.Name+"\n")
	}
	sort.Strings(manifest)
	rec.Manifest = digest([]byte(strings.Join(manifest, "")))
	rec.ID, rec.Dataset, rec.Count = a.ID, datasetRef(a.Owner, a.ID), a.Count
	rec.State, rec.Created = "outcome_unknown", nowUTC()
	rec.Updated = rec.Created
	return rec, files, true
}

func (s *proxyServer) uploadPath(id string) string {
	return filepath.Join(filepath.Dir(s.ledgerPath()), "uploads", digest([]byte(id))+".json")
}

func readUpload(path, id string) (datasetReceipt, error) {
	var rec datasetReceipt
	raw, err := os.ReadFile(path)
	if err != nil {
		return rec, err
	}
	if !validObject(raw) || json.Unmarshal(raw, &rec) != nil {
		return rec, errors.New("invalid upload record")
	}
	owner, _, _ := strings.Cut(rec.Dataset, "/")
	if rec.ID != id || !ownerPattern.MatchString(owner) || rec.Dataset != datasetRef(owner, id) || !hexDigest.MatchString(rec.Manifest) ||
		rec.Count < 1 || rec.Count > 32 || rec.Size < rec.Count || rec.Size > maxUploadBytes ||
		(rec.State != "outcome_unknown" && rec.State != "submitted") || rec.Created == "" || rec.Updated == "" {
		return rec, errors.New("unconfirmed upload record")
	}
	return rec, nil
}

func uploadReply(w http.ResponseWriter, m message, rec datasetReceipt, dispatched bool) {
	owner, slug, _ := strings.Cut(rec.Dataset, "/")
	result := map[string]any{"receipt": rec, "dispatched": dispatched, "source": "kaggle_cli",
		"next_read": map[string]any{"tool": "get_dataset_status", "arguments": map[string]any{"request": map[string]any{"ownerSlug": owner, "datasetSlug": slug}}},
		"guidance":  "If an initial read is empty or unreadable, retry only that read with backoff. Check READY, version 1, privacy, file names and sizes. Verify SHA-256 under /kaggle/input. If uncertain, reconcile this exact reference before any new upload."}
	unknown := rec.State != "submitted" && m.Params.Name == "local_dataset_create"
	if unknown {
		result["error_kind"] = "outcome_unknown"
		result["error"] = "Creation is unconfirmed. Use local_dataset_lookup and next_read. Do not blindly retry."
	}
	replyJSON(w, m.ID, result, unknown)
}

func (s *proxyServer) datasetLookup(w http.ResponseWriter, m message) {
	var a struct {
		ID string `json:"upload_id"`
	}
	if !strictArguments(m, &a) || !validRunID(a.ID) {
		toolFailure(w, m, "invalid_arguments", "Pass upload_id from local_dataset_create.")
		return
	}
	// storeJSON replaces the complete file atomically.
	rec, err := readUpload(s.uploadPath(a.ID), a.ID)
	if os.IsNotExist(err) {
		toolFailure(w, m, "upload_id_not_found", "No local receipt. Check the exact upload_id and reconcile any prior submission before retrying.")
	} else if err != nil {
		toolFailure(w, m, "upload_ledger_unavailable", "Cannot verify local receipt. Preserve the existing record.")
	} else {
		uploadReply(w, m, rec, false)
	}
}

// Only the authenticated CLI owner may receive the new dataset. Do not
// expose raw config output, partial upload paths, errors or signed URLs.
func (s *proxyServer) matchesOwner(ctx context.Context, owner string) bool {
	check, cancel := context.WithTimeout(ctx, s.cliTimeout)
	defer cancel()
	out, _, _, _, cut, err := s.runCommandBounded(check, defaultMaxLogBytes, "config", "view")
	if err != nil || cut {
		return false
	}
	count := 0
	for _, line := range strings.Split(out, "\n") {
		if strings.HasPrefix(line, "- username:") {
			if line != "- username: "+owner {
				return false
			}
			count++
		}
	}
	return count == 1
}

func prepareUpload(dir, ref string, files map[string][]byte) error {
	_, slug, _ := strings.Cut(ref, "/")
	meta, _ := json.Marshal(map[string]any{"id": ref, "title": strings.ReplaceAll(slug, "-", " "),
		"licenses": []map[string]string{{"name": "unknown"}}, "description": "Private input files for a Kaggle experiment."})
	if err := os.WriteFile(filepath.Join(dir, "dataset-metadata.json"), meta, 0600); err != nil {
		return err
	}
	for name, data := range files {
		if err := os.WriteFile(filepath.Join(dir, name), data, 0600); err != nil {
			return err
		}
	}
	return nil
}

func acknowledgedUpload(out, ref string) bool {
	// Some CLI failures exit 0. The expected private creation line must
	// be unambiguous and match this exact account and dataset.
	ack := "Your private Dataset is being created. Please check progress at https://www.kaggle.com/datasets/" + ref
	count := 0
	for _, line := range strings.Split(out, "\n") {
		if line == "" || cliUpdateNotice.MatchString(line) {
			continue
		}
		if line != ack {
			return false
		}
		count++
	}
	return count == 1
}

func (s *proxyServer) datasetCreate(ctx context.Context, w http.ResponseWriter, m message) {
	var a datasetArgs
	if !strictArguments(m, &a) {
		toolFailure(w, m, "invalid_arguments", "Use upload_id, owner, file_count and inline files only.")
		return
	}
	rec, files, ok := a.decode()
	if !ok {
		toolFailure(w, m, "invalid_dataset_inputs", "Check upload_id, owner, file_count (1-32), flat unique names, encoding, nonempty bytes, SHA-256 and 1 MiB total. No upload was attempted.")
		return
	}
	path := s.uploadPath(a.ID)
	recover := func(existing datasetReceipt, err error) {
		if err != nil {
			toolFailure(w, m, "upload_ledger_unavailable", "Cannot verify local receipt. Preserve existing state. No upload attempted.")
		} else if existing.Dataset != rec.Dataset || existing.Manifest != rec.Manifest || existing.Size != rec.Size || existing.Count != rec.Count {
			toolFailure(w, m, "upload_id_conflict", "Different inputs already use this upload_id. Inspect local_dataset_lookup. No upload attempted.")
		} else {
			uploadReply(w, m, existing, false)
		}
	}
	if existing, err := readUpload(path, a.ID); !os.IsNotExist(err) {
		recover(existing, err)
		return
	}
	if !s.matchesOwner(ctx, a.Owner) {
		toolFailure(w, m, "upload_owner_unverified", "Cannot verify owner against the configured CLI account. No upload attempted.")
		return
	}
	dir, err := os.MkdirTemp("", "kaggle-inputs-*")
	if err == nil {
		defer os.RemoveAll(dir)
		err = prepareUpload(dir, rec.Dataset, files)
	}
	if err != nil || ctx.Err() != nil {
		toolFailure(w, m, "upload_preparation_failed", "Could not prepare the input files. No upload attempted.")
		return
	}
	var existing datasetReceipt
	created := false
	err = withStateLock(path, func() error {
		var loadErr error
		existing, loadErr = readUpload(path, a.ID)
		if !os.IsNotExist(loadErr) {
			return loadErr
		}
		if err := storeJSON(path, rec); err != nil {
			return err
		}
		created = true
		return nil
	})
	if !created || err != nil {
		recover(existing, err)
		return
	}
	// Only the inserter dispatches. No cross-request lock during CLI I/O.
	send, cancel := context.WithTimeout(context.WithoutCancel(ctx), defaultHTTPTimeout)
	defer cancel()
	out, _, _, _, cut, err := s.runCommandBounded(send, defaultMaxLogBytes, "datasets", "create", "--path", dir, "--keep-tabular", "--quiet")
	if err == nil && !cut && acknowledgedUpload(out, rec.Dataset) {
		rec.State, rec.Updated = "submitted", nowUTC()
		if err := withStateLock(path, func() error {
			current, e := readUpload(path, a.ID)
			if e != nil || current.State != "outcome_unknown" || current.Manifest != rec.Manifest || current.Created != rec.Created || current.Dataset != rec.Dataset {
				return errors.New("upload intent changed")
			}
			return storeJSON(path, rec)
		}); err != nil {
			replyJSON(w, m.ID, map[string]any{"receipt": rec, "dispatched": true, "error_kind": "receipt_not_persisted", "error": "CLI reported creation but the final receipt could not be saved. Preserve this reference and verify it with get_dataset_status. Do not resubmit."}, true)
			return
		}
	}
	uploadReply(w, m, rec, true)
}

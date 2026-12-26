package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"os"
	"strconv"
	"strings"
)

// Preserve request IDs, int64 fields and experiment metrics across rewrites.
func decodeNumbers(raw []byte, v any) error {
	d := json.NewDecoder(bytes.NewReader(raw))
	d.UseNumber()
	if err := d.Decode(v); err != nil {
		return err
	}
	if d.Decode(new(any)) != io.EOF {
		return errors.New("unexpected trailing JSON")
	}
	return nil
}

func rejectRedirect(_ *http.Request, _ []*http.Request) error {
	return http.ErrUseLastResponse
}

func (s *proxyServer) upstreamRequest(ctx context.Context, body []byte, token, name string) (*http.Request, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, s.upstreamURL, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Authorization", "Bearer "+token)
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "application/json, text/event-stream")
	if name != "" {
		req.Header.Set("Mcp-Name", name)
	}
	return req, nil
}

// Only local tools call this function. Keep the raw response and transport
// errors private: they can include signed links, code, or notebook inputs.
// A failed call never triggers a second submission.
func (s *proxyServer) callKaggle(ctx context.Context, name string, request any) (map[string]any, error) {
	key, err := os.ReadFile(s.resolveTokenPath())
	token := strings.TrimSpace(string(key))
	if err != nil || token == "" {
		return nil, errors.New("token_unavailable")
	}
	const rpcID = "kaggle-proxy"
	body, err := json.Marshal(map[string]any{
		"jsonrpc": "2.0", "id": rpcID, "method": "tools/call",
		"params": map[string]any{"name": name, "arguments": map[string]any{"request": request}},
	})
	if err != nil || len(body) >= maxRequestBodyBytes {
		return nil, errors.New("invalid_upstream_request")
	}
	req, err := s.upstreamRequest(ctx, body, token, name)
	if err != nil {
		return nil, errors.New("invalid_upstream_request")
	}
	req.Header.Set("Mcp-Method", "tools/call")
	resp, err := s.httpClient.Do(req)
	if err != nil {
		return nil, errors.New("upstream_unavailable")
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK && name != modelFileTool {
		return nil, errors.New("upstream_http_" + strconv.Itoa(resp.StatusCode))
	}
	data, err := io.ReadAll(io.LimitReader(resp.Body, maxResponseBodyBytes))
	if err != nil || len(data) >= maxResponseBodyBytes {
		return nil, errors.New("upstream_unreadable")
	}
	raw, ok := extractJSONRPCPayload(resp.Header.Get("Content-Type"), data)
	var envelope struct {
		ID     string          `json:"id"`
		Error  json.RawMessage `json:"error"`
		Result struct {
			IsError bool `json:"isError"`
		} `json:"result"`
	}
	valid := ok && json.Unmarshal(raw, &envelope) == nil && envelope.ID == rpcID
	if valid && (envelope.Error != nil || envelope.Result.IsError) {
		switch name {
		case modelFileTool, "list_model_variations", "list_models":
			if kind := modelErrorKind(raw); kind != "" {
				return nil, errors.New(kind)
			}
		case "save_notebook":
			if msg := upstreamErrorKind(raw, batchLimitMessage); msg != "" {
				return nil, errors.New(msg)
			}
			if modelErrorKind(raw) == consentRequired {
				return nil, errors.New(saveConsentRequired)
			}
		}
	}
	if resp.StatusCode != http.StatusOK {
		return nil, errors.New("upstream_http_" + strconv.Itoa(resp.StatusCode))
	}
	if !valid || envelope.Error != nil {
		return nil, errors.New("upstream_rpc_error")
	}
	obj := contentObject(raw, "application/json")
	if obj == nil {
		return nil, errors.New("upstream_tool_error")
	}
	if name == modelFileTool {
		if kind := modelErrorText(obj["error"]); kind != "" {
			return nil, errors.New(kind)
		}
		if obj["error"] != nil {
			return nil, errors.New("upstream_tool_error")
		}
	}
	return obj, nil
}

func proxyIdentity() map[string]string {
	return map[string]string{"name": "kaggle-mcp-proxy", "version": version}
}

// "complete" is the wire discriminator for the MCP call, independent of
// scheduler state. Modern clients require it, legacy clients ignore it.
func stampResult(result map[string]any) {
	result["resultType"] = "complete"
	meta, ok := result["_meta"].(map[string]any)
	if !ok {
		meta = make(map[string]any)
		result["_meta"] = meta
	}
	meta["io.modelcontextprotocol/serverInfo"] = proxyIdentity()
}

func identifyProxy(data []byte, ct string) ([]byte, bool) {
	raw, ok := extractJSONRPCPayload(ct, data)
	var obj map[string]any
	if !ok || decodeNumbers(raw, &obj) != nil {
		return nil, false
	}
	result, ok := obj["result"].(map[string]any)
	if !ok {
		return nil, false
	}
	if _, modern := result["supportedVersions"]; modern {
		stampResult(result)
	} else {
		result["serverInfo"] = proxyIdentity()
	}
	advertiseSkill(result)
	original, _ := result["instructions"].(string)
	result["instructions"] = strings.TrimSpace(bridgeInstructions + "\n" + original)
	out, err := json.Marshal(obj)
	return out, err == nil
}

// Protobuf can serialize the default enum value as {}. Only substitute an
// actual CLI observation, never infer QUEUED. Unknown labels must not silently
// select the latest version.
func (s *proxyServer) emptyStatusFallback(ctx context.Context, w http.ResponseWriter, m message, data []byte, ct string) bool {
	obj := contentObject(data, ct)
	if obj == nil || len(obj) != 0 {
		return false
	}
	var a struct {
		Request struct {
			User       string `json:"userName"`
			Slug       string `json:"kernelSlug"`
			Version    string `json:"versionLabel"`
			Nullable   string `json:"versionLabelNullable"`
			HasVersion *bool  `json:"hasVersionLabel"`
		} `json:"request"`
	}
	if json.Unmarshal(m.Params.Arguments, &a) != nil {
		return false
	}
	r := a.Request
	ref := r.User + "/" + r.Slug
	if strings.Count(ref, "/") != 1 || !kernelRef.MatchString(ref) {
		return false
	}
	if r.Version != "" && r.Nullable != "" && r.Version != r.Nullable {
		return false
	}
	label := r.Version
	if label == "" {
		label = r.Nullable
	}
	if r.HasVersion != nil && *r.HasVersion != (label != "") {
		return false
	}
	if label != "" {
		if !strings.HasPrefix(label, "v") {
			return false
		}
		ref += "/" + label[1:]
		if !kernelRef.MatchString(ref) {
			return false
		}
	}
	status, failure := s.kernelStatus(ctx, ref)
	if failure != nil || status.SchedulerStatus == "UNKNOWN" {
		return false
	}
	replyJSON(w, m.ID, map[string]any{
		"status": status.SchedulerStatus, "source": status.Source, "kernel": ref,
		"upstream_status": obj, "terminal": status.Terminal, "uncertainty": status.Uncertainty,
		"application_status": status.ApplicationStatus, "application_verified": false,
	}, false)
	return true
}

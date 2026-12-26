package main

import (
	_ "embed"
	"encoding/json"
	"net/http"
	"strings"
)

// SEP-2640. Only the reviewed files below can be read. No caller-provided
// URI is ever resolved against the host filesystem or an external server.
const (
	skillsExtension = "io.modelcontextprotocol/skills"
	skillName       = "kaggle-experiments"
	skillRoot       = "skill://" + skillName + "/"
	skillURI        = skillRoot + "SKILL.md"
	measurementsURI = skillRoot + "references/measurements.md"
)

//go:embed skills/kaggle-experiments/SKILL.md
var workflow string

//go:embed skills/kaggle-experiments/references/measurements.md
var measurements string

type skillFile struct {
	uri, name, description, text string
}

// This skill has two single-line, plain YAML fields. Tests check the entire
// frontmatter and all embedded file names against the published manifest.
func skillFiles() []skillFile {
	_, rest, _ := strings.Cut(workflow, "\ndescription: ")
	description, _, _ := strings.Cut(rest, "\n")
	return []skillFile{
		{skillURI, skillName, description, workflow},
		{measurementsURI, "measurements.md", "Observed Kaggle startup, accelerator use, grades, private inputs and Git transfer.", measurements},
	}
}

func (f skillFile) resource() map[string]any {
	return map[string]any{"uri": f.uri, "name": f.name, "description": f.description, "mimeType": "text/markdown", "size": len(f.text)}
}

func (f skillFile) fingerprint() map[string]any {
	return map[string]any{"uri": f.uri, "digest": "sha256:" + digest([]byte(f.text)), "size": len(f.text)}
}

func skillEntry() map[string]any {
	files := skillFiles()
	manifest := make([]map[string]any, 0, len(files))
	for _, file := range files {
		manifest = append(manifest, file.fingerprint())
	}
	return map[string]any{"uri": skillURI, "frontmatter": map[string]string{"name": skillName, "description": files[0].description}, "resources": manifest}
}

func advertiseSkill(result map[string]any) {
	caps, ok := result["capabilities"].(map[string]any)
	if !ok {
		caps = map[string]any{}
		result["capabilities"] = caps
	}
	if caps["resources"] == nil {
		caps["resources"] = map[string]any{}
	}
	extensions, ok := caps["extensions"].(map[string]any)
	if !ok {
		extensions = map[string]any{}
		caps["extensions"] = extensions
	}
	extensions[skillsExtension] = map[string]any{}
}

func skillResponse(w http.ResponseWriter, m message, result map[string]any) {
	stampResult(result)
	result["ttlMs"] = 0
	result["cacheScope"] = "public"
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]any{"jsonrpc": "2.0", "id": m.ID, "result": result})
}

// The proxy owns the skills extension. Preserve unrelated Kaggle resource
// traffic, including any continuation cursors, in the upstream handlers.
func serveSkill(w http.ResponseWriter, m message, raw []byte) bool {
	if m.Method != "skills/list" && m.Method != "skills/get" && m.Method != "resources/read" {
		return false
	}
	var envelope struct {
		Params map[string]json.RawMessage `json:"params"`
	}
	ok := json.Unmarshal(raw, &envelope) == nil
	fields := envelope.Params
	var uri string
	if v, exists := fields["uri"]; exists {
		ok = ok && json.Unmarshal(v, &uri) == nil
	}
	if m.Method == "resources/read" && !strings.HasPrefix(strings.ToLower(uri), skillRoot) &&
		!strings.EqualFold(uri, strings.TrimSuffix(skillRoot, "/")) {
		return false
	}
	invalid := func() bool {
		writeJSONRPCError(w, http.StatusOK, m.ID, -32602, "Invalid skill parameters or unknown resource", nil)
		return true
	}
	if !ok || !validObject(raw) {
		return invalid()
	}
	for name := range fields {
		if name == "_meta" {
			continue
		}
		if m.Method == "skills/list" || name != "uri" {
			return invalid()
		}
	}
	switch m.Method {
	case "skills/list":
		skillResponse(w, m, map[string]any{"skills": []any{skillEntry()}})
	case "skills/get":
		if uri != skillURI {
			return invalid()
		}
		skillResponse(w, m, map[string]any{"skill": skillEntry()})
	case "resources/read":
		for _, file := range skillFiles() {
			if uri == file.uri {
				content := map[string]any{"uri": file.uri, "mimeType": "text/markdown", "text": file.text}
				skillResponse(w, m, map[string]any{"contents": []any{content}})
				return true
			}
		}
		return invalid()
	}
	return true
}

func addSkillResources(data []byte, ct string) ([]byte, bool) {
	raw, ok := extractJSONRPCPayload(ct, data)
	var obj map[string]any
	if !ok || decodeNumbers(raw, &obj) != nil {
		return nil, false
	}
	result, ok := obj["result"].(map[string]any)
	if !ok {
		return nil, false
	}
	resources, ok := result["resources"].([]any)
	if !ok {
		return nil, false
	}
	seen := make(map[string]bool)
	for _, entry := range resources {
		if r, ok := entry.(map[string]any); ok {
			if uri, ok := r["uri"].(string); ok {
				seen[uri] = true
			}
		}
	}
	for _, f := range skillFiles() {
		if !seen[f.uri] {
			resources = append(resources, f.resource())
		}
	}
	result["resources"] = resources
	if result["resultType"] == "complete" {
		stampResult(result)
		result["ttlMs"] = 0
	}
	out, err := json.Marshal(obj)
	return out, err == nil
}

// A cached client may still lack local_experiment_guide and Skills support.
// Only advertise fixed public references. Never build links from a model,
// a notebook, the caller's input or a worker report.
func experimentGuideLink() map[string]any {
	return map[string]any{
		"tool":           experimentGuideTool["name"],
		"topics":         []string{"workflow", "measurements"},
		"skill_uri":      skillURI,
		"repository_url": "https://github.com/TakashiSasaki/kaggle-mcp-proxy/blob/main/skills/kaggle-experiments/SKILL.md",
	}
}

// Tools-only hosts can read the same material without an extension client.
var experimentGuideTool = map[string]any{
	"name":        "local_experiment_guide",
	"description": "Read the built-in Kaggle experiment skill without spending quota. Start with workflow for private inputs, batch recovery, interactive Jupyter cleanup and Git branches. Use measurements for T4, TPU and model grades. One Glimmer load served six tasks in batch and seven in a separate interactive trial. Weekly quota does not guarantee availability. COMPLETE still requires output verification. Identical to the files of " + skillURI + ".",
	"inputSchema": map[string]any{"type": "object", "additionalProperties": false, "properties": map[string]any{
		"topic": map[string]any{"type": "string", "enum": []string{"workflow", "measurements"}, "description": "Default workflow. Choose measurements for dated observations. Check the returned topic."}}},
	"annotations": map[string]any{"readOnlyHint": true, "openWorldHint": false, "idempotentHint": true, "destructiveHint": false},
}

func experimentGuide(w http.ResponseWriter, m message) {
	var a struct {
		Topic string `json:"topic"`
	}
	a.Topic = "workflow"
	if len(m.Params.Arguments) == 0 {
		m.Params.Arguments = json.RawMessage("{}")
	}
	if !strictArguments(m, &a) || (a.Topic != "workflow" && a.Topic != "measurements") {
		toolFailure(w, m, "invalid_arguments", "Use topic workflow or measurements.")
		return
	}
	files := skillFiles()
	file := files[0]
	if a.Topic == "measurements" {
		file = files[1]
	}
	data := file.fingerprint()
	data["topic"] = a.Topic
	data["text"] = file.text
	replyJSON(w, m.ID, data, false)
}

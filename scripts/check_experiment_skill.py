"""Compare the local bridge's two skill transports against this checkout."""

import argparse
import hashlib
import http.client
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "skills" / "kaggle-experiments"
URI = "skill://kaggle-experiments/"
ENTRY = URI + "SKILL.md"
EXTENSION = "io.modelcontextprotocol/skills"
CLIENT = dict(name="kaggle-skill-check", version="1")
MODERN = "2026-07-28"


def require(value):
    if not value:
        raise ValueError("Skill discovery or integrity check failed")


def check(port, modern):
    def call(method, **params):
        headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
        if modern:
            params["_meta"] = {"io.modelcontextprotocol/protocolVersion": MODERN,
                               "io.modelcontextprotocol/clientInfo": CLIENT,
                               "io.modelcontextprotocol/clientCapabilities": {"extensions": {EXTENSION: {}}}}
            headers.update({"MCP-Protocol-Version": MODERN, "Mcp-Method": method})
            if "name" in params or "uri" in params:
                headers["Mcp-Name"] = params.get("name", params.get("uri"))
        data = json.dumps(dict(jsonrpc="2.0", id=7, method=method, params=params))
        client = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        try:
            client.request("POST", "/mcp", data, headers)
            response = client.getresponse()
            require(response.status == 200)
            raw = response.read().decode()
        finally:
            client.close()
        obj = json.loads(next((x[5:] for x in raw.splitlines() if x.startswith("data:")), raw))
        require(obj["id"] == 7 and "result" in obj)
        result = obj["result"]
        if modern:
            require(result["resultType"] == "complete")
        return result

    if modern:
        init = call("server/discover")
        require(MODERN in init["supportedVersions"])
    else:
        init = call("initialize", protocolVersion="2025-06-18", clientInfo=CLIENT, capabilities={})
    caps = init["capabilities"]
    require("resources" in caps and EXTENSION in caps["extensions"] and ENTRY in init["instructions"])
    resources = {r["uri"]: r for r in call("resources/list")["resources"]}
    listing = call("skills/list")
    entry, = [s for s in listing["skills"] if s["uri"] == ENTRY]
    one = call("skills/get", uri=ENTRY)
    require(entry == one["skill"] and entry["frontmatter"]["name"] == ROOT.name)
    for result in (listing, one):
        require(result["ttlMs"] == 0 and result["cacheScope"] == "public")
    expected = {"SKILL.md": "workflow", "references/measurements.md": "measurements"}
    require(len(entry["resources"]) == len(expected))
    for filename, topic in expected.items():
        uri = URI + filename
        require(resources[uri]["mimeType"] == "text/markdown")
        record, = [r for r in entry["resources"] if r["uri"] == uri]
        item, = call("resources/read", uri=uri)["contents"]
        require(item["uri"] == uri and item["mimeType"] == "text/markdown")
        result = call("tools/call", name="local_experiment_guide", arguments={"topic": topic})
        guide = result["structuredContent"]
        raw = (ROOT / filename).read_bytes()
        require(not result.get("isError") and guide["topic"] == topic and guide["uri"] == uri)
        require(item["text"].encode() == guide["text"].encode() == raw)
        require(len(raw) == record["size"] == guide["size"] == resources[uri]["size"])
        require("sha256:" + hashlib.sha256(raw).hexdigest() == record["digest"] == guide["digest"])
        print(MODERN if modern else "2025-06-18", topic, len(raw), record["digest"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8791)
    args = parser.parse_args()
    check(args.port, False)
    check(args.port, True)

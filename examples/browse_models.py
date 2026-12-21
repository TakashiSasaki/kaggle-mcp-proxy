# /// script
# requires-python = ">=3.11"
# dependencies = ["mcp==2.3.0"]
# ///
"""Read one bounded page of Kaggle model metadata from the loopback bridge."""

import argparse
import asyncio
import json
import sys

URL = "http://127.0.0.1:8791/mcp"
TOOL = "local_model_catalog"


def arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", help="Publisher slug, e.g. qwen-lm")
    parser.add_argument("--search", help="Text search, possibly fuzzy")
    parser.add_argument("--sort-by", help="Case-sensitive, e.g. DownloadCount or PublishTime")
    parser.add_argument("--model", help="Exact owner/model from a search result")
    parser.add_argument("--model-source", help="Exact versioned model_source for file access")
    parser.add_argument("--page-size", type=int, help="1 to 10 items, default 5")
    parser.add_argument("--page-token", help="Pass the previous next_page_token unchanged")
    return {k: v for k, v in vars(parser.parse_args(argv)).items() if v is not None}


def parse_reply(reply):
    """The SDK can expose both representations. Emit a single short JSON object."""
    data = reply.structured_content
    if not isinstance(data, dict) or (reply.is_error and "error_kind" not in data):
        text = reply.content[0].text
        if len(text.encode()) > 8192:
            raise ValueError("Overlong reply")
        data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("Invalid model response")
    encoded = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if len(encoded.encode()) > 8192:
        raise ValueError("Overlong reply")
    kind = data.get("error_kind")
    if reply.is_error or kind:
        return (4 if kind == "model_consent_required" else 2), encoded
    if not any(isinstance(data.get(k), list) for k in ("models", "variations", "files")):
        raise ValueError("Missing catalog page")
    return 0, encoded


async def read_page(args):
    from mcp import Client

    async with Client(URL, read_timeout_seconds=30) as client:
        return parse_reply(await client.call_tool(TOOL, args))


def main(argv):
    args = arguments(argv)
    try:
        code, payload = asyncio.run(read_page(args))
    except Exception:
        # Never echo a transport exception, model card or credentials.
        code, payload = 2, '{"error_kind":"catalog_unavailable","error":"Check local_model_catalog and the bridge connection."}'
    print(payload)
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

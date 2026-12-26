"""Isolated Kaggle CLI entry point for short live SSE messages."""
import sys

from kaggle.cli import main
from requests import Response

original_lines = Response.iter_lines


def prompt_lines(response, *args, **kwargs):
    if not args and response.headers.get("Content-Type", "").lower().startswith("text/event-stream"):
        # The default 512-byte read can delay a few short stages until EOF.
        kwargs["chunk_size"] = 1
        response.encoding = "utf-8"
    return original_lines(response, *args, **kwargs)


Response.iter_lines = prompt_lines
sys.exit(main())

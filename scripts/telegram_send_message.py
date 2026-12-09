#!/usr/bin/env python3
"""Send one text message through the configured Telegram Bot API credentials."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import socket
import stat
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any


DEFAULT_ENV_FILE = Path.home() / ".config" / "telegram" / "oci_arm_codex.env"
MAX_MESSAGE_CHARS = 4096
EXIT_CONFIG_OR_INPUT = 2
EXIT_TELEGRAM_REJECTED = 3
EXIT_NETWORK_OR_UNKNOWN_DELIVERY = 4
EXIT_BAD_RESPONSE = 5


def load_env_file(path: Path) -> dict[str, str]:
    try:
        if not path.is_file():
            raise RuntimeError(f"credential file not found: {path}")
        mode = stat.S_IMODE(path.stat().st_mode)
        if mode & 0o077:
            raise RuntimeError(f"credential file is too permissive (use chmod 600): {path}")
        contents = path.read_text(encoding="utf-8")
    except RuntimeError:
        raise
    except OSError as exc:
        raise RuntimeError(f"could not read credential file: {path}") from exc

    values: dict[str, str] = {}
    for line_number, raw_line in enumerate(contents.splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise RuntimeError(f"invalid credential file line {line_number}")
        key, raw_value = line.split("=", 1)
        key = key.strip()
        if key not in {"TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"}:
            continue
        try:
            parsed = shlex.split(raw_value, comments=False, posix=True)
        except ValueError as exc:
            raise RuntimeError(f"invalid credential file line {line_number}") from exc
        if len(parsed) != 1:
            raise RuntimeError(f"invalid credential file line {line_number}")
        values[key] = parsed[0]
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Send a text message via Telegram Bot API")
    parser.add_argument("message", nargs="?", help="message text; read stdin when omitted")
    parser.add_argument("--file", type=Path, help="read the message text from a UTF-8 file")
    parser.add_argument("--chat-id", help="override TELEGRAM_CHAT_ID for this send")
    return parser.parse_args()


def get_message(args: argparse.Namespace) -> str:
    if args.message is not None and args.file is not None:
        raise RuntimeError("use either message text or --file, not both")
    if args.file is not None:
        try:
            message = args.file.read_text(encoding="utf-8")
        except OSError as exc:
            raise RuntimeError(f"could not read message file: {args.file}") from exc
    elif args.message is not None:
        message = args.message
    elif not sys.stdin.isatty():
        try:
            message = sys.stdin.read()
        except OSError as exc:
            raise RuntimeError("could not read message from stdin") from exc
    else:
        raise RuntimeError("message text is required")

    if not message:
        raise RuntimeError("message text must not be empty")
    if len(message) > MAX_MESSAGE_CHARS:
        raise RuntimeError(f"message is too long (maximum {MAX_MESSAGE_CHARS} characters)")
    return message


def redact(text: str, token: str, chat_id: str) -> str:
    """Prevent credentials from appearing in diagnostics from a library or API."""
    redacted = text.replace(token, "[REDACTED_TOKEN]") if token else text
    return redacted.replace(chat_id, "[REDACTED_CHAT_ID]") if chat_id else redacted


def decode_json(raw: bytes) -> dict[str, Any] | None:
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def request_api(token: str, chat_id: str, message: str) -> tuple[int, dict[str, Any] | None, str | None]:
    payload = urllib.parse.urlencode({"chat_id": chat_id, "text": message}).encode("utf-8")
    request = urllib.request.Request(
        f"https://api.telegram.org/bot{token}/sendMessage",
        data=payload,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return getattr(response, "status", 200), decode_json(response.read()), None
    except urllib.error.HTTPError as exc:
        try:
            raw = exc.read()
        except OSError:
            raw = b""
        return exc.code, decode_json(raw), None
    except (TimeoutError, socket.timeout) as exc:
        return 0, None, f"request timed out: {exc}"
    except urllib.error.URLError as exc:
        return 0, None, f"network error: {exc.reason}"
    except OSError as exc:
        return 0, None, f"connection error: {exc}"


def report_api_error(status: int, result: dict[str, Any], token: str, chat_id: str) -> int:
    error_code = result.get("error_code")
    description = redact(str(result.get("description", "unknown Telegram API error")), token, chat_id)

    if error_code == 401 or status == 401:
        print("Telegram authentication error: the bot token was rejected.", file=sys.stderr)
        return EXIT_TELEGRAM_REJECTED
    if error_code == 429 or status == 429:
        parameters = result.get("parameters")
        retry_after = parameters.get("retry_after") if isinstance(parameters, dict) else None
        suffix = f" Retry after {retry_after} seconds." if retry_after is not None else ""
        print(f"Telegram rate limit: {description}.{suffix}", file=sys.stderr)
        return EXIT_TELEGRAM_REJECTED
    if status >= 500:
        print(f"Telegram server error (HTTP {status}); delivery status is unknown.", file=sys.stderr)
        return EXIT_NETWORK_OR_UNKNOWN_DELIVERY

    code_text = f" (error_code={error_code})" if error_code is not None else ""
    print(f"Telegram rejected the request{code_text}: {description}", file=sys.stderr)
    return EXIT_TELEGRAM_REJECTED


def main() -> int:
    try:
        args = parse_args()
        env_path = Path(os.environ.get("TELEGRAM_ENV_FILE", DEFAULT_ENV_FILE)).expanduser()
        config = load_env_file(env_path)
        token = config.get("TELEGRAM_BOT_TOKEN", "")
        chat_id = args.chat_id or config.get("TELEGRAM_CHAT_ID", "")
        message = get_message(args)
        if not token or token.startswith("REPLACE_WITH_"):
            raise RuntimeError("TELEGRAM_BOT_TOKEN is not configured")
        if any(character.isspace() for character in token):
            raise RuntimeError("TELEGRAM_BOT_TOKEN contains whitespace")
        if not chat_id or chat_id.startswith("REPLACE_WITH_"):
            raise RuntimeError("TELEGRAM_CHAT_ID is not configured")
    except (RuntimeError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EXIT_CONFIG_OR_INPUT

    status, result, transport_error = request_api(token, chat_id, message)
    if transport_error is not None:
        print(f"{redact(transport_error, token, chat_id)} Delivery status is unknown; not retrying automatically.", file=sys.stderr)
        return EXIT_NETWORK_OR_UNKNOWN_DELIVERY
    if result is None:
        if status >= 500:
            print(f"Telegram server error (HTTP {status}); delivery status is unknown.", file=sys.stderr)
            return EXIT_NETWORK_OR_UNKNOWN_DELIVERY
        print(f"Telegram returned an invalid response (HTTP {status}); delivery status is unknown.", file=sys.stderr)
        return EXIT_BAD_RESPONSE
    if not result.get("ok"):
        return report_api_error(status, result, token, chat_id)

    api_result = result.get("result")
    if not isinstance(api_result, dict) or "message_id" not in api_result:
        print("Telegram returned a successful but unexpected response.", file=sys.stderr)
        return EXIT_BAD_RESPONSE
    print(f"Sent Telegram message (message_id={api_result['message_id']})")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted; delivery status is unknown.", file=sys.stderr)
        raise SystemExit(EXIT_NETWORK_OR_UNKNOWN_DELIVERY)

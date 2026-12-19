"""Minimal non-streaming client for Agentic API."""

import json
import os
from dataclasses import dataclass
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


class GatewayError(Exception):
    pass


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


@dataclass(frozen=True)
class Gateway:
    base_url: str
    timeout: int = 300

    def __post_init__(self):
        url = urlsplit(self.base_url)
        if (url.scheme not in ("http", "https") or not url.hostname or url.username is not None
                or url.query or url.fragment or not url.path.rstrip("/").endswith("/v1")):
            raise ValueError("Use an HTTP(S) base URL ending in /v1 with no embedded credentials")

    def post(self, route: str, payload: dict) -> dict:
        url = f"{self.base_url.rstrip('/')}/{route}"
        request = Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
        if key := os.environ.get("AGENTIC_API_KEY"):
            request.add_unredirected_header("Authorization", f"Bearer {key}")
        # A timed-out request might already be generating. Never retry it implicitly.
        try:
            with build_opener(_NoRedirect).open(request, timeout=self.timeout) as response:
                data = json.load(response)
        except HTTPError as exc:
            raise GatewayError(f"{route} returned HTTP {exc.code}") from exc
        except (OSError, ValueError, HTTPException) as exc:
            raise GatewayError(f"{route} failed ({type(exc).__name__})") from exc
        if not isinstance(data, dict) or not isinstance(data.get("id"), str) or not data["id"]:
            raise GatewayError(f"Missing {route} ID")
        return data


def answer_text(response: dict) -> str:
    """Ignore reasoning, tool output and all non-assistant items."""
    chunks = []
    output = response.get("output")
    if not isinstance(output, list):
        return ""
    for item in output:
        if not isinstance(item, dict) or item.get("type") != "message" or item.get("role") != "assistant":
            continue
        content = item.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if (isinstance(part, dict) and part.get("type") == "output_text"
                    and isinstance(part.get("text"), str)):
                chunks.append(part["text"])
    return "".join(chunks)

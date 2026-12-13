"""Minimal client for a user-configured Chat Completions tool-calling endpoint."""

import json
from urllib import error, request
from urllib.parse import urlparse


class ChatClient:
    def __init__(self, base_url: str, model: str, api_key: str = "", timeout: float = 90):
        parsed = urlparse(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
            raise ValueError("Provide an http(s) API base URL without embedded credentials")
        if api_key and parsed.scheme != "https" and parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("Authenticated remote endpoints require HTTPS")
        if not model:
            raise ValueError("A model name is required")
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    def complete(self, messages, tools):
        payload = {
            "model": self.model, "messages": messages,
            "tools": tools, "tool_choice": "auto",
            "temperature": 0, "max_tokens": 1024,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        http_request = request.Request(self.url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        try:
            with request.urlopen(http_request, timeout=self.timeout) as response:
                body = response.read(4_000_001)
        except error.HTTPError as exc:
            raise RuntimeError(f"Model API returned HTTP {exc.code}") from exc
        except error.URLError as exc:
            raise RuntimeError("Model API connection failed; check the service address and network") from exc
        if len(body) > 4_000_000:
            raise RuntimeError("Model API response exceeded the supported size")
        result = json.loads(body)
        message = result["choices"][0]["message"]
        if not isinstance(message, dict):
            raise RuntimeError("Model API returned an invalid assistant message")
        return message, result.get("usage", {})

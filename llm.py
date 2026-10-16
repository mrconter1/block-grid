"""Minimal OpenRouter client (OpenAI-compatible chat completions with tools)."""

import json
import os
import urllib.error
import urllib.request

API_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "anthropic/claude-sonnet-5.5"


def load_env(path):
    """Read KEY=VALUE lines into os.environ (existing variables win)."""
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
    except FileNotFoundError:
        pass


class LLMError(Exception):
    pass


def complete(messages, tools=None, model=None, max_tokens=4000, timeout=180):
    """One blocking chat completion. Returns the assistant message dict."""
    api_key = os.environ.get("OPENROUTER_API_KEY", "")
    if not api_key:
        raise LLMError("No OPENROUTER_API_KEY. Put it in block-grid/.env")
    payload = {
        "model": model or os.environ.get("BLOCK_GRID_MODEL", DEFAULT_MODEL),
        "max_tokens": max_tokens,
        "messages": messages,
    }
    if tools:
        payload["tools"] = tools
    req = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "X-Title": "Block Grid",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        try:
            body = json.loads(body)["error"]["message"]
        except Exception:
            pass
        raise LLMError(f"HTTP {e.code}: {body}") from None
    except (urllib.error.URLError, TimeoutError) as e:
        raise LLMError(f"{type(e).__name__}: {e}") from None
    if "error" in data:
        raise LLMError(data["error"].get("message", str(data["error"])))
    return data["choices"][0]["message"]

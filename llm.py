"""Minimal OpenRouter client (OpenAI-compatible chat completions with tools)."""

import json
import os
import time
import urllib.error
import urllib.request

import gamelog

log = gamelog.get("llm")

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
    payload["usage"] = {"include": True}  # OpenRouter adds tokens and cost to the response
    started = time.perf_counter()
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
        log.error("%s failed after %.1f s: HTTP %s: %s", payload["model"], time.perf_counter() - started, e.code, body)
        raise LLMError(f"HTTP {e.code}: {body}") from None
    except (urllib.error.URLError, TimeoutError) as e:
        log.error("%s failed after %.1f s: %s: %s", payload["model"], time.perf_counter() - started,
                  type(e).__name__, e)
        raise LLMError(f"{type(e).__name__}: {e}") from None
    if "error" in data:
        log.error("%s returned an error: %s", payload["model"], data["error"])
        raise LLMError(data["error"].get("message", str(data["error"])))
    usage = data.get("usage") or {}
    log.info("%s %.1f s, %s prompt + %s completion tokens (%s cached), $%.4f",
             data.get("model", payload["model"]), time.perf_counter() - started,
             usage.get("prompt_tokens"), usage.get("completion_tokens"),
             (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0), usage.get("cost") or 0)
    return data["choices"][0]["message"]

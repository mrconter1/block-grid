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


def complete(messages, tools=None, model=None, max_tokens=4000, timeout=180, on_tool_call=None):
    """One chat completion. Returns the assistant message dict. With on_tool_call, the answer is
    streamed and on_tool_call(call) runs for each tool call the moment its arguments are complete,
    while the model is still writing the rest (so a say() before a long program is heard early)."""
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
    if on_tool_call:
        payload["stream"] = True
    if on_tool_call:
        payload["stream"] = True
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
            data = _read_stream(resp, on_tool_call) if on_tool_call else json.loads(resp.read().decode("utf-8"))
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


def _read_stream(resp, on_tool_call):
    """Assemble a streamed (server-sent events) answer into the shape of a normal response,
    calling on_tool_call for every tool call as soon as the next one starts or the stream ends."""
    content, calls, done, usage, model, error = [], [], 0, None, None, None

    def finish_upto(n):
        nonlocal done
        while done < n:
            on_tool_call(calls[done])
            done += 1

    for raw in resp:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue   # keep-alive comments
        chunk = line[5:].strip()
        if chunk == "[DONE]":
            break
        event = json.loads(chunk)
        if "error" in event:
            error = event["error"]
            break
        model = event.get("model", model)
        usage = event.get("usage") or usage
        for choice in event.get("choices", []):
            delta = choice.get("delta") or {}
            if delta.get("content"):
                content.append(delta["content"])
            for tc in delta.get("tool_calls") or []:
                i = tc.get("index", len(calls) - 1 if calls else 0)
                if i >= len(calls):
                    finish_upto(len(calls))   # a new call starts: the ones before it are complete
                    calls.append({"id": tc.get("id") or f"call_{i}", "type": "function",
                                  "function": {"name": "", "arguments": ""}})
                fn = tc.get("function") or {}
                if tc.get("id"):
                    calls[i]["id"] = tc["id"]
                calls[i]["function"]["name"] += fn.get("name") or ""
                calls[i]["function"]["arguments"] += fn.get("arguments") or ""
    if error is not None:
        return {"error": error}
    finish_upto(len(calls))
    message = {"role": "assistant", "content": "".join(content)}
    if calls:
        message["tool_calls"] = calls
    return {"model": model, "usage": usage, "choices": [{"message": message}]}


def _read_stream(resp, on_tool_call):
    """Assemble a streamed (server-sent events) answer into the shape of a normal response,
    calling on_tool_call for every tool call as soon as the next one starts or the stream ends."""
    content, calls, done, usage, model, error = [], [], 0, None, None, None

    def finish_upto(n):
        nonlocal done
        while done < n:
            on_tool_call(calls[done])
            done += 1

    for raw in resp:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue   # keep-alive comments
        chunk = line[5:].strip()
        if chunk == "[DONE]":
            break
        event = json.loads(chunk)
        if "error" in event:
            error = event["error"]
            break
        model = event.get("model", model)
        usage = event.get("usage") or usage
        for choice in event.get("choices", []):
            delta = choice.get("delta") or {}
            if delta.get("content"):
                content.append(delta["content"])
            for tc in delta.get("tool_calls") or []:
                i = tc.get("index", len(calls) - 1 if calls else 0)
                if i >= len(calls):
                    finish_upto(len(calls))   # a new call starts: the ones before it are complete
                    calls.append({"id": tc.get("id") or f"call_{i}", "type": "function",
                                  "function": {"name": "", "arguments": ""}})
                fn = tc.get("function") or {}
                if tc.get("id"):
                    calls[i]["id"] = tc["id"]
                calls[i]["function"]["name"] += fn.get("name") or ""
                calls[i]["function"]["arguments"] += fn.get("arguments") or ""
    if error is not None:
        return {"error": error}
    finish_upto(len(calls))
    message = {"role": "assistant", "content": "".join(content)}
    if calls:
        message["tool_calls"] = calls
    return {"model": model, "usage": usage, "choices": [{"message": message}]}

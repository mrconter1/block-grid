"""Chat with a model on OpenRouter, streamed on a background thread.

The game thread owns the transcript. The worker only pushes events onto a
queue ("delta", text) / ("done", None) / ("error", message), which the game
drains once per frame, so nothing is shared between threads but the queue.
"""

import json
import os
import queue
import threading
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


class ChatSession:
    def __init__(self, model=None):
        self.model = model or os.environ.get("BLOCK_GRID_MODEL", DEFAULT_MODEL)
        self.api_key = os.environ.get("OPENROUTER_API_KEY", "")
        self.messages = []  # [{"role": "user"|"assistant", "content": str}]
        self.events = queue.Queue()
        self.busy = False

    def send(self, text, system_prompt):
        self.messages.append({"role": "user", "content": text})
        if not self.api_key:
            self.events.put(("error", "No OPENROUTER_API_KEY. Put it in block-grid/.env"))
            return
        self.busy = True
        payload = {
            "model": self.model,
            "stream": True,
            "max_tokens": 800,
            "messages": [{"role": "system", "content": system_prompt}] + list(self.messages),
        }
        threading.Thread(target=self._stream, args=(payload,), daemon=True).start()

    def _stream(self, payload):
        req = urllib.request.Request(
            API_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "X-Title": "Block Grid",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                for raw in resp:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue  # blank lines and ": OPENROUTER PROCESSING" keep-alives
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    obj = json.loads(data)
                    if "error" in obj:
                        self.events.put(("error", obj["error"].get("message", str(obj["error"]))))
                        return
                    delta = (obj.get("choices") or [{}])[0].get("delta", {}).get("content")
                    if delta:
                        self.events.put(("delta", delta))
            self.events.put(("done", None))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")
            try:
                body = json.loads(body)["error"]["message"]
            except Exception:
                pass
            self.events.put(("error", f"HTTP {e.code}: {body}"))
        except Exception as e:  # network, timeout, bad JSON
            self.events.put(("error", f"{type(e).__name__}: {e}"))

    def poll(self):
        """Drain worker events. Returns a list of (kind, value) for the UI."""
        out = []
        while True:
            try:
                kind, value = self.events.get_nowait()
            except queue.Empty:
                return out
            if kind == "delta":
                if not self.messages or self.messages[-1]["role"] != "assistant":
                    self.messages.append({"role": "assistant", "content": ""})
                self.messages[-1]["content"] += value
            else:
                self.busy = False
                if kind == "error" and self.messages and self.messages[-1]["role"] == "user":
                    # drop the unanswered turn so the next send is a clean retry
                    self.messages.pop()
            out.append((kind, value))

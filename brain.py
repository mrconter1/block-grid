"""Claude's brain: an LLM that wakes up on events and acts through tools.

The game calls notify() when something happens (Claude hears someone, its
program finishes or fails) and update() once per frame. When there is news
and the brain is not already thinking, it sends the events plus a fresh
status (position, program, who is around, a small map) to the model on a
background thread. The model answers with tool calls, which come back to the
game thread as actions: say something, start a program, stop the program.
"""

import json
import queue
import threading
import time

import gamelog
import llm

log = gamelog.get("brain")

TOOLS = [
    {"type": "function", "function": {
        "name": "say",
        "description": "Say something out loud in the proximity chat. Everyone within earshot hears it. "
                       "This is the only way anyone hears you.",
        "parameters": {"type": "object", "properties": {
            "text": {"type": "string", "description": "What to say. Short, like chat."}},
            "required": ["text"]}}},
    {"type": "function", "function": {
        "name": "run_program",
        "description": "Start a Python program that controls your body, replacing the running one. "
                       "Programs use only the primitives described in the system prompt.",
        "parameters": {"type": "object", "properties": {
            "description": {"type": "string",
                            "description": "Caption shown under you while it runs, e.g. 'following Rasmus'."},
            "code": {"type": "string", "description": "Python source. Runs top to bottom as a script."}},
            "required": ["description", "code"]}}},
    {"type": "function", "function": {
        "name": "plan",
        "description": "Set or update your plan for a task that takes more than one program: the steps, "
                       "and which one you are on. It shows in your status on every wake and under you in "
                       "the game, so everyone can see how far you are. Call it with an empty list when the "
                       "task is done or dropped.",
        "parameters": {"type": "object", "properties": {
            "steps": {"type": "array", "items": {"type": "string"},
                      "description": "The steps, a few words each, in order. Omit to keep the current steps."},
            "current": {"type": "integer", "description": "The step you are on now, counting from 1."}}}}},
    {"type": "function", "function": {
        "name": "stop_program",
        "description": "Stop the running program. You stand still afterwards.",
        "parameters": {"type": "object", "properties": {}}}},
]

MAX_ROUNDS = 4       # model -> tools -> model ... when a tool call fails (e.g. syntax error)
MAX_HISTORY = 60     # messages kept, trimmed at event boundaries


class Brain:
    def __init__(self, system_prompt, tools=None, executors=None, check_in=5.0, name=None, where=None):
        self.system_prompt = system_prompt
        self.where = where or (lambda: "")   # () -> "you are at (x, y, z)": stamped on wakes and tool results
        self.log = gamelog.get(f"brain.{name}") if name else log
        self.tools = TOOLS + (tools or [])
        self.executors = executors or {}  # extra tool name -> fn(args) -> result string
        self.history = []
        self.pending = []
        self.actions = queue.Queue()
        self.busy = False
        self.check_in = check_in   # seconds of quiet before waking anyway; 0 = only on events
        self.last_done = time.perf_counter()
        self.retry_at, self.failures = 0.0, 0  # back-off after a failed model call
        self.plan, self.plan_step = [], 0      # the steps of the current task, and the one it is on (1..)

    def notify(self, text):
        self.log.info("event queued: %s", text.splitlines()[0] if text else text)
        self.pending.append(text)

    def update(self, status_fn):
        """Game thread, every frame: start thinking if there is news, or if it
        has been check_in seconds since the last thought finished."""
        if self.busy or time.perf_counter() < self.retry_at:
            return
        if not self.pending:
            if not self.check_in or time.perf_counter() - self.last_done < self.check_in:
                return
            events = None
        else:
            events = "\n".join(self.pending)
            self.pending = []
        self.busy = True
        threading.Thread(target=self._think, args=(events, status_fn(), self.where()), daemon=True).start()

    # --- brain thread ------------------------------------------------------------

    def _think(self, events, status, where=""):
        """History keeps only the events. The status (map, program log) goes
        into this call alone, so history stays small and never changes, and a
        check-in where nothing happened and nothing was done leaves no trace."""
        mark = len(self.history)
        stored = events or "[check-in] Nothing new. Anything you want to do or change?"
        if where:   # history keeps where each wake happened, after the status is gone
            stored = f"({where}) {stored}"
        self.log.info("%s (%d messages of history):\n%s", "wake" if events else "check-in", len(self.history),
                 gamelog.indent(stored + "\n\n" + status))
        acted = False
        try:
            self.history.append({"role": "user", "content": stored})
            for _ in range(MAX_ROUNDS):
                live = list(self.history)
                live[mark] = {"role": "user", "content": stored + "\n\n" + status}
                results = {}

                def run_now(call):   # streamed: each call acts the moment it is complete
                    results[call["id"]] = self._safe_execute(call)

                msg = llm.complete(self._with_cache_marks(live, mark), tools=self.tools, on_tool_call=run_now)
                calls = msg.get("tool_calls") or []
                cut_off = msg.pop("finish_reason", None) == "length"
                if cut_off:   # the last call never finished: drop it, and say so below
                    calls = [c for c in calls if c["id"] in results]
                if msg.get("content"):
                    self.log.info("thought:\n%s", gamelog.indent(msg["content"]))
                if not calls:
                    self.log.info("no tool calls, back to sleep")
                entry = {"role": "assistant", "content": msg.get("content") or ""}
                if calls:
                    entry["tool_calls"] = calls
                self.history.append(entry)
                if cut_off:
                    self.log.warning("answer cut off at the token limit")
                    for call in calls:
                        self.history.append({"role": "tool", "tool_call_id": call["id"], "content": results[call["id"]]})
                    self.history.append({"role": "user", "content":
                                         "[note] Your answer was cut off at the length limit, so your last tool call "
                                         "was lost. Answer again, shorter: say and plan first, then ONE short program "
                                         "for the first step only (well under 100 lines)."})
                    acted = acted or bool(calls)
                    continue
                if not calls:
                    break
                acted = True
                failed = False
                for call in calls:
                    result = results.get(call["id"]) or self._safe_execute(call)
                    failed = failed or result.startswith("error")
                    self.history.append({"role": "tool", "tool_call_id": call["id"], "content": result})
                if not failed:
                    break
            if not events and not acted:
                del self.history[mark:]  # an uneventful check-in is not worth remembering
            self._trim()
        except Exception as e:
            del self.history[mark:]  # forget the half-finished turn...
            if events:  # ...but not what happened: try again after a growing pause
                self.pending.insert(0, events)
            self.failures += 1
            delay = min(60.0, 3.0 * 2 ** (self.failures - 1))
            self.retry_at = time.perf_counter() + delay
            self.log.exception("thinking failed (%d in a row), retrying in %.0f s", self.failures, delay)
            self.actions.put(("error", f"{e} (retrying in {delay:.0f} s)"))
        else:
            self.failures = 0
        finally:
            self.last_done = time.perf_counter()
            self.busy = False

    def _safe_execute(self, call):
        try:
            return self._execute(call["function"]["name"], call["function"].get("arguments") or "{}")
        except Exception as e:  # one broken tool call must not cost the whole turn
            self.log.exception("tool %s raised", call["function"]["name"])
            return f"error: {type(e).__name__}: {e}"

    def _execute(self, name, raw_args):
        try:
            args = json.loads(raw_args)
        except json.JSONDecodeError as e:
            self.log.warning("tool %s: bad JSON arguments: %s", name, raw_args)
            return f"error: arguments are not valid JSON ({e})"
        code = args.pop("code", None) if isinstance(args, dict) else None
        self.log.info("tool %s %s%s", name, json.dumps(args, ensure_ascii=False),
                 f"\n{gamelog.indent(code)}" if code else "")
        if code is not None:
            args["code"] = code
        result = self._dispatch(name, args)
        if self.where() and name in ("run_program", "stop_program", "say") and not result.startswith("error"):
            result += f"; {self.where()}"
        if result.startswith("error"):
            self.log.warning("tool %s -> %s", name, result)
        return result

    def _dispatch(self, name, args):
        if name == "say":
            self.actions.put(("say", str(args.get("text", ""))))
            return "said"
        if name == "run_program":
            code = args.get("code", "")
            try:
                compile(code, "<program>", "exec")
            except SyntaxError as e:
                return f"error: SyntaxError line {e.lineno}: {e.msg}. The program was not started."
            self.actions.put(("run", code, str(args.get("description", "program"))[:60]))
            return "started"
        if name == "plan":
            steps = args.get("steps")
            if steps is not None:
                self.plan = [str(st)[:60] for st in steps][:12]
                self.plan_step = 1 if self.plan else 0
            if args.get("current") is not None and self.plan:
                self.plan_step = max(1, min(len(self.plan), int(args["current"])))
            return f"plan: step {self.plan_step} of {len(self.plan)}" if self.plan else "plan cleared"
        if name == "stop_program":
            self.actions.put(("stop",))
            return "stopped"
        if name in self.executors:
            try:
                return self.executors[name](args)
            except Exception as e:
                return f"error: {type(e).__name__}: {e}"
        return f"error: unknown tool {name}"

    def _with_cache_marks(self, live, mark):
        """Anthropic prompt caching through OpenRouter: mark the system prompt
        (tools come before it, so they are covered too) and the newest stored
        event before this wake. Everything up to that mark is byte-identical
        from call to call, because history never stores the status."""
        cache = {"type": "ephemeral"}
        messages = [{"role": "system",
                     "content": [{"type": "text", "text": self.system_prompt, "cache_control": cache}]}]
        last_user = max((i for i in range(mark) if live[i]["role"] == "user"), default=None)
        for i, m in enumerate(live):
            if i == last_user:
                m = {"role": "user", "content": [{"type": "text", "text": m["content"], "cache_control": cache}]}
            messages.append(m)
        return messages

    def _trim(self):
        if len(self.history) <= MAX_HISTORY:
            return
        cut = len(self.history) - MAX_HISTORY
        while cut < len(self.history) and self.history[cut]["role"] != "user":
            cut += 1
        del self.history[:cut]

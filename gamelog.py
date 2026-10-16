"""Run log: one file per run in logs/, plus logs/latest.log as a copy target.

Every part of the game logs through a child of the "bg" logger:
    bg.game   startup, seed, window
    bg.chat   everything said out loud, heard or not
    bg.brain  wakes (with the full status sent), thoughts, tool calls
    bg.llm    each model call: latency, tokens, cost
    bg.body   programs: started (with code), stopped, finished, failed
"""

import logging
import os
import time


def setup(directory):
    os.makedirs(directory, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    path = os.path.join(directory, f"block-grid_{stamp}.log")
    fmt = logging.Formatter("%(asctime)s.%(msecs)03d %(name)-9s %(message)s", "%H:%M:%S")
    root = logging.getLogger("bg")
    root.setLevel(logging.DEBUG)
    targets = [path]
    if _claim_latest(directory):  # a second game running at the same time keeps out of latest.log
        targets.append(os.path.join(directory, "latest.log"))
    for target in targets:
        handler = logging.FileHandler(target, mode="w", encoding="utf-8")
        handler.setFormatter(fmt)
        root.addHandler(handler)
    return path


_lock = None


def _claim_latest(directory):
    """True if this process may write latest.log: holds a lock on logs/.latest.lock
    for as long as it runs, so only one running game owns latest.log."""
    global _lock
    try:
        _lock = open(os.path.join(directory, ".latest.lock"), "a+")
        if os.name == "nt":
            import msvcrt
            _lock.seek(0)
            msvcrt.locking(_lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def get(name):
    return logging.getLogger(f"bg.{name}")


def indent(text, prefix="    | "):
    return "\n".join(prefix + line for line in str(text).splitlines())

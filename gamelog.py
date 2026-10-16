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
    for target in (path, os.path.join(directory, "latest.log")):
        handler = logging.FileHandler(target, mode="w", encoding="utf-8")
        handler.setFormatter(fmt)
        root.addHandler(handler)
    return path


def get(name):
    return logging.getLogger(f"bg.{name}")


def indent(text, prefix="    | "):
    return "\n".join(prefix + line for line in str(text).splitlines())

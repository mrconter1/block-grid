"""Claude's body: runs programs written by the LLM, one at a time.

A program is plain blocking Python that runs on its own thread, in lockstep
with the game. It only gets axioms, nothing higher level:

    me()                 -> (x, y), my centre in blocks
    tile(x, y)           -> "grass" | "dirt" | "sand" | "water" | "stone" | None (outside)
    others()             -> [{"name", "x", "y"}] for everyone within VIEW_RADIUS
    move(dx, dy, run=False) -> moves ONE frame in that direction, True if I moved
    wait(seconds=0)      -> stand still for that long (0 = one frame)
    say(text)            -> speak in the proximity chat
    now()                -> game time in seconds
    print(...)           -> goes to the program log the brain sees afterwards

Everything else (following, pathfinding, searching for water, circles) has
to be built from these. Each move() call parks the program thread until the
game thread has applied that frame's movement, so movement is exactly as
smooth as the player's, and a program that computes for a while just stands
still meanwhile instead of stalling the game.
"""

import ctypes
import math
import queue
import random
import threading
import traceback
from collections import deque

import gamelog
from world import CHAR_SIZE, GRID_H, GRID_W, RUN_SPEED, TILE_NAMES, WALK_SPEED

VIEW_RADIUS = 30.0
log = gamelog.get("body")


class ProgramStopped(BaseException):
    """Raised inside a program when it is replaced or stopped. BaseException so
    that a program's own `except Exception` cannot swallow it."""


class Run:
    def __init__(self, description):
        self.description = description
        self.parked = threading.Event()   # program is waiting for the game
        self.go = threading.Event()       # game has applied the request
        self.request = None
        self.result = None
        self.cancel = False
        self.finished = False
        self.started = 0.0
        self.log = deque(maxlen=40)
        self.thread = None


class Body:
    def __init__(self, character, world, name, others_fn, hear_radius):
        self.char, self.world, self.name = character, world, name
        self.others_fn = others_fn        # () -> [(name, character)] of everyone else
        self.hear_radius = hear_radius
        self.run = None
        self.game_time = 0.0
        self.said = queue.Queue()         # text the program said, drained by the game
        self.events = queue.Queue()       # ("done"|"failed", run, detail) for the brain
        self.skill_source = lambda: {}    # name -> source, filled in by the skill library

    # --- control (game thread) -------------------------------------------------

    @property
    def description(self):
        run = self.run
        return run.description if run and not run.finished else None

    def start(self, code, description):
        """Compile and start a program, replacing the current one.
        Raises SyntaxError for code that does not compile."""
        compiled = compile(code, "<program>", "exec")
        self.stop()
        run = Run(description)
        run.started = self.game_time
        run.thread = threading.Thread(target=self._main, args=(run, compiled), daemon=True)
        self.run = run
        log.info("start '%s' at (%.1f, %.1f)", description, self.char.x, self.char.y)
        run.thread.start()

    def stop(self):
        run, self.run = self.run, None
        if not run or run.finished:
            return
        log.info("stop '%s' after %.1f s at (%.1f, %.1f)", run.description, self.game_time - run.started,
                 self.char.x, self.char.y)
        run.cancel = True
        run.go.set()  # wakes it if it is parked
        if run.thread.is_alive():
            # and interrupts it if it is busy computing
            ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(run.thread.ident),
                                                       ctypes.py_object(ProgramStopped))

    def tick(self, dt, game_time):
        """Apply the program's pending request for this frame."""
        self.game_time = game_time
        run = self.run
        if not run or run.finished or not run.parked.is_set():
            return
        kind, *args = run.request
        if kind == "move":
            dx, dy, running = args
            norm = math.hypot(dx, dy)
            speed = (RUN_SPEED if running else WALK_SPEED) * dt
            run.result = norm > 0 and self.char.move(self.world, dx / norm * speed, dy / norm * speed)
        elif kind == "wait":
            if game_time < args[0]:
                return  # keep it parked
            run.result = None
        run.parked.clear()
        run.go.set()

    # --- the program's side (program thread) ------------------------------------

    def _sync(self, run, request):
        if run.cancel:
            raise ProgramStopped
        run.request = request
        run.go.clear()
        run.parked.set()
        run.go.wait()
        if run.cancel:
            raise ProgramStopped
        return run.result

    def namespace(self, run):
        body, char = self, self.char

        def me():
            return (char.x, char.y)

        def tile(x, y):
            tx, ty = math.floor(x), math.floor(y)
            if 0 <= tx < GRID_W and 0 <= ty < GRID_H:
                return TILE_NAMES[body.world[ty][tx]]
            return None

        def others():
            out = []
            for name, other in body.others_fn():
                if math.hypot(other.x - char.x, other.y - char.y) <= VIEW_RADIUS:
                    out.append({"name": name, "x": other.x, "y": other.y})
            return out

        def move(dx, dy, run=False):
            return body._sync(run_, ("move", float(dx), float(dy), bool(run)))

        def wait(seconds=0):
            return body._sync(run_, ("wait", body.game_time + max(0.0, float(seconds))))

        def say(text):
            body.said.put(str(text))

        def now():
            return body.game_time

        def log(*args, sep=" ", end="", **_):
            run_.log.append(sep.join(str(a) for a in args) + (end if end != "\n" else ""))

        run_ = run
        ns = {
            "__name__": "__program__",
            "me": me, "tile": tile, "others": others, "move": move, "wait": wait,
            "say": say, "now": now, "print": log,
            "math": math, "random": random,
            "WALK_SPEED": WALK_SPEED, "RUN_SPEED": RUN_SPEED, "WORLD_W": GRID_W, "WORLD_H": GRID_H,
            "VIEW_RADIUS": VIEW_RADIUS, "HEAR_RADIUS": self.hear_radius, "SIZE": CHAR_SIZE,
            "NAME": self.name,
        }
        # saved skills become plain functions in the same namespace
        for skill_name, source in self.skill_source().items():
            try:
                exec(compile(source, f"<skill {skill_name}>", "exec"), ns)
            except Exception as e:
                run.log.append(f"[skill {skill_name} failed to load: {type(e).__name__}: {e}]")
        return ns

    def _main(self, run, compiled):
        try:
            exec(compiled, self.namespace(run))
            if not run.cancel:
                log.info("done '%s' after %.1f s at (%.1f, %.1f)%s", run.description,
                         self.game_time - run.started, self.char.x, self.char.y,
                         f", log:\n{gamelog.indent(chr(10).join(run.log))}" if run.log else "")
                self.events.put(("done", run, None))
        except ProgramStopped:
            pass
        except BaseException as e:
            if not run.cancel:
                tb = traceback.extract_tb(e.__traceback__)
                frames = [f for f in tb if f.filename.startswith("<")]
                lines = [f'  {f.filename} line {f.lineno}, in {f.name}' for f in frames[-6:]]
                detail = "\n".join(lines + [f"{type(e).__name__}: {e}"])
                log.warning("failed '%s' after %.1f s:\n%s%s", run.description, self.game_time - run.started,
                            gamelog.indent(detail),
                            f"\n    log:\n{gamelog.indent(chr(10).join(run.log))}" if run.log else "")
                self.events.put(("failed", run, detail))
        finally:
            run.finished = True
            run.parked.set()  # never leave the game thread waiting on a dead program

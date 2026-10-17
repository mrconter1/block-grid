"""Claude's body: runs programs written by the LLM, one at a time.

A program is plain blocking Python that runs on its own thread, in lockstep
with the game. It only gets axioms, nothing higher level:

    me()                 -> (x, y, z), my centre and the height of my feet, in blocks
    block(x, y, z)       -> "grass" | "dirt" | "sand" | "water" | "stone" | None (air / outside)
    others()             -> [{"name", "x", "y", "z"}] for everyone within VIEW_RADIUS
    move(dx, dy, run=False) -> moves ONE frame horizontally in that direction; returns how far
                            I got in that direction (0.1 walking / 0.2 running when free, ~0 blocked)
    jump()               -> starts a jump if I stand on the ground (does not take a frame)
    dig(x, y, z)         -> breaks at that block for ONE frame; progress 0..1, its name when it breaks
    place(x, y, z)       -> puts the selected block in that cell (one frame); True if it worked
    items()              -> [{"kind", "x", "y", "z"}] blocks lying on the ground within VIEW_RADIUS
    inventory()          -> 36 slots, None or {"kind", "count"}; 0-8 are the item bar
    selected() / select(i) -> the selected item bar slot
    wait(seconds=0)      -> stand still for that long (0 = one frame)
    say(text)            -> speak in the proximity chat
    now()                -> game time in seconds
    print(...)           -> goes to the program log the brain sees afterwards

Everything else (following, pathfinding, climbing, searching for water,
circles) has to be built from these. There is no autojump. Each move() call parks the program thread until the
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
from world import CHAR_HEIGHT, CHAR_SIZE, GRAVITY, GRID_H, GRID_W, JUMP_SPEED, RUN_SPEED, TILE_NAMES, WALK_SPEED

VIEW_RADIUS = 60.0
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
        self.logger = gamelog.get(f"body.{name}")
        self.others_fn = others_fn        # () -> [(name, character)] of everyone else
        self.hear_radius = hear_radius
        self.run = None
        self.game_time = 0.0
        self.said = queue.Queue()         # text the program said, drained by the game
        self.events = queue.Queue()       # ("done"|"failed", run, detail) for the brain
        self.want_jump = False            # set by the program's jump(), applied by the game thread
        # the game's side of dig/place/items/inventory: set by the game, called on its thread
        # for anything that changes the world
        self.hooks = {}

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
        self.logger.info("start '%s' at (%.1f, %.1f, %.1f)", description, self.char.x, self.char.y, self.char.z)
        run.thread.start()

    def stop(self):
        run, self.run = self.run, None
        if not run or run.finished:
            return
        self.logger.info("stop '%s' after %.1f s at (%.1f, %.1f)", run.description, self.game_time - run.started,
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
        if self.want_jump:
            self.want_jump = False
            self.char.jump()
        if kind == "move":
            dx, dy, running = args
            norm = math.hypot(dx, dy)
            run.result = 0.0
            if norm > 0:
                # how far it got in the direction asked for: sliding sideways along a wall
                # barely counts, so a blocked character sees ~0 instead of "moved"
                ux, uy = dx / norm, dy / norm
                speed = (RUN_SPEED if running else WALK_SPEED) * dt
                x0, y0 = self.char.x, self.char.y
                self.char.move(self.world, ux * speed, uy * speed)
                run.result = round((self.char.x - x0) * ux + (self.char.y - y0) * uy, 4)
        elif kind == "wait":
            if game_time < args[0]:
                return  # keep it parked
            run.result = None
        elif kind == "dig":
            run.result = self.hooks["dig"](args[0], dt)
        elif kind == "place":
            run.result = self.hooks["place"](args[0])
        elif kind == "call":   # anything else that changes the world runs on the game thread too
            name, call_args = args
            run.result = self.hooks[name](*call_args)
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
            return (char.x, char.y, char.z)

        def block(x, y, z):
            kind = body.world.block(math.floor(x), math.floor(y), math.floor(z))
            return None if kind is None else TILE_NAMES[kind]

        def others():
            out = []
            for name, other in body.others_fn():
                if math.hypot(other.x - char.x, other.y - char.y) <= VIEW_RADIUS:
                    out.append({"name": name, "x": other.x, "y": other.y, "z": other.z})
            return out

        def jump():
            can = char.on_ground or char.in_water   # in water it swims up / leaps out
            if can:
                body.want_jump = True
            return can

        def face(x, y):
            """Turn to look towards the point (x, y), as when talking to someone."""
            if (x - char.x) or (y - char.y):
                char.facing = math.atan2(y - char.y, x - char.x)

        def move(dx, dy, run=False):
            return body._sync(run_, ("move", float(dx), float(dy), bool(run)))

        def wait(seconds=0):
            return body._sync(run_, ("wait", body.game_time + max(0.0, float(seconds))))

        def say(text):
            body.said.put(str(text))

        def cell(x, y, z):
            return (math.floor(x), math.floor(y), math.floor(z))

        def dig(x, y, z):
            return body._sync(run_, ("dig", cell(x, y, z)))

        def place(x, y, z):
            return body._sync(run_, ("place", cell(x, y, z)))

        def items():
            return body.hooks["items"]()

        def inventory():
            return body.hooks["inventory"]()

        def selected():
            return body.hooks["selected"]()

        def recipes():
            return body.hooks["recipes"]()

        def craft(name):
            return body._sync(run_, ("call", "craft", (str(name),)))

        def use(x, y, z):
            return body._sync(run_, ("call", "use", (cell(x, y, z),)))

        def chest_items(x, y, z):
            return body._sync(run_, ("call", "chest_items", (cell(x, y, z),)))

        def chest_put(x, y, z, kind, count=1):
            return body._sync(run_, ("call", "chest_put", (cell(x, y, z), str(kind), int(count))))

        def chest_take(x, y, z, kind, count=1):
            return body._sync(run_, ("call", "chest_take", (cell(x, y, z), str(kind), int(count))))

        def select(slot):
            return body.hooks["select"](int(slot))

        def swap(i, j):
            return body._sync(run_, ("call", "swap", (int(i), int(j))))

        def now():
            return body.game_time

        def log(*args, sep=" ", end="", **_):
            run_.log.append(sep.join(str(a) for a in args) + (end if end != "\n" else ""))

        run_ = run
        ns = {
            "__name__": "__program__",
            "me": me, "block": block, "others": others, "move": move, "wait": wait, "jump": jump, "face": face,
            "dig": dig, "place": place, "items": items, "inventory": inventory,
            "selected": selected, "select": select, "swap": swap, "recipes": recipes, "craft": craft, "use": use,
            "chest_items": chest_items, "chest_put": chest_put, "chest_take": chest_take,
            "say": say, "now": now, "print": log,
            "math": math, "random": random,
            "WALK_SPEED": WALK_SPEED, "RUN_SPEED": RUN_SPEED, "WORLD_W": GRID_W, "WORLD_H": GRID_H,
            "VIEW_RADIUS": VIEW_RADIUS, "HEAR_RADIUS": self.hear_radius, "SIZE": CHAR_SIZE,
            "HEIGHT": CHAR_HEIGHT, "JUMP_HEIGHT": JUMP_SPEED ** 2 / (2 * GRAVITY),
            "NAME": self.name,
        }
        return ns

    def _main(self, run, compiled):
        try:
            exec(compiled, self.namespace(run))
            if not run.cancel:
                self.logger.info("done '%s' after %.1f s at (%.1f, %.1f)%s", run.description,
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
                self.logger.warning("failed '%s' after %.1f s:\n%s%s", run.description, self.game_time - run.started,
                            gamelog.indent(detail),
                            f"\n    log:\n{gamelog.indent(chr(10).join(run.log))}" if run.log else "")
                self.events.put(("failed", run, detail))
        finally:
            run.finished = True
            run.parked.set()  # never leave the game thread waiting on a dead program

"""Block Grid - a 3D block world with a player you can walk around, and
two Claudes (via OpenRouter) living in it. Talk in the proximity chat: whoever is
within earshot hears you.

Controls:
    WASD / arrow keys   walk
    Shift               run
    Space               jump
    Middle mouse drag   rotate the camera (or hold Ctrl and move the mouse)
    Ctrl + wheel        zoom
    Mouse wheel         step through the item bar
    Hover a block       see what it is
    Hold left click     break the block (drops are picked up by walking near)
    Right click         place the selected block against the face you point at
    1-9 / click slot    select a slot in the item bar
    E                   inventory
    T / Enter           open the chat (Enter send, Esc cancel)
    Click a Claude      open the chat
    G                   toggle grid lines
    F3                  debug stats and controls
    F4                  skip an hour ahead
    Esc                 quit
"""

import ctypes
import os
from collections import deque
import random
import sys
import time

import gamelog
import persona
from animals import COW_COLOR, spawn_cows
from body import VIEW_RADIUS, Body
from brain import Brain
from chat import HEAR_RADIUS, MUTED, ChatLog
from inventory_ui import InventoryUI
import crafting
from items import (BREAK_TIME, BUCKET, HOTBAR, WATER_BUCKET, Breaker, Drops, Inventory, breakable, drop_of, is_block,
                   name_of)
from llm import DEFAULT_MODEL, load_env
from ui import S, font
from world import (AIR, CHEST, CRAFTING_TABLE, PLANTS, CHAR_HEIGHT, CHAR_SIZE, GRID_H, GRID_W, MAX_HEIGHT, RUN_SPEED, STONE, TILE_NAMES,
                   WALK_SPEED, WATER, Character, generate_world, push_apart)

REACH = 5.0  # blocks; how far away the player can pick up and place
PLACE_INTERVAL = 1 / 3  # agents place at most 3 blocks a second
PLAYER_NAME = os.environ.get("BLOCK_GRID_PLAYER") or "Rasmus"   # your name in the world and the chat
PLAYER_COLOR = (235, 70, 60)
# the agents: name, colour, where they start relative to the middle of the world
AGENTS = [("Claude", (90, 150, 255), 3.5, 0.5), ("Ember", (240, 150, 60), -2.5, 2.5),
          ("Fern", (90, 200, 110), 0.5, 4.5), ("Iris", (170, 110, 230), -3.5, -2.5),
          ("Sol", (240, 210, 70), 2.5, -3.5)]
if os.environ.get("BLOCK_GRID_AGENTS"):   # how many of them live in the world (default all)
    AGENTS = AGENTS[:max(1, int(os.environ["BLOCK_GRID_AGENTS"]))]
HERE = os.path.dirname(os.path.abspath(__file__))
log = gamelog.get("game")
chat_log = gamelog.get("chat")


# --- window placement ---------------------------------------------------------

def middle_monitor_rect():
    """Return (x, y, w, h) of the monitor in the middle, ordered left to right."""
    if sys.platform != "win32":
        return None
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass

    rects = []

    class RECT(ctypes.Structure):
        _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long),
                    ("right", ctypes.c_long), ("bottom", ctypes.c_long)]

    callback_type = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                                       ctypes.POINTER(RECT), ctypes.c_double)

    def callback(_hmon, _hdc, rect_ptr, _data):
        r = rect_ptr.contents
        rects.append((r.left, r.top, r.right - r.left, r.bottom - r.top))
        return 1

    ctypes.windll.user32.EnumDisplayMonitors(None, None, callback_type(callback), 0)
    if not rects:
        return None
    rects.sort(key=lambda r: r[0])
    return rects[(len(rects) - 1) // 2]


# --- UI drawn on the canvas over the 3D -----------------------------------------

class Labels:
    """Name labels, status captions and tooltips, each rendered to a texture once."""

    def __init__(self, pygame, canvas):
        self.pygame, self.canvas, self.Texture = pygame, canvas, canvas.Texture
        self.status_font = font(pygame, "segoeui", 13)
        self.tooltips = {}
        self.label_font = font(pygame, "segoeui", 15, bold=True)
        self.labels = {}
        self.statuses = {}

    @staticmethod
    def settle(rect, placed, up):
        """Move `rect` up (or down) until it overlaps nothing already placed, then place it."""
        if placed is None:
            return rect
        moved = True
        while moved:
            moved = False
            for other in placed:
                if rect.colliderect(other):
                    if up:
                        rect.bottom = other.top - S(2)
                    else:
                        rect.top = other.bottom + S(2)
                    moved = True
        placed.append(rect)
        return rect

    def draw_label(self, text, cx, bottom, placed=None):
        """Name label centred over cx with its bottom near `bottom`, moved up past labels already
        placed on screen. Returns its top edge."""
        tex = self.labels.get(text)
        if tex is None:
            surf = self.label_font.render(text, True, (255, 255, 255))
            box = self.pygame.Surface((surf.get_width() + S(12), surf.get_height() + S(2)), self.pygame.SRCALPHA)
            box.fill((0, 0, 0, 150))
            box.blit(surf, (S(6), S(1)))
            tex = self.labels[text] = self.Texture.from_surface(self.canvas, box)
        rect = self.settle(self.pygame.Rect(cx - tex.width // 2, bottom - tex.height - S(4), tex.width, tex.height),
                           placed, up=True)
        tex.draw(None, rect)
        return rect.top

    def draw_status(self, text, cx, top, placed=None):
        """Small caption with its top edge at `top`, saying what a character is doing."""
        tex = self.statuses.get(text)
        if tex is None:
            surf = self.status_font.render(text[:60], True, (255, 255, 255))
            box = self.pygame.Surface((surf.get_width() + S(10), surf.get_height()), self.pygame.SRCALPHA)
            box.fill((0, 0, 0, 130))
            box.blit(surf, (S(5), 0))
            if len(self.statuses) > 50:
                self.statuses.clear()
            tex = self.statuses[text] = self.Texture.from_surface(self.canvas, box)
        tex.draw(None, self.settle(self.pygame.Rect(cx - tex.width // 2, top + S(4), tex.width, tex.height),
                                   placed, up=False))

    def draw_tooltip(self, text, x, y, alpha):
        tex = self.tooltips.get(text)
        if tex is None:
            surf = self.status_font.render(text, True, (255, 255, 255))
            box = self.pygame.Surface((surf.get_width() + S(12), surf.get_height() + S(6)), self.pygame.SRCALPHA)
            box.fill((0, 0, 0, 190))
            box.blit(surf, (S(6), S(3)))
            if len(self.tooltips) > 200:
                self.tooltips.clear()
            tex = self.tooltips[text] = self.Texture.from_surface(self.canvas, box)
        sw, sh = self.canvas.get_viewport().size
        x, y = min(x, sw - tex.width - 4), min(y, sh - tex.height - 4)
        tex.alpha = int(255 * alpha)
        tex.draw(None, self.pygame.Rect(x, y, tex.width, tex.height))


class Hud:
    """Text is rendered to a texture a few times a second, not every frame."""

    def __init__(self, pygame, canvas):
        self.pygame, self.canvas, self.Texture = pygame, canvas, canvas.Texture
        self.font = font(pygame, "consolas", 18)
        self.help = self.Texture.from_surface(canvas, self.font.render(
            "WASD walk  Space jump  hold left break  right click place  wheel/1-9 slot  E inventory  middle-drag rotate  Ctrl+wheel zoom  T chat",
            True, (200, 200, 200)))
        self.text, self.tex, self.updated = None, None, 0.0

    def draw(self, text, now):
        if self.tex is None or (text != self.text and now - self.updated > 0.25):
            self.tex = self.Texture.from_surface(self.canvas, self.font.render(text, True, (245, 245, 245)))
            self.text, self.updated = text, now
        pg = self.pygame
        self.tex.draw(None, pg.Rect(S(12), S(10), self.tex.width, self.tex.height))
        sh = self.canvas.get_viewport().height
        self.help.draw(None, pg.Rect(S(12), S(10) + self.tex.height + S(4), self.help.width, self.help.height))


# --- the agents ---------------------------------------------------------------

class Agent:
    """One Claude: its character, the body that runs its programs, its mind, its inventory."""

    def __init__(self, name, color, char):
        self.name, self.color, self.char = name, color, char
        self.inv = Inventory()
        self.breaker = Breaker()
        self.dug_at = -1.0      # game time of its last dig() call: progress survives short pauses
        self.placed_at = -1.0   # game time of its last placed block: at most 3 per second
        self.moved_at, self.last_pos = 0.0, (char.x, char.y, char.z)  # for "you have not moved for N s"
        self.body = self.brain = None
        self.spoke_at = None    # game time it last said something


# --- main loop ----------------------------------------------------------------

def main():
    bench = "--bench" in sys.argv
    load_env(os.path.join(HERE, ".env"))
    log_path = gamelog.setup(os.path.join(HERE, "logs"))
    print(f"logging to {log_path}", flush=True)
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else random.randrange(10 ** 6)
    log.info("start: seed %d, model %s, args %s", seed, os.environ.get("BLOCK_GRID_MODEL", DEFAULT_MODEL),
             sys.argv[1:])
    rect = middle_monitor_rect()
    if sys.platform == "win32":
        ABOVE_NORMAL_PRIORITY_CLASS = 0x8000
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),
                                                ABOVE_NORMAL_PRIORITY_CLASS)

    import pygame
    from render3d import DAY_LENGTH, Canvas, Renderer3D, clock
    # borderless fullscreen over the whole middle monitor: no display mode switch, and
    # it behaves with three monitors
    pygame.init()
    if rect:
        x, y, w, h = rect
        os.environ["SDL_VIDEO_WINDOW_POS"] = f"{x},{y}"
        start_size = (w, h)
    else:
        start_size = pygame.display.get_desktop_sizes()[0]
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 3)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 3)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE)
    pygame.display.gl_set_attribute(pygame.GL_DEPTH_SIZE, 24)
    # 4x multisampling: smooth block edges and silhouettes; without it if the driver says no
    pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLEBUFFERS, 1)
    pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLESAMPLES, 4)
    try:
        pygame.display.set_mode(start_size, pygame.OPENGL | pygame.DOUBLEBUF | pygame.NOFRAME, vsync=1)
    except pygame.error:
        log.warning("no multisampling available, edges will be jagged")
        pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLEBUFFERS, 0)
        pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLESAMPLES, 0)
        pygame.display.set_mode(start_size, pygame.OPENGL | pygame.DOUBLEBUF | pygame.NOFRAME, vsync=1)
    pygame.display.set_caption("Block Grid")
    if sys.platform == "win32":
        hwnd = pygame.display.get_wm_info().get("window")
        if hwnd:
            ctypes.windll.user32.SetForegroundWindow(hwnd)
    pygame.event.pump()
    size = pygame.display.get_window_size()
    pygame.key.stop_text_input()  # only on while the chat is open

    world = generate_world(seed)
    t0 = time.perf_counter()
    view = Renderer3D(world, size)
    view.resize(size)
    log.info("world meshes built in %.2f s", time.perf_counter() - t0)
    canvas = Canvas(pygame, size)
    labels = Labels(pygame, canvas)
    hud = Hud(pygame, canvas)
    player = Character(GRID_W / 2 + 0.5, GRID_H / 2 + 0.5)
    agents = [Agent(name, color, Character(GRID_W / 2 + dx, GRID_H / 2 + dy)) for name, color, dx, dy in AGENTS]
    for c in [player] + [a.char for a in agents]:
        c.z = float(c.floor(world, z=MAX_HEIGHT))  # stand on the ground, searching from the sky down
    cows = spawn_cows(world, (GRID_W / 2, GRID_H / 2))
    log.info("%d cows", len(cows))

    def people():
        """Everyone with a name: the player and the agents, as (name, character)."""
        return [(PLAYER_NAME, player)] + [(a.name, a.char) for a in agents]

    # where everyone has been: one position every 2 s for the last 20 s, so the agents can see for
    # themselves whether they are getting anywhere
    trails = {name: deque(maxlen=10) for name, _ in people()}
    trail_at = -1e9
    sys.setswitchinterval(0.001)  # hand the GIL back to the game quickly while a program computes
    game_time = 0.0
    check_in = float(os.environ.get("BLOCK_GRID_CHECKIN", "5"))
    for a in agents:
        a.body = Body(a.char, world, a.name, lambda a=a: [(n, c) for n, c in people() if c is not a.char],
                      HEAR_RADIUS)
        companions = [(b.name, b.color) for b in agents if b is not a]
        a.brain = Brain(persona.system_prompt(a.name, PLAYER_NAME, HEAR_RADIUS, check_in, a.color, companions,
                                              lead=agents[0].name),
                        check_in=check_in, name=a.name,
                        where=lambda c=a.char: f"you are at ({c.x:.1f}, {c.y:.1f}), feet at z {c.z:.1f}")
        a.brain.last_done -= check_in * agents.index(a) / len(agents)   # check-ins take turns
    chat = ChatLog(pygame, canvas)

    def agent_status(a):
        program = a.body.description
        age = game_time - a.body.run.started if program else 0.0
        program_log = list(a.body.run.log)[-8:] if program else []
        seen = [(n, c) for n, c in people() if c is not a.char]
        seen += [("cow", c) for c in cows if (c.x - a.char.x) ** 2 + (c.y - a.char.y) ** 2 < 25 ** 2][:6]
        own = {a.name: trails[a.name]}   # its own trail first
        own.update((n, t) for n, t in trails.items() if n != a.name)
        return persona.status(world, a.char, seen, program, age, game_time, program_log,
                              game_time - a.moved_at, a.inv, drops.items, own, clock(view.time_of_day),
                              a.brain.plan, a.brain.plan_step,
                              None if a.spoke_at is None else game_time - a.spoke_at)

    def apart(c1, c2):
        return ((c1.x - c2.x) ** 2 + (c1.y - c2.y) ** 2) ** 0.5

    def speak(speaker, name, color, text):
        """Say something out loud: a bubble over the speaker, a chat line if the player is within
        earshot, and every agent within earshot hears it."""
        chat.bubble(id(speaker), text, name, color)
        for a in agents:
            if a.char is speaker:
                a.spoke_at = game_time
        d_player = apart(speaker, player)
        chat_log.info("<%s> at (%.1f, %.1f), %.1f blocks from %s%s: %s", name, speaker.x, speaker.y, d_player,
                      PLAYER_NAME, "" if d_player <= HEAR_RADIUS else " (out of earshot)", text)
        if speaker is player or d_player <= HEAR_RADIUS:
            chat.add(name, text, color)
        for a in agents:
            if a.char is not speaker and apart(a.char, speaker) <= HEAR_RADIUS:
                a.brain.notify(f"[heard] {name} ({apart(a.char, speaker):.1f} blocks away): {text}")

    show_grid = False  # G turns block edges on
    show_debug = False  # F3: position, fps and the controls
    hand_cursor = False
    mouse_moved_at, mouse_inside = -1e9, True  # the block hover shows while the mouse is in use
    player_inv = Inventory()
    breaker = Breaker()            # the block the player is holding the left button on
    drops = Drops()                # blocks lying in the world
    chests = {}                    # (x, y, z) -> the chest's Inventory

    def craft_for(inv, char, name_of_char):
        def make(recipe):
            why = crafting.craft(inv, recipe, world, char)
            if not why:
                log.info("%s crafted %s", name_of_char, recipe[0])
            return why
        return make

    inv_ui = InventoryUI(pygame, canvas, player_inv, recipes=(
        crafting.RECIPES, lambda r: crafting.missing(player_inv, r, world, player),
        craft_for(player_inv, player, PLAYER_NAME)))

    def chest_at(cell):
        return chests.setdefault(cell, Inventory(27))

    def spill_chest(cell):
        """A broken chest drops what was in it."""
        chest = chests.pop(cell, None)
        if chest:
            for slot in chest.slots:
                if slot:
                    for _ in range(slot[1]):
                        drops.spawn(slot[0], *cell)
    breaking = False               # left button held over the world

    def eyes_reach(char, x, y, z):
        """Is the centre of cell (x, y, z) within reach of a character's eyes?"""
        return ((x + 0.5 - char.x) ** 2 + (y + 0.5 - char.y) ** 2
                + (z + 0.5 - char.z - 1.4) ** 2) ** 0.5 <= REACH

    def agent_hooks(a):
        """What an agent's primitives do in the world, on the game thread."""
        me, inv = a.char, a.inv

        def dig(cell, dt):
            if game_time - a.dug_at > 0.25:   # not digging for a moment: start over
                a.breaker.reset()
            a.dug_at = game_time
            x, y, z = cell
            if not eyes_reach(me, x, y, z) or not breakable(world.block(x, y, z)):
                a.breaker.reset()
                return 0.0
            kind = a.breaker.hold(world, cell, dt, tool=inv.selected_kind)
            if kind:
                if kind == CHEST:
                    spill_chest(cell)
                if drop_of(kind):
                    drops.spawn(drop_of(kind), x, y, z)
                log.info("%s broke %s at %s", a.name, TILE_NAMES[kind], cell)
                return TILE_NAMES[kind]
            return round(a.breaker.fraction(world), 3)

        def place(cell):
            if game_time - a.placed_at < PLACE_INTERVAL:
                return False
            x, y, z = cell
            kind = inv.selected_kind
            if not is_block(kind):
                return False
            attached = any(world.blocking(x + dx, y + dy, z + dz) for dx, dy, dz in
                           ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)))
            if kind is None or not eyes_reach(me, x, y, z) or not cell_free(x, y, z) or not attached:
                return False
            world.set_block(x, y, z, inv.take_selected())
            a.placed_at = game_time
            log.info("%s placed %s at %s", a.name, TILE_NAMES[kind], cell)
            return True

        def use(cell):
            """use(): a bucket scoops water, a water bucket pours it into an empty cell."""
            x, y, z = cell
            selected = inv.selected_kind
            if not eyes_reach(me, x, y, z):
                return "out of reach"
            if selected == BUCKET:
                if world.block(x, y, z) != WATER:
                    return "no water there"
                world.set_block(x, y, z, AIR)
                inv.slots[inv.selected] = [WATER_BUCKET, 1]
                return "filled the bucket"
            if selected == WATER_BUCKET:
                if not cell_free(x, y, z):
                    return "that cell is not free"
                world.set_block(x, y, z, WATER)
                inv.slots[inv.selected] = [BUCKET, 1]
                return "poured the water"
            return "the selected slot holds nothing to use"

        def craft(name):
            recipe = crafting.BY_NAME.get(name)
            if not recipe:
                return f"no recipe called {name}"
            return craft_for(inv, me, a.name)(recipe) or "made it"

        def chest(cell):
            x, y, z = cell
            if world.block(x, y, z) != CHEST:
                return None, "no chest there"
            if not eyes_reach(me, x, y, z):
                return None, "out of reach"
            return chest_at(cell), ""

        def chest_items(cell):
            box, why = chest(cell)
            if box is None:
                return why
            return [None if sl is None else {"kind": name_of(sl[0]), "count": sl[1]} for sl in box.slots]

        def chest_move(cell, name, count, into_chest):
            box, why = chest(cell)
            if box is None:
                return why
            kind = crafting.BY_NAME_KIND.get(name)
            if kind is None:
                return f"unknown item {name}"
            src, dst = (inv, box) if into_chest else (box, inv)
            moved = src.remove(kind, count)
            left = dst.add(kind, moved)
            if left:
                src.add(kind, left)
            return moved - left

        def items():
            return [{"kind": name_of(d.kind), "x": round(d.x, 2), "y": round(d.y, 2), "z": round(d.z, 2)}
                    for d in list(drops.items)
                    if ((d.x - me.x) ** 2 + (d.y - me.y) ** 2) ** 0.5 <= VIEW_RADIUS]

        def select(slot):
            if 0 <= slot < HOTBAR:
                inv.selected = slot
                return True
            return False

        def swap(i, j):
            """Swap two inventory slots, the way a player drags an item into the item bar."""
            if not (0 <= i < len(inv.slots) and 0 <= j < len(inv.slots)):
                return False
            inv.slots[i], inv.slots[j] = inv.slots[j], inv.slots[i]
            return True

        return {
            "dig": dig, "place": place, "items": items,
            "inventory": lambda: [None if sl is None else {"kind": name_of(sl[0]), "count": sl[1]}
                                  for sl in inv.slots],
            "use": use, "craft": craft,
            "recipes": lambda: [crafting.describe(r) for r in crafting.RECIPES],
            "chest_items": chest_items,
            "chest_put": lambda cell, name, count: chest_move(cell, name, count, True),
            "chest_take": lambda cell, name, count: chest_move(cell, name, count, False),
            "selected": lambda: inv.selected, "select": select, "swap": swap,
        }

    for a in agents:
        a.body.hooks = agent_hooks(a)
    # testing without the LLM: --program FILE runs as the first agent, --program2 FILE as the second
    for flag, a in zip(("--program", "--program2"), agents):
        if flag in sys.argv:
            program_path = sys.argv[sys.argv.index(flag) + 1]
            a.body.start(open(program_path, encoding="utf-8").read(), os.path.basename(program_path))
    # right mouse button: a drag rotates the camera, a click (barely moving) places a block
    rotating, rotate_from = False, (0, 0)  # Ctrl held: the mouse turns the camera

    def within_reach(x, y, z):
        """Is the centre of cell (x, y, z) within reach of the player's eyes?"""
        ex, ey, ez = player.x, player.y, player.z + 1.4
        return ((x + 0.5 - ex) ** 2 + (y + 0.5 - ey) ** 2 + (z + 0.5 - ez) ** 2) ** 0.5 <= REACH

    def cell_free(x, y, z):
        """Can a block go into cell (x, y, z)? Air or water, inside the world, nobody in it."""
        if not world.inside(x, y) or not 0 <= z < MAX_HEIGHT or world.voxels[y, x, z] not in (AIR, WATER, *PLANTS):
            return False
        half = CHAR_SIZE / 2
        return not any(c.x + half > x and c.x - half < x + 1 and c.y + half > y and c.y - half < y + 1
                       and c.z + CHAR_HEIGHT > z and c.z < z + 1 for c in [player] + [a.char for a in agents] + cows)

    def block_actions(hit):
        """What the mouse would do to the pointed-at block face:
        (can_break: bool, place_cell: (x, y, z) | None, hint)."""
        (x, y, z), (nx, ny, nz) = hit
        if not within_reach(x, y, z):
            return False, None, "too far"
        kind = int(world.voxels[y, x, z])
        can_break = breakable(kind)
        cell = (x + nx, y + ny, z + nz)
        selected = player_inv.selected_kind
        place = cell if selected is not None and (is_block(selected) or selected == WATER_BUCKET) \
            and cell_free(*cell) else None
        hints = ([f"hold left: break ({BREAK_TIME[kind]:.1f} s)"] if can_break else []) + \
                (["right click: open"] if kind in (CRAFTING_TABLE, CHEST) else
                 [f"right click: place {name_of(selected).replace('_', ' ')}"] if place else [])
        return can_break, place, "   ".join(hints)

    def place_block(hit):
        _can_break, place, _ = block_actions(hit)
        if place and is_block(player_inv.selected_kind):
            kind = player_inv.take_selected()
            world.set_block(*place, kind)
            log.info("placed %s at %s", TILE_NAMES[kind], place)

    def right_click(pos):
        """A crafting table opens crafting, a chest opens the chest; a bucket scoops water and a
        water bucket pours it; otherwise the selected block is placed against the face."""
        selected = player_inv.selected_kind
        if selected == BUCKET:
            wet = view.pick_block(*pos, include_water=True)
            if wet and world.block(*wet[0]) == WATER and within_reach(*wet[0]):
                world.set_block(*wet[0], AIR)
                player_inv.slots[player_inv.selected] = [WATER_BUCKET, 1]
                log.info("filled a bucket at %s", wet[0])
            return
        hit = view.pick_block(*pos)
        if not hit:
            return
        kind = world.block(*hit[0])
        if within_reach(*hit[0]) and kind == CRAFTING_TABLE:
            inv_ui.mode = "inventory"
            return
        if within_reach(*hit[0]) and kind == CHEST:
            inv_ui.open_chest(chest_at(hit[0]))
            return
        if selected == WATER_BUCKET:
            _b, place, _ = block_actions(hit)
            if place:
                world.set_block(*place, WATER)
                player_inv.slots[player_inv.selected] = [BUCKET, 1]
                log.info("poured water at %s", place)
            return
        place_block(hit)

    def mouse_on(char, mx, my):
        box = view.screen_box(char)
        if box is None:
            return False
        x0, y0, x1, y1 = box
        return x0 - 4 <= mx <= x1 + 4 and y0 - 4 <= my <= y1 + 4

    # With vsync every frame is one refresh long. Measured frame times wobble by
    # a millisecond or so around that, and feeding the wobble into movement makes
    # the scroll step unevenly; snap dt to the refresh period when it is close.
    refresh = 1 / 60
    frame_times = []
    last = time.perf_counter()

    # --bench: sweep every zoom level while running diagonally and report how
    # long frames took (refresh to refresh) and how many missed a refresh.
    bench_zooms = [8, 15, 30, 50, 80, 120]   # camera distances
    bench_frames, bench_times, bench_work, bench_log = 0, [], [], []
    if bench:
        view.distance = bench_zooms[0]

    running = True
    while running:
        now = time.perf_counter()
        raw_dt, last = now - last, now
        frame_times = (frame_times + [raw_dt])[-30:]
        if len(frame_times) == 30:
            refresh = sorted(frame_times)[15]
        dt = refresh if abs(raw_dt - refresh) < refresh * 0.25 else min(raw_dt, 0.05)

        view.set_camera(player.x, player.y, player.z + 1.0)

        for event in pygame.event.get():
            if event.type in (pygame.QUIT, pygame.WINDOWCLOSE):
                running = False
                continue
            if event.type in (pygame.VIDEORESIZE, pygame.WINDOWSIZECHANGED):
                size = pygame.display.get_window_size()
                view.resize(size)
                canvas.resize(size)
                view.set_camera(player.x, player.y, player.z + 1.0)
                continue
            if chat.is_open:
                result = chat.handle_event(event)
                if isinstance(result, tuple):
                    speak(player, PLAYER_NAME, PLAYER_COLOR, result[1])
                if result:
                    continue
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    if inv_ui.open:
                        inv_ui.toggle()
                    else:
                        running = False
                elif event.key == pygame.K_e:
                    inv_ui.toggle()
                    breaking = False
                elif pygame.K_1 <= event.key <= pygame.K_9:
                    player_inv.selected = event.key - pygame.K_1
                elif event.key == pygame.K_g:
                    show_grid = not show_grid
                elif event.key == pygame.K_F3:
                    show_debug = not show_debug
                elif event.key == pygame.K_F4:
                    view.day_start += 1 / 24   # skip an hour ahead (to see dusk and night quickly)
                elif event.key in (pygame.K_LCTRL, pygame.K_RCTRL) and not inv_ui.open and not rotating:
                    # hold Ctrl and move the mouse to turn the camera: the cursor hides and the
                    # mouse reports raw movement, so it never stops at the screen edge
                    rotating, rotate_from = True, pygame.mouse.get_pos()
                    pygame.mouse.set_relative_mode(True)
                elif event.key in (pygame.K_t, pygame.K_RETURN, pygame.K_KP_ENTER):
                    chat.open()
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 3:
                if not inv_ui.open:
                    right_click(event.pos)
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 2 and not inv_ui.open and not rotating:
                # hold the middle button (or Ctrl) and move the mouse to turn the camera
                rotating, rotate_from = True, event.pos
                pygame.mouse.set_relative_mode(True)
            elif ((event.type == pygame.KEYUP and event.key in (pygame.K_LCTRL, pygame.K_RCTRL))
                  or (event.type == pygame.MOUSEBUTTONUP and event.button == 2)
                  or event.type == pygame.WINDOWFOCUSLOST) and rotating:
                rotating = False
                pygame.mouse.set_relative_mode(False)
                pygame.mouse.set_pos(rotate_from)  # the cursor comes back where it was
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                mx, my = event.pos
                mouse_moved_at = now
                if inv_ui.click(event.pos, now):
                    pass                      # the item bar or the inventory panel took it
                elif any(mouse_on(a.char, mx, my) for a in agents):
                    chat.open()
                else:
                    breaking = True           # hold to break the block under the mouse
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                breaking = False
                breaker.reset()
            elif event.type == pygame.MOUSEWHEEL:
                if pygame.key.get_mods() & pygame.KMOD_CTRL:
                    view.zoom(event.y)                       # Ctrl + wheel: zoom
                elif not inv_ui.open:                        # wheel: step through the item bar
                    player_inv.selected = (player_inv.selected - event.y) % HOTBAR
            elif event.type == pygame.MOUSEMOTION:
                if rotating:
                    view.orbit(event.rel[0] * 0.006, event.rel[1] * 0.005)
                else:
                    mouse_moved_at, mouse_inside = now, True
            elif event.type == pygame.WINDOWLEAVE:
                mouse_inside = False

        chat.end_frame()

        if not chat.is_open and not inv_ui.open:
            keys = pygame.key.get_pressed()
            dx = (keys[pygame.K_d] or keys[pygame.K_RIGHT]) - (keys[pygame.K_a] or keys[pygame.K_LEFT])
            dy = (keys[pygame.K_s] or keys[pygame.K_DOWN]) - (keys[pygame.K_w] or keys[pygame.K_UP])
            run = keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT]
            if bench:
                dx, dy, run = (1 if (bench_frames // 60) % 2 == 0 else -1), 1, True
            if keys[pygame.K_SPACE]:
                player.jump()
            # keys follow the camera: W walks towards screen-up, D towards screen-right
            (fx, fy), (rx, ry) = view.ground_axes()
            dx, dy = dx * rx - dy * fx, dx * ry - dy * fy
            if dx or dy:
                speed = RUN_SPEED if run else WALK_SPEED
                norm = (dx * dx + dy * dy) ** 0.5
                player.move(world, dx / norm * speed * dt, dy / norm * speed * dt)
        player.physics(world, dt)
        # breaking: progress builds while the left button stays on the same block
        if breaking and not inv_ui.open and not rotating:
            hit = view.pick_block(*pygame.mouse.get_pos())
            if hit and within_reach(*hit[0]):
                kind = breaker.hold(world, hit[0], dt, tool=player_inv.selected_kind)
                if kind:
                    if kind == CHEST:
                        spill_chest(hit[0])
                    if drop_of(kind):
                        drops.spawn(drop_of(kind), *hit[0])
                    log.info("broke %s at %s", TILE_NAMES[kind], hit[0])
            else:
                breaker.reset()
        pickers = [(player, player_inv, None)] + [(a.char, a.inv, None) for a in agents]
        for inv, kind in drops.update(world, dt, pickers):
            log.info("%s picked up %s", next(n for (c, i, _), (n, _c) in zip(pickers, people()) if i is inv),
                     name_of(kind))
        # the agents: each body runs its program one frame, each brain turns news into actions
        game_time += dt
        view.time = game_time
        view.time_of_day = (view.day_start + game_time / DAY_LENGTH) % 1.0
        for a in agents:
            a.body.tick(dt, game_time)
            a.char.physics(world, dt)
            if (a.char.x, a.char.y, a.char.z) != a.last_pos:
                a.moved_at, a.last_pos = game_time, (a.char.x, a.char.y, a.char.z)
        for cow in cows:
            if abs(cow.x - player.x) < 120 and abs(cow.y - player.y) < 120:   # far herds rest
                cow.update(world, dt)
        near = [c for c in cows if abs(c.x - player.x) < 60 and abs(c.y - player.y) < 60]
        push_apart(world, [player] + [a.char for a in agents] + near)
        if game_time - trail_at >= 2.0:
            trail_at = game_time
            for name, char in people():
                trails[name].append((char.x, char.y, char.z))
        for a in agents:
            while not a.body.said.empty():
                speak(a.char, a.name, a.color, a.body.said.get())
            while not a.body.events.empty():
                kind, run, detail = a.body.events.get()
                took = game_time - run.started
                program_log = "\n".join(run.log)
                if kind == "done":
                    a.brain.notify(f"[program finished] '{run.description}' ended after {took:.1f} s."
                                   + (f" Log:\n{program_log}" if program_log else " Log: empty."))
                else:
                    a.brain.notify(f"[program failed] '{run.description}' after {took:.1f} s:\n{detail}"
                                   + (f"\nLog:\n{program_log}" if program_log else ""))
            # check-ins are frequent while it is busy, rare while it stands idle (they cost a model call)
            a.brain.check_in = check_in if (a.body.description or a.brain.plan) else check_in * 4
            a.brain.update(lambda a=a: agent_status(a))
            while not a.brain.actions.empty():
                action, *args = a.brain.actions.get()
                if action == "say":
                    speak(a.char, a.name, a.color, args[0])
                elif action == "run":
                    a.body.start(args[0], args[1])
                elif action == "stop":
                    a.body.stop()
                elif action == "error":
                    chat.add(None, f"{a.name} could not think: {args[0]}", MUTED)

        # camera follows the player (including jumps and hills)
        view.set_camera(player.x, player.y, player.z + 1.0)
        mx, my = pygame.mouse.get_pos()
        hovered = next((a for a in agents if mouse_inside and mouse_on(a.char, mx, my)), None)
        hovering = hovered is not None
        if hovering != hand_cursor:
            pygame.mouse.set_cursor(pygame.SYSTEM_CURSOR_HAND if hovering else pygame.SYSTEM_CURSOR_ARROW)
            hand_cursor = hovering

        # UI: everything 2D goes on the canvas, which the renderer draws over the 3D
        canvas.clear_canvas()
        hover = None
        hover_alpha = 0.0 if not mouse_inside or hovering or rotating or inv_ui.open else \
            max(0.0, min(1.0, 1 - (now - mouse_moved_at - 2.5) / 0.5))
        if hover_alpha > 0:
            hit = view.pick_block(mx, my)
            if hit:
                (hx, hy, hz), normal = hit
                can_break, place, hint = block_actions(hit)
                color = (120, 255, 140) if can_break or place else (150, 150, 150) if hint == "too far" \
                    else (255, 255, 255)
                hover = (hx, hy, hz, normal, color, hover_alpha)
                labels.draw_tooltip(f"{TILE_NAMES[int(world.voxels[hy, hx, hz])]}  ({hx}, {hy}, {hz})"
                                    + (f"   {hint}" if hint else ""), mx + S(16), my + S(18), hover_alpha)
        bubble_spots = []
        placed = []   # screen boxes of labels and captions so far: no two overlap
        eye = view.eye
        for a in sorted(agents, key=lambda a: (a.char.x - eye[0]) ** 2 + (a.char.y + eye[1]) ** 2):  # nearest first
            head = view.to_screen(a.char.x, a.char.y, a.char.z + CHAR_HEIGHT)
            feet = view.to_screen(a.char.x, a.char.y, a.char.z)
            if head and feet:  # nothing for a character behind the camera
                label_top = labels.draw_label(f"{a.name}  ..." if a.brain.busy else
                                              "click to talk" if a is hovered else a.name,
                                              int(head[0]), int(head[1]) - S(4), placed)
                caption = a.body.description or ""
                if a.brain.plan:
                    step = f"step {a.brain.plan_step}/{len(a.brain.plan)}"
                    caption = f"{step}: {caption}" if caption else f"{step}: {a.brain.plan[a.brain.plan_step - 1]}"
                if caption:
                    labels.draw_status(caption, int(feet[0]), int(feet[1]) + S(6), placed)
                bubble_spots.append((id(a.char), int(head[0]), label_top - S(2)))
        phead = view.to_screen(player.x, player.y, player.z + CHAR_HEIGHT)
        if phead:
            bubble_spots.append((id(player), int(phead[0]), int(phead[1]) - S(8)))
        chat.draw_bubbles(bubble_spots)
        fps = 1 / refresh if refresh else 0
        if show_debug:
            hud.draw(f"x {player.x:6.1f}  y {player.y:6.1f}  z {player.z:4.1f}   {clock(view.time_of_day)}   camera {view.distance:.0f}   {fps:.0f} fps"
                     f"   drops {len(drops.items)}", now)
        chat.draw()
        inv_ui.draw(pygame.mouse.get_pos(), now)

        mining = (*breaker.target, breaker.fraction(world)) if breaker.target else None
        near_cows = [(c, COW_COLOR, False, "cow") for c in cows
                     if (c.x - player.x) ** 2 + (c.y - player.y) ** 2 < 80 ** 2]
        view.frame([(player, PLAYER_COLOR, False, "human")]
                   + [(a.char, a.color, a is hovered, "robot") for a in agents] + near_cows,
                   show_grid, canvas, hover,
                   drops=drops.items, mining=mining)
        work = time.perf_counter() - now
        pygame.display.flip()

        if bench:
            bench_frames += 1
            if bench_frames > 10:  # skip warm-up frames after a zoom change
                bench_times.append(raw_dt * 1000)
                bench_work.append(work * 1000)
            if bench_frames >= 300:
                bench_times.sort()
                bench_log.append((view.distance, max(bench_work), sorted(bench_work)[len(bench_work) // 2],
                                  bench_times[len(bench_times) // 2], bench_times[-1],
                                  sum(t > 1.5 * refresh * 1000 for t in bench_times)))
                bench_frames, bench_times, bench_work = 0, [], []
                player = Character(GRID_W / 2 + 0.5, GRID_H / 2 + 0.5)
                player.z = float(player.floor(world, z=MAX_HEIGHT))
                if len(bench_log) == len(bench_zooms):
                    running = False
                else:
                    view.distance = bench_zooms[len(bench_log)]

    window_size = pygame.display.get_window_size()
    pygame.quit()
    if bench:
        print(f"window {window_size[0]}x{window_size[1]}, refresh {1 / refresh:.1f} Hz")
        for z, work, work_med, med, worst, missed in bench_log:
            print(f"camera {z:5.0f}  cpu per frame median {work_med:4.2f} max {work:5.2f} ms  frame median "
                  f"{med:5.2f} ms  worst {worst:5.2f} ms  missed refreshes: {missed}")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        log.exception("game crashed")
        raise
    log.info("quit")

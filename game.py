"""Block Grid - a 250x250 tile world with a player you can walk around, and
Claude (via OpenRouter) running around in it. Talk in the proximity chat:
whoever is within earshot hears you.

Controls:
    WASD / arrow keys   walk
    Shift               run
    Mouse wheel         zoom
    T / Enter           open the chat (Enter send, Esc cancel)
    Click Claude        open the chat
    G                   toggle grid lines
    Esc                 quit
"""

import ctypes
import os
import sys
import time

from chat import HEAR_RADIUS, MUTED, ChatLog
import random

import gamelog
import persona
from brain import Brain
from llm import DEFAULT_MODEL, load_env
from world import (CHAR_SIZE, GRID_H, GRID_W, MAX_HEIGHT, RUN_SPEED, SEA_LEVEL, STONE, TILE_COLORS,
                   TILE_NAMES, WALK_SPEED, WATER, Character,
                   generate_world, shade)
from body import Body

TILE_MIN, TILE_MAX = 8, 64
REACH = 5.0  # blocks; how far away the player can pick up and place
NPC_NAME = "Claude"
PLAYER_NAME = "Rasmus"
PLAYER_COLOR = (235, 70, 60)
NPC_COLOR = (90, 150, 255)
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


# --- rendering ----------------------------------------------------------------
#
# Everything is drawn on the GPU through SDL's renderer with vsync on, so a
# frame costs well under a millisecond of CPU and is shown exactly on a
# monitor refresh. The world is one 250x250 texture (one pixel per tile) that
# the GPU scales up with nearest-neighbour filtering.

BG = (20, 20, 26, 255)


def character_surface(pygame, size, color, outline):
    surf = pygame.Surface((size, size), pygame.SRCALPHA)
    radius = max(2, size // 5)
    pygame.draw.rect(surf, color, surf.get_rect(), border_radius=radius)
    pygame.draw.rect(surf, outline, surf.get_rect(), width=max(2, size // 14), border_radius=radius)
    return surf


class WorldView:
    def __init__(self, pygame, renderer, world):
        from pygame._sdl2.video import Texture
        self.pygame, self.renderer, self.Texture = pygame, renderer, Texture
        self.world = world
        self.base = base = pygame.Surface((GRID_W, GRID_H))
        with pygame.PixelArray(base) as px:
            for y in range(GRID_H):
                for x in range(GRID_W):
                    px[x, y] = self.column_color(x, y)
        self.world_tex = Texture.from_surface(renderer, base)
        self.char_tex = {}
        self.status_font = pygame.font.SysFont("segoeui", 13)
        self.status_tex, self.status_key = None, None
        self.tooltips = {}
        label_font = pygame.font.SysFont("segoeui", 15, bold=True)
        self.labels = {}
        for text in (NPC_NAME, f"{NPC_NAME}  ...", "click to talk"):
            surf = label_font.render(text, True, (255, 255, 255))
            box = pygame.Surface((surf.get_width() + 12, surf.get_height() + 2), pygame.SRCALPHA)
            box.fill((0, 0, 0, 150))
            box.blit(surf, (6, 1))
            self.labels[text] = Texture.from_surface(renderer, box)

    def column_color(self, x, y):
        """Top-down colour of a column: brighter the higher it is, with a shadow
        where it is lower than its northern neighbour, so terraces show."""
        w = self.world
        h = w.height[y][x]
        light = 0.55 + 0.45 * max(0.0, min(1.0, (h - SEA_LEVEL) / (MAX_HEIGHT - 8 - SEA_LEVEL)))
        if y > 0:
            light += 0.07 * max(-3, min(3, h - w.height[y - 1][x]))
        r, g, b = shade(TILE_COLORS[w.top[y][x]], x, y)
        return (min(255, int(r * light)), min(255, int(g * light)), min(255, int(b * light)))

    def draw_world(self, cam_x, cam_y, tile, show_grid):
        pg, r = self.pygame, self.renderer
        sw, sh = r.get_viewport().size
        r.draw_color = BG
        r.clear()

        # only the visible tiles, so the GPU never scales the whole world
        x0, y0 = max(0, cam_x // tile), max(0, cam_y // tile)
        x1 = min(GRID_W, (cam_x + sw) // tile + 1)
        y1 = min(GRID_H, (cam_y + sh) // tile + 1)
        if x1 > x0 and y1 > y0:
            ox, oy = x0 * tile - cam_x, y0 * tile - cam_y
            w, h = (x1 - x0) * tile, (y1 - y0) * tile
            self.world_tex.draw(pg.Rect(x0, y0, x1 - x0, y1 - y0), pg.Rect(ox, oy, w, h))
            if show_grid and tile >= 12:
                r.draw_color = BG
                for x in range(ox + tile - 1, ox + w, tile):
                    r.fill_rect(pg.Rect(x, oy, 1, h))
                for y in range(oy + tile - 1, oy + h, tile):
                    r.fill_rect(pg.Rect(ox, y, w, 1))

    def draw_character(self, char, cam_x, cam_y, tile, color, highlight=False):
        pg = self.pygame
        key = (color, tile, highlight)
        if key not in self.char_tex:
            outline = (255, 255, 255) if highlight else tuple(c // 5 for c in color)
            self.char_tex[key] = self.Texture.from_surface(
                self.renderer, character_surface(pg, int(CHAR_SIZE * tile), color, outline))
        tex = self.char_tex[key]
        size = tex.width
        px, py = int(char.x * tile) - cam_x, int(char.y * tile) - cam_y
        tex.draw(None, pg.Rect(px - size // 2, py - size // 2, size, size))
        return px, py - size // 2

    def draw_status(self, text, cx, top):
        """Small caption below a character (top = its bottom edge) saying what it is doing."""
        if self.status_key != text:
            surf = self.status_font.render(text[:60], True, (255, 255, 255))
            box = self.pygame.Surface((surf.get_width() + 10, surf.get_height()), self.pygame.SRCALPHA)
            box.fill((0, 0, 0, 130))
            box.blit(surf, (5, 0))
            self.status_tex, self.status_key = self.Texture.from_surface(self.renderer, box), text
        tex = self.status_tex
        tex.draw(None, self.pygame.Rect(cx - tex.width // 2, top + 4, tex.width, tex.height))

    def set_tile(self, tx, ty):
        """Redraw one column after the world changed (and the one south of it,
        whose shadow depends on it)."""
        for y in (ty, ty + 1):
            if y < GRID_H:
                self.base.set_at((tx, y), self.column_color(tx, y))
        # whole texture: updating just a 1x1 area silently does nothing in pygame-ce 2.5.7,
        # and 250x250 pixels once per click costs nothing
        self.world_tex.update(self.base)

    def draw_hover(self, tx, ty, cam_x, cam_y, tile, alpha, color=(255, 255, 255)):
        """Outline around block (tx, ty)."""
        r, pg = self.renderer, self.pygame
        r.draw_blend_mode = 1
        r.draw_color = color + (int(230 * alpha),)
        x, y = tx * tile - cam_x, ty * tile - cam_y
        r.draw_rect(pg.Rect(x - 1, y - 1, tile + 1, tile + 1))
        r.draw_rect(pg.Rect(x, y, tile - 1, tile - 1))

    def draw_tooltip(self, text, x, y, alpha):
        """Small dark box with text, top-left at (x, y), cached per text."""
        tex = self.tooltips.get(text)
        if tex is None:
            surf = self.status_font.render(text, True, (255, 255, 255))
            box = self.pygame.Surface((surf.get_width() + 12, surf.get_height() + 6), self.pygame.SRCALPHA)
            box.fill((0, 0, 0, 190))
            box.blit(surf, (6, 3))
            if len(self.tooltips) > 200:
                self.tooltips.clear()
            tex = self.tooltips[text] = self.Texture.from_surface(self.renderer, box)
        sw, sh = self.renderer.get_viewport().size
        x, y = min(x, sw - tex.width - 4), min(y, sh - tex.height - 4)
        tex.alpha = int(255 * alpha)
        tex.draw(None, self.pygame.Rect(x, y, tex.width, tex.height))

    def draw_label(self, text, cx, bottom):
        tex = self.labels[text]
        tex.draw(None, self.pygame.Rect(cx - tex.width // 2, bottom - tex.height - 4,
                                        tex.width, tex.height))


class Hud:
    """Text is rendered to a texture a few times a second, not every frame."""

    def __init__(self, pygame, renderer):
        from pygame._sdl2.video import Texture
        self.pygame, self.renderer, self.Texture = pygame, renderer, Texture
        self.font = pygame.font.SysFont("consolas", 18)
        self.help = Texture.from_surface(renderer, self.font.render(
            f"WASD/arrows walk  Shift run  wheel zoom  T chat  G grid  Esc quit",
            True, (200, 200, 200)))
        self.text, self.tex, self.updated = None, None, 0.0

    def draw(self, text, now):
        if self.tex is None or (text != self.text and now - self.updated > 0.25):
            self.tex = self.Texture.from_surface(self.renderer, self.font.render(text, True, (245, 245, 245)))
            self.text, self.updated = text, now
        pg = self.pygame
        self.tex.draw(None, pg.Rect(12, 10, self.tex.width, self.tex.height))
        sh = self.renderer.get_viewport().height
        self.help.draw(None, pg.Rect(12, sh - 30, self.help.width, self.help.height))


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

    # Direct3D 11 paces frames far more evenly than SDL2's default (Direct3D 9)
    os.environ.setdefault("SDL_RENDER_DRIVER", "direct3d11")
    if sys.platform == "win32":
        ABOVE_NORMAL_PRIORITY_CLASS = 0x8000
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),
                                                ABOVE_NORMAL_PRIORITY_CLASS)

    import pygame
    from pygame._sdl2.video import Window, Renderer
    pygame.init()
    if rect:
        x, y, w, h = rect
        window = Window("Block Grid", (max(640, w - 80), max(480, h - 120)),
                        position=(x + 40, y + 40), resizable=True)
    else:
        window = Window("Block Grid", (1280, 800), resizable=True)
    window.maximize()
    window.focus()
    renderer = Renderer(window, vsync=True)
    pygame.key.stop_text_input()  # only on while the chat is open

    world = generate_world(seed)
    view = WorldView(pygame, renderer, world)
    hud = Hud(pygame, renderer)
    player = Character(GRID_W / 2 + 0.5, GRID_H / 2 + 0.5)
    npc = Character(GRID_W / 2 + 3.5, GRID_H / 2 + 0.5)
    for c in (player, npc):
        c.z = float(c.floor(world))
    body = Body(npc, world, NPC_NAME, lambda: [(PLAYER_NAME, player)], HEAR_RADIUS)
    sys.setswitchinterval(0.001)  # hand the GIL back to the game quickly while a program computes
    game_time = 0.0
    if "--program" in sys.argv:  # run a program file as Claude, for testing without the LLM
        path = sys.argv[sys.argv.index("--program") + 1]
        body.start(open(path, encoding="utf-8").read(), os.path.basename(path))
    check_in = float(os.environ.get("BLOCK_GRID_CHECKIN", "5"))
    brain = Brain(persona.system_prompt(NPC_NAME, PLAYER_NAME, HEAR_RADIUS, check_in), check_in=check_in)
    chat = ChatLog(pygame, renderer)

    def claude_status():
        program = body.description
        age = game_time - body.run.started if program else 0.0
        program_log = list(body.run.log)[-8:] if program else []
        return persona.status(world, npc, [(PLAYER_NAME, player)], program, age, game_time, program_log)

    def speak(speaker, name, color, text):
        """Say something out loud: a bubble over the speaker, a log line if the
        player is within earshot, and Claude hears it if it is within earshot."""
        chat.bubble(id(speaker), text)
        apart = ((npc.x - player.x) ** 2 + (npc.y - player.y) ** 2) ** 0.5
        chat_log.info("<%s> at (%.1f, %.1f), %.1f blocks apart%s: %s", name, speaker.x, speaker.y, apart,
                      "" if apart <= HEAR_RADIUS else " (out of earshot)", text)
        if speaker is player or ((speaker.x - player.x) ** 2 + (speaker.y - player.y) ** 2) ** 0.5 <= HEAR_RADIUS:
            chat.add(name, text, color)
        if speaker is player:
            d = ((npc.x - player.x) ** 2 + (npc.y - player.y) ** 2) ** 0.5
            if d <= HEAR_RADIUS:
                brain.notify(f"[heard] {name} ({d:.1f} blocks away): {text}")
    tile = 32
    show_grid = True
    hand_cursor = False
    mouse_moved_at, mouse_inside = -1e9, True  # the block hover shows while the mouse is in use
    stones = 0  # blocks of stone the player is carrying
    autojump = True  # the player hops up one-block steps by walking into them (J toggles)

    def block_action(tx, ty):
        """What a click on block (tx, ty) would do: ("pick" | "place" | None, reason)."""
        if not (0 <= tx < GRID_W and 0 <= ty < GRID_H):
            return None, ""
        if ((tx + 0.5 - player.x) ** 2 + (ty + 0.5 - player.y) ** 2) ** 0.5 > REACH:
            return None, "too far"
        kind = world.top[ty][tx]
        if kind == STONE and world.height[ty][tx] > 1:
            return "pick", "click: pick up"
        if kind == WATER or not stones or world.height[ty][tx] >= MAX_HEIGHT:
            return None, ""
        reach = 0.5 + CHAR_SIZE / 2
        if any(abs(c.x - tx - 0.5) < reach and abs(c.y - ty - 0.5) < reach for c in (player, npc)):
            return None, "someone is standing there"
        return "place", f"click: place stone ({stones} left)"

    def click_block(tx, ty):
        nonlocal stones
        action, _ = block_action(tx, ty)
        if action == "pick":
            world.remove_top(tx, ty)
            stones += 1
        elif action == "place":
            world.place_top(tx, ty, STONE)
            stones -= 1
        else:
            return
        view.set_tile(tx, ty)
        log.info("%s stone at (%d, %d), column now %d high, carrying %d",
                 "picked up" if action == "pick" else "placed", tx, ty, world.height[ty][tx], stones)

    # With vsync every frame is one refresh long. Measured frame times wobble by
    # a millisecond or so around that, and feeding the wobble into movement makes
    # the scroll step unevenly; snap dt to the refresh period when it is close.
    refresh = 1 / 60
    frame_times = []
    last = time.perf_counter()

    # --bench: sweep every zoom level while running diagonally and report how
    # long frames took (refresh to refresh) and how many missed a refresh.
    bench_zooms = list(range(TILE_MIN, TILE_MAX + 1, 4))
    bench_frames, bench_times, bench_work, bench_log = 0, [], [], []
    if bench:
        tile = bench_zooms[0]

    running = True
    while running:
        now = time.perf_counter()
        raw_dt, last = now - last, now
        frame_times = (frame_times + [raw_dt])[-30:]
        if len(frame_times) == 30:
            refresh = sorted(frame_times)[15]
        dt = refresh if abs(raw_dt - refresh) < refresh * 0.25 else min(raw_dt, 0.05)

        sw, sh = renderer.get_viewport().size
        cam_x = int(player.x * tile) - sw // 2
        cam_y = int(player.y * tile) - sh // 2

        for event in pygame.event.get():
            if event.type in (pygame.QUIT, pygame.WINDOWCLOSE):
                running = False
                continue
            if chat.is_open:
                result = chat.handle_event(event)
                if isinstance(result, tuple):
                    speak(player, PLAYER_NAME, PLAYER_COLOR, result[1])
                if result:
                    continue
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_g:
                    show_grid = not show_grid
                elif event.key == pygame.K_j:
                    autojump = not autojump
                    log.info("autojump %s", "on" if autojump else "off")
                elif event.key in (pygame.K_t, pygame.K_RETURN, pygame.K_KP_ENTER):
                    chat.open()
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button in (1, 3):
                mx, my = event.pos
                mouse_moved_at = now
                if event.button == 1 and npc.contains((mx + cam_x) / tile, (my + cam_y) / tile):
                    chat.open()
                else:
                    click_block((mx + cam_x) // tile, (my + cam_y) // tile)
            elif event.type == pygame.MOUSEWHEEL:
                tile = max(TILE_MIN, min(TILE_MAX, tile + event.y * 4))
            elif event.type == pygame.MOUSEMOTION:
                mouse_moved_at, mouse_inside = now, True
            elif event.type == pygame.WINDOWLEAVE:
                mouse_inside = False

        chat.end_frame()

        if not chat.is_open:
            keys = pygame.key.get_pressed()
            dx = (keys[pygame.K_d] or keys[pygame.K_RIGHT]) - (keys[pygame.K_a] or keys[pygame.K_LEFT])
            dy = (keys[pygame.K_s] or keys[pygame.K_DOWN]) - (keys[pygame.K_w] or keys[pygame.K_UP])
            run = keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT]
            if bench:
                dx, dy, run = (1 if (bench_frames // 60) % 2 == 0 else -1), 1, True
            if keys[pygame.K_SPACE]:
                player.jump()
            if dx or dy:
                speed = RUN_SPEED if run else WALK_SPEED
                norm = (dx * dx + dy * dy) ** 0.5
                if autojump and player.step_ahead(world, dx / norm, dy / norm):
                    player.jump()
                player.move(world, dx / norm * speed * dt, dy / norm * speed * dt)
        player.physics(world, dt)
        # Claude: the body runs its program one frame, the brain turns news into actions
        game_time += dt
        body.tick(dt, game_time)
        npc.physics(world, dt)
        while not body.said.empty():
            speak(npc, NPC_NAME, NPC_COLOR, body.said.get())
        while not body.events.empty():
            kind, run, detail = body.events.get()
            took = game_time - run.started
            program_log = "\n".join(run.log)
            if kind == "done":
                brain.notify(f"[program finished] '{run.description}' ended after {took:.1f} s."
                             + (f" Log:\n{program_log}" if program_log else " Log: empty."))
            else:
                brain.notify(f"[program failed] '{run.description}' after {took:.1f} s:\n{detail}"
                             + (f"\nLog:\n{program_log}" if program_log else ""))
        brain.update(claude_status)
        while not brain.actions.empty():
            action, *args = brain.actions.get()
            if action == "say":
                speak(npc, NPC_NAME, NPC_COLOR, args[0])
            elif action == "run":
                body.start(args[0], args[1])
            elif action == "stop":
                body.stop()
            elif action == "error":
                chat.add(None, f"{NPC_NAME} could not think: {args[0]}", MUTED)

        # camera centred on the player, in whole pixels so tiles stay crisp
        cam_x = int(player.x * tile) - sw // 2
        cam_y = int(player.y * tile) - sh // 2
        mx, my = pygame.mouse.get_pos()
        hovering = npc.contains((mx + cam_x) / tile, (my + cam_y) / tile)
        if hovering != hand_cursor:
            pygame.mouse.set_cursor(pygame.SYSTEM_CURSOR_HAND if hovering else pygame.SYSTEM_CURSOR_ARROW)
            hand_cursor = hovering

        view.draw_world(cam_x, cam_y, tile, show_grid)
        pcx, ptop = view.draw_character(player, cam_x, cam_y, tile, PLAYER_COLOR)
        cx, top = view.draw_character(npc, cam_x, cam_y, tile, NPC_COLOR, highlight=hovering)
        view.draw_label(f"{NPC_NAME}  ..." if brain.busy else
                        "click to talk" if hovering else NPC_NAME, cx, top)
        if body.description:
            view.draw_status(body.description, cx, top + int(CHAR_SIZE * tile))
        # block under the mouse: shown while the mouse is moving, fades 2.5 s after it stops
        hover_alpha = 0.0 if not mouse_inside or hovering else \
            max(0.0, min(1.0, 1 - (now - mouse_moved_at - 2.5) / 0.5))
        htx, hty = (mx + cam_x) // tile, (my + cam_y) // tile
        if hover_alpha > 0 and 0 <= htx < GRID_W and 0 <= hty < GRID_H:
            action, hint = block_action(htx, hty)
            color = (120, 255, 140) if action else (150, 150, 150) if hint == "too far" else (255, 255, 255)
            view.draw_hover(htx, hty, cam_x, cam_y, tile, hover_alpha, color)
            view.draw_tooltip(f"{TILE_NAMES[world.top[hty][htx]]}  ({htx}, {hty})  height {world.height[hty][htx]}"
                              + (f"   {hint}" if hint else ""),
                              mx + 16, my + 18, hover_alpha)
        chat.draw_bubble(id(player), pcx, ptop - 4)
        chat.draw_bubble(id(npc), cx, top - 26)
        fps = 1 / refresh if refresh else 0
        hud.draw(f"x {player.x:6.1f}  y {player.y:6.1f}   tile {int(player.x)},{int(player.y)}"
                 f"  z {player.z:4.1f}   zoom {tile}px   {fps:.0f} fps   stone x{stones}"
                 f"   autojump {'on' if autojump else 'off'} (J)", now)
        chat.draw()
        work = time.perf_counter() - now
        renderer.present()

        if bench:
            bench_frames += 1
            if bench_frames > 10:  # skip warm-up frames after a zoom change
                bench_times.append(raw_dt * 1000)
                bench_work.append(work * 1000)
            if bench_frames >= 300:
                bench_times.sort()
                bench_log.append((tile, max(bench_work), bench_times[len(bench_times) // 2],
                                  bench_times[-1], sum(t > 1.5 * refresh * 1000 for t in bench_times)))
                bench_frames, bench_times, bench_work = 0, [], []
                player = Character(GRID_W / 2 + 0.5, GRID_H / 2 + 0.5)
                if len(bench_log) == len(bench_zooms):
                    running = False
                else:
                    tile = bench_zooms[len(bench_log)]

    window_size = window.size
    pygame.quit()
    if bench:
        print(f"window {window_size[0]}x{window_size[1]}, refresh {1 / refresh:.1f} Hz")
        for z, work, med, worst, missed in bench_log:
            print(f"zoom {z:2d}px  cpu per frame max {work:4.2f} ms  frame median {med:5.2f} ms"
                  f"  worst {worst:5.2f} ms  missed refreshes: {missed}")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        log.exception("game crashed")
        raise
    log.info("quit")

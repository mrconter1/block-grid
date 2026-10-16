"""Block Grid - a 250x250 tile world with a player you can walk around.

Controls:
    WASD / arrow keys   walk
    Shift               run
    Mouse wheel         zoom
    G                   toggle grid lines
    Esc                 quit
"""

import ctypes
import os
import random
import sys
import time

GRID_W = GRID_H = 250
TILE_MIN, TILE_MAX = 8, 64
WALK_SPEED = 6.0   # tiles per second
RUN_SPEED = 12.0
PLAYER_SIZE = 0.7  # in tiles

GRASS, DIRT, SAND, WATER, STONE = range(5)
TILE_COLORS = {
    GRASS: (86, 156, 70),
    DIRT: (134, 96, 62),
    SAND: (214, 196, 132),
    WATER: (52, 104, 186),
    STONE: (118, 118, 124),
}
SOLID = {WATER, STONE}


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


# --- world --------------------------------------------------------------------

def value_noise(w, h, cell, rng):
    """Smooth random field in [0, 1] built by interpolating a coarse lattice."""
    gw, gh = w // cell + 2, h // cell + 2
    lattice = [[rng.random() for _ in range(gw)] for _ in range(gh)]
    out = [[0.0] * w for _ in range(h)]
    for y in range(h):
        gy, fy = divmod(y / cell, 1)
        gy = int(gy)
        sy = fy * fy * (3 - 2 * fy)
        for x in range(w):
            gx, fx = divmod(x / cell, 1)
            gx = int(gx)
            sx = fx * fx * (3 - 2 * fx)
            top = lattice[gy][gx] + (lattice[gy][gx + 1] - lattice[gy][gx]) * sx
            bot = lattice[gy + 1][gx] + (lattice[gy + 1][gx + 1] - lattice[gy + 1][gx]) * sx
            out[y][x] = top + (bot - top) * sy
    return out


def generate_world(seed=None):
    rng = random.Random(seed)
    coarse = value_noise(GRID_W, GRID_H, 32, rng)
    fine = value_noise(GRID_W, GRID_H, 8, rng)
    world = [[GRASS] * GRID_W for _ in range(GRID_H)]
    for y in range(GRID_H):
        for x in range(GRID_W):
            h = coarse[y][x] * 0.75 + fine[y][x] * 0.25
            if h < 0.30:
                t = WATER
            elif h < 0.34:
                t = SAND
            elif h > 0.74:
                t = STONE
            elif h > 0.66:
                t = DIRT
            else:
                t = GRASS
            world[y][x] = t
    # keep a clear spawn area in the centre
    cx, cy = GRID_W // 2, GRID_H // 2
    for y in range(cy - 3, cy + 4):
        for x in range(cx - 3, cx + 4):
            world[y][x] = GRASS
    return world


def shade(color, x, y):
    """Small per-tile brightness jitter so blocks read as individual blocks."""
    j = ((x * 73856093) ^ (y * 19349663)) % 17 - 8
    return tuple(max(0, min(255, c + j)) for c in color)


# --- player -------------------------------------------------------------------

class Player:
    def __init__(self, x, y):
        self.x, self.y = x, y  # centre, in tile units

    def blocked(self, world, x, y):
        half = PLAYER_SIZE / 2
        for cx in (x - half, x + half - 1e-6):
            for cy in (y - half, y + half - 1e-6):
                tx, ty = int(cx), int(cy)
                if not (0 <= tx < GRID_W and 0 <= ty < GRID_H):
                    return True
                if world[ty][tx] in SOLID:
                    return True
        return False

    def move(self, world, dx, dy):
        # move each axis separately so the player slides along walls
        if dx and not self.blocked(world, self.x + dx, self.y):
            self.x += dx
        if dy and not self.blocked(world, self.x, self.y + dy):
            self.y += dy


# --- rendering ----------------------------------------------------------------
#
# Everything is drawn on the GPU through SDL's renderer with vsync on, so a
# frame costs well under a millisecond of CPU and is shown exactly on a
# monitor refresh. The world is one 250x250 texture (one pixel per tile) that
# the GPU scales up with nearest-neighbour filtering.

BG = (20, 20, 26, 255)


def player_surface(pygame, size):
    surf = pygame.Surface((size, size), pygame.SRCALPHA)
    radius = max(2, size // 5)
    pygame.draw.rect(surf, (235, 70, 60), surf.get_rect(), border_radius=radius)
    pygame.draw.rect(surf, (40, 10, 10), surf.get_rect(), width=2, border_radius=radius)
    return surf


class WorldView:
    def __init__(self, pygame, renderer, world):
        from pygame._sdl2.video import Texture
        self.pygame, self.renderer, self.Texture = pygame, renderer, Texture
        base = pygame.Surface((GRID_W, GRID_H))
        with pygame.PixelArray(base) as px:
            for y in range(GRID_H):
                for x in range(GRID_W):
                    px[x, y] = shade(TILE_COLORS[world[y][x]], x, y)
        self.world_tex = Texture.from_surface(renderer, base)
        self.player_tex, self.player_tile = None, None

    def draw(self, cam_x, cam_y, tile, show_grid, player):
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

        if tile != self.player_tile:
            self.player_tex = self.Texture.from_surface(r, player_surface(pg, int(PLAYER_SIZE * tile)))
            self.player_tile = tile
        size = self.player_tex.width
        px, py = int(player.x * tile) - cam_x, int(player.y * tile) - cam_y
        self.player_tex.draw(None, pg.Rect(px - size // 2, py - size // 2, size, size))


class Hud:
    """Text is rendered to a texture a few times a second, not every frame."""

    def __init__(self, pygame, renderer):
        from pygame._sdl2.video import Texture
        self.pygame, self.renderer, self.Texture = pygame, renderer, Texture
        self.font = pygame.font.SysFont("consolas", 18)
        self.help = Texture.from_surface(renderer, self.font.render(
            "WASD/arrows walk  Shift run  wheel zoom  G grid  Esc quit", True, (200, 200, 200)))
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

    world = generate_world()
    view = WorldView(pygame, renderer, world)
    hud = Hud(pygame, renderer)
    player = Player(GRID_W / 2 + 0.5, GRID_H / 2 + 0.5)
    tile = 32
    show_grid = True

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

        for event in pygame.event.get():
            if event.type in (pygame.QUIT, pygame.WINDOWCLOSE):
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_g:
                    show_grid = not show_grid
            elif event.type == pygame.MOUSEWHEEL:
                tile = max(TILE_MIN, min(TILE_MAX, tile + event.y * 4))

        keys = pygame.key.get_pressed()
        dx = (keys[pygame.K_d] or keys[pygame.K_RIGHT]) - (keys[pygame.K_a] or keys[pygame.K_LEFT])
        dy = (keys[pygame.K_s] or keys[pygame.K_DOWN]) - (keys[pygame.K_w] or keys[pygame.K_UP])
        run = keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT]
        if bench:
            dx, dy, run = (1 if (bench_frames // 60) % 2 == 0 else -1), 1, True
        if dx or dy:
            speed = RUN_SPEED if run else WALK_SPEED
            norm = (dx * dx + dy * dy) ** 0.5
            player.move(world, dx / norm * speed * dt, dy / norm * speed * dt)

        # camera centred on the player, in whole pixels so tiles stay crisp
        sw, sh = renderer.get_viewport().size
        cam_x = int(player.x * tile) - sw // 2
        cam_y = int(player.y * tile) - sh // 2
        view.draw(cam_x, cam_y, tile, show_grid, player)
        fps = 1 / refresh if refresh else 0
        hud.draw(f"x {player.x:6.1f}  y {player.y:6.1f}   tile {int(player.x)},{int(player.y)}"
                 f"   zoom {tile}px   {fps:.0f} fps", now)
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
                player = Player(GRID_W / 2 + 0.5, GRID_H / 2 + 0.5)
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
    main()

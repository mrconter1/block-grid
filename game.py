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


def maximize_window():
    if sys.platform != "win32":
        return
    import pygame
    hwnd = pygame.display.get_wm_info().get("window")
    if hwnd:
        ctypes.windll.user32.ShowWindow(hwnd, 3)  # SW_MAXIMIZE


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


# --- main loop ----------------------------------------------------------------

def main():
    rect = middle_monitor_rect()
    if rect:
        x, y, w, h = rect
        os.environ["SDL_VIDEO_WINDOW_POS"] = f"{x + 40},{y + 40}"
        start_size = (max(640, w - 80), max(480, h - 120))
    else:
        start_size = (1280, 800)

    import pygame
    pygame.init()
    screen = pygame.display.set_mode(start_size, pygame.RESIZABLE)
    pygame.display.set_caption("Block Grid")
    maximize_window()

    font = pygame.font.SysFont("consolas", 18)
    clock = pygame.time.Clock()
    world = generate_world()
    player = Player(GRID_W / 2 + 0.5, GRID_H / 2 + 0.5)
    tile = 32
    show_grid = True

    running = True
    while running:
        dt = min(clock.tick(120) / 1000.0, 0.05)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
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
        if dx or dy:
            speed = RUN_SPEED if keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT] else WALK_SPEED
            norm = (dx * dx + dy * dy) ** 0.5
            player.move(world, dx / norm * speed * dt, dy / norm * speed * dt)

        # camera centred on the player
        sw, sh = screen.get_size()
        cam_x = player.x * tile - sw / 2
        cam_y = player.y * tile - sh / 2

        screen.fill((20, 20, 26))
        x0 = max(0, int(cam_x // tile))
        y0 = max(0, int(cam_y // tile))
        x1 = min(GRID_W, int((cam_x + sw) // tile) + 1)
        y1 = min(GRID_H, int((cam_y + sh) // tile) + 1)
        gap = 1 if show_grid and tile >= 12 else 0
        for ty in range(y0, y1):
            row = world[ty]
            py = int(ty * tile - cam_y)
            for tx in range(x0, x1):
                px = int(tx * tile - cam_x)
                screen.fill(shade(TILE_COLORS[row[tx]], tx, ty), (px, py, tile - gap, tile - gap))

        size = int(PLAYER_SIZE * tile)
        prect = pygame.Rect(0, 0, size, size)
        prect.center = (int(player.x * tile - cam_x), int(player.y * tile - cam_y))
        pygame.draw.rect(screen, (235, 70, 60), prect, border_radius=max(2, size // 5))
        pygame.draw.rect(screen, (40, 10, 10), prect, width=2, border_radius=max(2, size // 5))

        hud = f"x {player.x:6.1f}  y {player.y:6.1f}   tile {int(player.x)},{int(player.y)}   zoom {tile}px   {clock.get_fps():.0f} fps"
        screen.blit(font.render(hud, True, (245, 245, 245)), (12, 10))
        screen.blit(font.render("WASD/arrows walk  Shift run  wheel zoom  G grid  Esc quit",
                                True, (200, 200, 200)), (12, sh - 30))
        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()

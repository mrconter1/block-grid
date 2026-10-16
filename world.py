"""The block world and the characters walking around in it."""

import math
import random

GRID_W = GRID_H = 250
WALK_SPEED = 6.0   # tiles per second
RUN_SPEED = 12.0
CHAR_SIZE = 0.7    # in tiles

GRASS, DIRT, SAND, WATER, STONE = range(5)
TILE_NAMES = {GRASS: "grass", DIRT: "dirt", SAND: "sand", WATER: "water", STONE: "stone"}
TILE_COLORS = {
    GRASS: (86, 156, 70),
    DIRT: (134, 96, 62),
    SAND: (214, 196, 132),
    WATER: (52, 104, 186),
    STONE: (118, 118, 124),
}
SOLID = {WATER, STONE}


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
    for y in range(cy - 5, cy + 6):
        for x in range(cx - 5, cx + 6):
            world[y][x] = GRASS
    return world


def shade(color, x, y):
    """Small per-tile brightness jitter so blocks read as individual blocks."""
    j = ((x * 73856093) ^ (y * 19349663)) % 17 - 8
    return tuple(max(0, min(255, c + j)) for c in color)


def describe_surroundings(world, x, y, radius=6):
    """Short text summary of the terrain around a point, for the LLM."""
    counts = {}
    for ty in range(int(y) - radius, int(y) + radius + 1):
        for tx in range(int(x) - radius, int(x) + radius + 1):
            if 0 <= tx < GRID_W and 0 <= ty < GRID_H:
                name = TILE_NAMES[world[ty][tx]]
                counts[name] = counts.get(name, 0) + 1
    total = sum(counts.values()) or 1
    parts = sorted(counts.items(), key=lambda kv: -kv[1])
    return ", ".join(f"{name} {100 * n // total}%" for name, n in parts)


class Character:
    def __init__(self, x, y):
        self.x, self.y = x, y  # centre, in tile units

    def blocked(self, world, x, y):
        half = CHAR_SIZE / 2
        for cx in (x - half, x + half - 1e-6):
            for cy in (y - half, y + half - 1e-6):
                tx, ty = int(cx), int(cy)
                if not (0 <= tx < GRID_W and 0 <= ty < GRID_H):
                    return True
                if world[ty][tx] in SOLID:
                    return True
        return False

    def move(self, world, dx, dy):
        """Move each axis separately so characters slide along walls.

        Returns True if the character moved at all.
        """
        moved = False
        if dx and not self.blocked(world, self.x + dx, self.y):
            self.x += dx
            moved = True
        if dy and not self.blocked(world, self.x, self.y + dy):
            self.y += dy
            moved = True
        return moved

    def contains(self, x, y, margin=0.25):
        half = CHAR_SIZE / 2 + margin
        return abs(x - self.x) <= half and abs(y - self.y) <= half


class Wanderer(Character):
    """Runs around on its own: random headings, short pauses, and it drifts
    back towards the player when it has wandered too far away."""

    LEASH = 20.0  # tiles

    def __init__(self, x, y, seed=None):
        super().__init__(x, y)
        self.rng = random.Random(seed)
        self.heading = (0.0, 0.0)
        self.timer = 0.0
        self.speed = WALK_SPEED * 0.8

    def pick_heading(self, home):
        if self.rng.random() < 0.25:
            self.heading = (0.0, 0.0)
            self.timer = self.rng.uniform(0.5, 2.0)
            return
        angle = self.rng.uniform(0, 2 * math.pi)
        dist = math.hypot(home.x - self.x, home.y - self.y)
        if dist > self.LEASH:
            towards = math.atan2(home.y - self.y, home.x - self.x)
            angle = towards + self.rng.uniform(-0.6, 0.6)
        self.heading = (math.cos(angle), math.sin(angle))
        self.timer = self.rng.uniform(1.0, 3.5)
        self.speed = self.rng.choice((WALK_SPEED * 0.6, WALK_SPEED, RUN_SPEED * 0.8))

    def update(self, world, dt, home, paused=False):
        if paused:
            return
        self.timer -= dt
        if self.timer <= 0:
            self.pick_heading(home)
        hx, hy = self.heading
        if (hx or hy) and not self.move(world, hx * self.speed * dt, hy * self.speed * dt):
            self.pick_heading(home)

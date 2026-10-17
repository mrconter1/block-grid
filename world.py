"""The block world (a heightmap of block columns) and the characters in it."""

import random

GRID_W = GRID_H = 250
MAX_HEIGHT = 32
SEA_LEVEL = 4      # water surface: water columns are this high
WALK_SPEED = 6.0   # blocks per second
RUN_SPEED = 12.0
CHAR_SIZE = 0.7    # footprint, in blocks
CHAR_HEIGHT = 1.6
GRAVITY = 30.0     # blocks per second squared
JUMP_SPEED = 8.7   # rises ~1.26 blocks: clears one block, never two

GRASS, DIRT, SAND, WATER, STONE = range(5)
TILE_NAMES = {GRASS: "grass", DIRT: "dirt", SAND: "sand", WATER: "water", STONE: "stone"}
TILE_COLORS = {
    GRASS: (86, 156, 70),
    DIRT: (134, 96, 62),
    SAND: (214, 196, 132),
    WATER: (52, 104, 186),
    STONE: (118, 118, 124),
}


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


def shade(color, x, y):
    """Small per-block brightness jitter so blocks read as individual blocks."""
    j = ((x * 73856093) ^ (y * 19349663)) % 17 - 8
    return tuple(max(0, min(255, c + j)) for c in color)


def layer_below(top, depth):
    """What lies `depth` blocks under an untouched column's top block."""
    if depth == 0:
        return top
    if top in (GRASS, DIRT) and depth <= 2:
        return DIRT
    if top in (SAND, WATER) and depth <= 2:
        return SAND
    return STONE


class World:
    """height[y][x] blocks fill z = 0 .. height-1 of each column; top[y][x] is
    the type of the highest one. Untouched columns derive their lower layers
    from the top type; columns the player has edited are stored block by block."""

    def __init__(self, height, top):
        self.height, self.top = height, top
        self.edited = {}  # (x, y) -> [type at z=0, z=1, ...]
        self.version = 0  # bumped on every change, so renderers know to rebuild

    def inside(self, x, y):
        return 0 <= x < GRID_W and 0 <= y < GRID_H

    def block(self, x, y, z):
        """Type of the block at integer (x, y, z), or None for air / outside."""
        if not self.inside(x, y) or z < 0 or z >= self.height[y][x]:
            return None
        col = self.edited.get((x, y))
        if col is not None:
            return col[z]
        return layer_below(self.top[y][x], self.height[y][x] - 1 - z)

    def column(self, x, y):
        col = self.edited.get((x, y))
        if col is None:
            col = [self.block(x, y, z) for z in range(self.height[y][x])]
            self.edited[(x, y)] = col
        return col

    def remove_top(self, x, y):
        col = self.column(x, y)
        kind = col.pop()
        self.height[y][x] = len(col)
        self.top[y][x] = col[-1] if col else STONE
        self.version += 1
        return kind

    def place_top(self, x, y, kind):
        col = self.column(x, y)
        col.append(kind)
        self.height[y][x] = len(col)
        self.top[y][x] = kind
        self.version += 1

    def walkable(self, x, y):
        return self.inside(x, y) and self.top[y][x] != WATER


def generate_world(seed=None):
    rng = random.Random(seed)
    coarse = value_noise(GRID_W, GRID_H, 32, rng)
    fine = value_noise(GRID_W, GRID_H, 8, rng)
    height = [[0] * GRID_W for _ in range(GRID_H)]
    top = [[GRASS] * GRID_W for _ in range(GRID_H)]
    for y in range(GRID_H):
        for x in range(GRID_W):
            n = coarse[y][x] * 0.75 + fine[y][x] * 0.25
            if n < 0.30:
                height[y][x], top[y][x] = SEA_LEVEL, WATER
                continue
            # gentle rolling land, then much steeper mountains (cliffs that need a path)
            h = SEA_LEVEL + 1 + (n - 0.30) * 14
            if n > 0.62:
                h += (n - 0.62) * 70
            height[y][x] = min(MAX_HEIGHT - 4, int(h))
            if n < 0.34:
                top[y][x] = SAND
            elif n > 0.70:
                top[y][x] = STONE
            elif n > 0.62:
                top[y][x] = DIRT
            else:
                top[y][x] = GRASS
    # a flat, grassy spawn area in the centre
    cx, cy = GRID_W // 2, GRID_H // 2
    spawn_h = max(SEA_LEVEL + 1, height[cy][cx])
    for y in range(cy - 5, cy + 6):
        for x in range(cx - 5, cx + 6):
            height[y][x], top[y][x] = spawn_h, GRASS
    return World(height, top)


class Character:
    """A box CHAR_SIZE wide standing with its feet at height z."""

    def __init__(self, x, y, z=0.0):
        self.x, self.y, self.z = x, y, z
        self.vz = 0.0
        self.on_ground = False

    def footprint(self, x, y):
        half = CHAR_SIZE / 2
        for cx in (x - half, x + half - 1e-6):
            for cy in (y - half, y + half - 1e-6):
                yield int(cx), int(cy)

    def floor(self, world, x=None, y=None):
        """Highest column under the footprint (where the feet would rest)."""
        x = self.x if x is None else x
        y = self.y if y is None else y
        return max(world.height[ty][tx] for tx, ty in self.footprint(x, y) if world.inside(tx, ty))

    def blocked(self, world, x, y, z):
        """Would the box with feet at z overlap a block or water at (x, y)?"""
        for tx, ty in self.footprint(x, y):
            if not world.walkable(tx, ty) or world.height[ty][tx] > z + 1e-6:
                return True
        return False

    def move(self, world, dx, dy):
        """Horizontal move, each axis separately so characters slide along walls.
        Returns True if the character moved at all."""
        moved = False
        if dx and not self.blocked(world, self.x + dx, self.y, self.z):
            self.x += dx
            moved = True
        if dy and not self.blocked(world, self.x, self.y + dy, self.z):
            self.y += dy
            moved = True
        return moved

    def jump(self):
        if not self.on_ground:
            return False
        self.vz, self.on_ground = JUMP_SPEED, False
        return True

    def step_ahead(self, world, dx, dy):
        """True if walking (dx, dy) runs into a one-block step that a jump would clear."""
        px, py = self.x + dx * 0.35, self.y + dy * 0.35
        return self.blocked(world, px, py, self.z) and not self.blocked(world, px, py, self.z + 1.0)

    def physics(self, world, dt):
        floor = self.floor(world)
        if self.z < floor:          # something was placed under us; stand on it
            self.z, self.vz = float(floor), 0.0
        if self.z > floor or self.vz > 0:
            self.vz -= GRAVITY * dt
            self.z += self.vz * dt
            if self.z <= floor:
                self.z, self.vz = float(floor), 0.0
        self.on_ground = self.z <= floor and self.vz <= 0

    def contains(self, x, y, margin=0.25):
        half = CHAR_SIZE / 2 + margin
        return abs(x - self.x) <= half and abs(y - self.y) <= half

"""The block world (a 3D grid of voxels) and the characters in it."""

import math
import random

import numpy as np

GRID_W = GRID_H = 250
MAX_HEIGHT = 40
SEA_LEVEL = 8      # water surface: water fills every open cell below this height
WALK_SPEED = 6.0   # blocks per second
RUN_SPEED = 12.0
CHAR_SIZE = 0.7    # footprint, in blocks
CHAR_HEIGHT = 1.6
GRAVITY = 30.0     # blocks per second squared
JUMP_SPEED = 8.7   # rises ~1.26 blocks: clears one block, never two
SWIM_SPEED = 0.55  # horizontal speed factor in water
SWIM_UP = 3.6      # blocks per second upwards while swimming
WATER_GRAVITY = 9.0
SINK_SPEED = 2.2
LEAP_SPEED = JUMP_SPEED  # out of the water: from floating height this only reaches a bank level with the surface

AIR, GRASS, DIRT, SAND, WATER, STONE = range(6)
TILE_NAMES = {GRASS: "grass", DIRT: "dirt", SAND: "sand", WATER: "water", STONE: "stone"}
TILE_COLORS = {
    GRASS: (86, 156, 70),
    DIRT: (134, 96, 62),
    SAND: (214, 196, 132),
    WATER: (52, 104, 186),
    STONE: (118, 118, 124),
}
BLOCKING = np.zeros(8, dtype=bool)   # what characters cannot walk through (water can be swum in)
BLOCKING[[GRASS, DIRT, SAND, STONE]] = True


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


def layer_types(top, depth):
    """Block type `depth` blocks under a column's top block of type `top` (numpy arrays)."""
    out = np.full(np.shape(top), STONE, dtype=np.uint8)
    top = np.asarray(top)
    out[depth == 0] = top[depth == 0]
    shallow = (depth >= 1) & (depth <= 2)
    out[shallow & np.isin(top, (GRASS, DIRT))] = DIRT
    out[shallow & np.isin(top, (SAND, WATER))] = SAND
    return out


class World:
    """voxels[y, x, z] holds the block type (AIR = 0) of every cell. height[y, x] is
    one above the highest non-air block of a column and top[y, x] its type; both are
    kept up to date for the map, the status and quick checks."""

    def __init__(self, voxels):
        self.voxels = voxels
        self.height = np.zeros((GRID_H, GRID_W), dtype=np.int64)
        self.top = np.zeros((GRID_H, GRID_W), dtype=np.int64)
        self.version = 0     # bumped on every change
        self.dirty = set()   # columns changed since the renderer last looked
        filled = voxels != AIR
        highest = MAX_HEIGHT - 1 - np.argmax(filled[:, :, ::-1], axis=2)
        any_filled = filled.any(axis=2)
        self.height = np.where(any_filled, highest + 1, 0).astype(np.int64)
        self.top = np.where(any_filled, np.take_along_axis(voxels, highest[:, :, None], 2)[:, :, 0], AIR)
        self.top = self.top.astype(np.int64)

    def inside(self, x, y):
        return 0 <= x < GRID_W and 0 <= y < GRID_H

    def block(self, x, y, z):
        """Type of the block at integer (x, y, z), or None for air / outside."""
        if not self.inside(x, y) or not 0 <= z < MAX_HEIGHT:
            return None
        kind = int(self.voxels[y, x, z])
        return kind or None

    def blocking(self, x, y, z):
        """Does the cell stop a character? Outside the world sideways does; below the
        world counts as solid ground, above it as air."""
        if not self.inside(x, y):
            return True
        if z < 0:
            return True
        if z >= MAX_HEIGHT:
            return False
        return bool(BLOCKING[self.voxels[y, x, z]])

    def set_block(self, x, y, z, kind):
        self.voxels[y, x, z] = kind or AIR
        self._column_changed(x, y)
        self.version += 1
        self.dirty.add((x, y))

    def _column_changed(self, x, y):
        filled = np.nonzero(self.voxels[y, x])[0]
        if len(filled):
            self.height[y, x] = filled[-1] + 1
            self.top[y, x] = self.voxels[y, x, filled[-1]]
        else:
            self.height[y, x], self.top[y, x] = 0, AIR

    # the column-top helpers the click logic still uses
    def remove_top(self, x, y):
        z = int(self.height[y, x]) - 1
        kind = self.block(x, y, z)
        self.set_block(x, y, z, AIR)
        return kind

    def place_top(self, x, y, kind):
        self.set_block(x, y, int(self.height[y, x]), kind)

    def water(self, x, y, z):
        return self.inside(x, y) and 0 <= z < MAX_HEIGHT and self.voxels[y, x, z] == WATER


def generate_world(seed=None):
    rng = random.Random(seed)
    coarse = value_noise(GRID_W, GRID_H, 32, rng)
    fine = value_noise(GRID_W, GRID_H, 8, rng)
    height = np.zeros((GRID_H, GRID_W), dtype=np.int64)
    top = np.full((GRID_H, GRID_W), GRASS, dtype=np.uint8)
    for y in range(GRID_H):
        for x in range(GRID_W):
            n = coarse[y][x] * 0.75 + fine[y][x] * 0.25
            if n < 0.30:
                # sea floor: one block under the surface at the shore, deeper further out
                height[y, x] = max(2, SEA_LEVEL - 1 - int((0.30 - n) * 45))
                top[y, x] = SAND
                continue
            if n < 0.322:
                # the water's edge: a strip of beach level with the surface, where you can
                # climb out of the water
                height[y, x], top[y, x] = SEA_LEVEL, SAND
                continue
            # gentle rolling land, then much steeper mountains (cliffs that need a path)
            h = SEA_LEVEL + 1 + (n - 0.30) * 14
            if n > 0.62:
                h += (n - 0.62) * 70
            height[y, x] = min(MAX_HEIGHT - 4, int(h))
            if n < 0.34:
                top[y, x] = SAND
            elif n > 0.70:
                top[y, x] = STONE
            elif n > 0.62:
                top[y, x] = DIRT
            else:
                top[y, x] = GRASS
    # a flat, grassy spawn area in the centre
    cx, cy = GRID_W // 2, GRID_H // 2
    spawn_h = max(SEA_LEVEL + 1, height[cy, cx])
    height[cy - 5:cy + 6, cx - 5:cx + 6] = spawn_h
    top[cy - 5:cy + 6, cx - 5:cx + 6] = GRASS
    # fill the voxels column by column: top block, the layers under it, and water above
    # the ground up to sea level
    voxels = np.zeros((GRID_H, GRID_W, MAX_HEIGHT), dtype=np.uint8)
    for z in range(MAX_HEIGHT):
        depth = height - 1 - z
        layer = layer_types(top, depth)
        voxels[:, :, z] = np.where(depth >= 0, layer, WATER if z < SEA_LEVEL else AIR)
    return World(voxels)


class Character:
    """A box CHAR_SIZE wide and CHAR_HEIGHT tall, standing with its feet at height z."""

    def __init__(self, x, y, z=0.0):
        self.x, self.y, self.z = x, y, z
        self.vz = 0.0
        self.on_ground = False
        self.in_water = False

    def footprint(self, x, y):
        half = CHAR_SIZE / 2
        for cx in (x - half, x + half - 1e-6):
            for cy in (y - half, y + half - 1e-6):
                yield math.floor(cx), math.floor(cy)

    def blocked(self, world, x, y, z):
        """Would the box with its feet at z overlap anything that blocks at (x, y)?"""
        z0, z1 = math.floor(z + 1e-6), math.floor(z + CHAR_HEIGHT - 1e-6)
        for tx, ty in set(self.footprint(x, y)):
            for tz in range(z0, z1 + 1):
                if world.blocking(tx, ty, tz):
                    return True
        return False

    def floor(self, world, x=None, y=None, z=None):
        """Height of the highest blocking surface under the feet (where they would rest)."""
        x = self.x if x is None else x
        y = self.y if y is None else y
        z = self.z if z is None else z
        best = 0
        for tx, ty in set(self.footprint(x, y)):
            tz = min(math.floor(z + 1e-6), MAX_HEIGHT) - 1 if z < MAX_HEIGHT else MAX_HEIGHT - 1
            while tz >= 0 and not world.blocking(tx, ty, tz):
                tz -= 1
            best = max(best, tz + 1)
        return best

    def move(self, world, dx, dy):
        """Horizontal move, each axis separately so characters slide along walls.
        Returns True if the character moved at all."""
        moved = False
        if self.in_water:
            dx, dy = dx * SWIM_SPEED, dy * SWIM_SPEED
        if dx and not self.blocked(world, self.x + dx, self.y, self.z):
            self.x += dx
            moved = True
        if dy and not self.blocked(world, self.x, self.y + dy, self.z):
            self.y += dy
            moved = True
        return moved

    def jump(self):
        """On the ground: a jump. In water: swim up, or leap out when the upper body is
        already out of the water (that is how you get up onto the shore)."""
        if self.in_water:
            if not self.water_at(self._world, 0.9):
                self.vz = max(self.vz, LEAP_SPEED)
            else:
                self.vz = max(self.vz, SWIM_UP)
            return True
        if not self.on_ground:
            return False
        self.vz, self.on_ground = JUMP_SPEED, False
        return True

    _world = None

    def water_at(self, world, height):
        """Is there water at this height above the feet (in the column under the centre)?"""
        return world is not None and world.water(math.floor(self.x), math.floor(self.y),
                                                 math.floor(self.z + height))

    def physics(self, world, dt):
        self._world = world
        self.in_water = self.water_at(world, 0.4)
        floor = self.floor(world)
        if self.z < floor:          # something appeared at our feet; stand on it
            self.z, self.vz = float(floor), 0.0
        if self.in_water and (self.z > floor or self.vz > 0):
            # buoyant: slow sinking, and swimming up does not stop at once
            self.vz = max(-SINK_SPEED, self.vz - WATER_GRAVITY * dt)
            new_z = self.z + self.vz * dt
            if self.vz > 0 and self.blocked(world, self.x, self.y, new_z):
                self.vz = 0.0
            else:
                self.z = new_z
            if self.z <= floor:
                self.z, self.vz = float(floor), 0.0
        elif self.z > floor or self.vz > 0:
            self.vz -= GRAVITY * dt
            new_z = self.z + self.vz * dt
            if self.vz > 0 and self.blocked(world, self.x, self.y, new_z):
                self.vz = 0.0       # bumped the head
            else:
                self.z = new_z
            if self.z <= floor:
                self.z, self.vz = float(floor), 0.0
        self.on_ground = self.z <= floor and self.vz <= 0

    def contains(self, x, y, margin=0.25):
        half = CHAR_SIZE / 2 + margin
        return abs(x - self.x) <= half and abs(y - self.y) <= half

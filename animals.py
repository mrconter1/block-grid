"""Animals: cows that amble around, graze, avoid water and hop up one-block steps."""

import math
import random

from world import GRASS, GRID_H, GRID_W, WATER, Character

COW_SPEED = 1.4   # blocks per second
COW_COLOR = (238, 236, 230)


class Cow(Character):
    radius = 0.55
    height = 1.5

    def __init__(self, x, y, z, rng):
        super().__init__(x, y, z)
        self.rng = rng
        self.facing = rng.uniform(0, 2 * math.pi)
        self.heading = None          # None: standing still (grazing)
        self.timer = rng.uniform(0, 4)

    def water_ahead(self, world, hx, hy):
        x, y = math.floor(self.x + hx * 1.1), math.floor(self.y + hy * 1.1)
        h = world.height[y, x] if world.inside(x, y) else 0
        return not world.inside(x, y) or world.top[y, x] == WATER or world.block(x, y, int(self.z) - 1) == WATER

    def update(self, world, dt):
        self.timer -= dt
        if self.timer <= 0:
            if self.rng.random() < 0.45:
                self.heading, self.timer = None, self.rng.uniform(2, 6)          # graze a while
            else:
                a = self.rng.uniform(0, 2 * math.pi)
                self.heading, self.timer = (math.cos(a), math.sin(a)), self.rng.uniform(2, 5)
        if self.heading:
            hx, hy = self.heading
            if self.water_ahead(world, hx, hy):
                self.heading, self.timer = None, self.rng.uniform(0.5, 1.5)      # turn back from water
            else:
                px, py = self.x + hx * 0.5, self.y + hy * 0.5
                if self.blocked(world, px, py, self.z) and not self.blocked(world, px, py, self.z + 1.0):
                    self.jump()                                                   # hop up a step
                if not self.move(world, hx * COW_SPEED * dt, hy * COW_SPEED * dt):
                    self.timer = min(self.timer, 0.3)                             # stuck: pick another way
        self.physics(world, dt)


def spawn_cows(world, centre, count=14, seed=5):
    """Herds of cows on grass around `centre`."""
    rng = random.Random(seed)
    cows = []
    cx, cy = centre
    tries = 0
    while len(cows) < count and tries < 4000:
        tries += 1
        herd_x, herd_y = cx + rng.uniform(-45, 45), cy + rng.uniform(-45, 45)
        for _ in range(rng.randint(2, 4)):
            x, y = herd_x + rng.uniform(-4, 4), herd_y + rng.uniform(-4, 4)
            tx, ty = int(x), int(y)
            if not (2 < tx < GRID_W - 2 and 2 < ty < GRID_H - 2) or world.top[ty, tx] != GRASS:
                continue
            if abs(x - cx) < 6 and abs(y - cy) < 6:
                continue
            cow = Cow(tx + 0.5, ty + 0.5, 0.0, random.Random(rng.random()))
            cow.z = float(cow.floor(world, z=40))
            cows.append(cow)
            if len(cows) >= count:
                break
    return cows

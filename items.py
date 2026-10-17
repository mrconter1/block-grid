"""Inventories, breaking blocks, and the blocks lying on the ground.

Everything here is shared by the player and Claude: both have an Inventory,
break blocks with the same timings, and pick up drops the same way.
"""

import math
import random

from world import (AIR, CHEST, COAL_ORE, COBBLESTONE, CRAFTING_TABLE, DIRT, FURNACE, GRASS, GRAVEL, IRON_ORE, LEAVES,
                   LOG, PLANKS, RED_FLOWER, SAND, SNOW, STONE, TALL_GRASS, TILE_COLORS, TILE_NAMES, WATER,
                   YELLOW_FLOWER, GLASS, DOOR, STONE_BRICKS, Character)

# items that are not blocks (ids from 100, so they never clash with block types)
STICK, COAL, IRON_INGOT, BUCKET, WATER_BUCKET, WOODEN_PICKAXE, STONE_PICKAXE = range(100, 107)
ITEM_NAMES = {STICK: "stick", COAL: "coal", IRON_INGOT: "iron_ingot", BUCKET: "bucket",
              WATER_BUCKET: "water_bucket", WOODEN_PICKAXE: "wooden_pickaxe", STONE_PICKAXE: "stone_pickaxe"}
ITEM_COLORS = {STICK: (140, 104, 60), COAL: (36, 36, 40), IRON_INGOT: (200, 198, 196), BUCKET: (170, 170, 176),
               WATER_BUCKET: (70, 110, 200), WOODEN_PICKAXE: (160, 124, 72), STONE_PICKAXE: (128, 128, 132)}
NAMES = {**TILE_NAMES, **ITEM_NAMES}
BY_NAME = {name: kind for kind, name in NAMES.items()}
COLORS = {**TILE_COLORS, **ITEM_COLORS}
ONE_PER_SLOT = (BUCKET, WATER_BUCKET, WOODEN_PICKAXE, STONE_PICKAXE)   # tools do not stack
PICKAXE_SPEED = {WOODEN_PICKAXE: 2.0, STONE_PICKAXE: 3.0}               # on stone-like blocks
STONY = (STONE, COBBLESTONE, COAL_ORE, IRON_ORE, FURNACE, STONE_BRICKS)


def name_of(kind):
    return NAMES.get(kind, str(kind))


def is_block(kind):
    return kind is not None and kind < 100


STACK = 64
HOTBAR = 9
SLOTS = 36                  # 9 in the item bar, 27 more in the backpack
BREAK_TIME = {   # seconds of holding; water cannot be broken
    GRASS: 0.5, DIRT: 0.6, SAND: 0.5, STONE: 1.5, LOG: 1.0, LEAVES: 0.3, COAL_ORE: 1.8, IRON_ORE: 2.0,
    GRAVEL: 0.6, PLANKS: 0.8, CRAFTING_TABLE: 0.8, CHEST: 0.8, FURNACE: 1.8, TALL_GRASS: 0.05,
    RED_FLOWER: 0.05, YELLOW_FLOWER: 0.05, SNOW: 0.3, COBBLESTONE: 1.5,
    GLASS: 0.4, DOOR: 0.8, STONE_BRICKS: 1.5,
}
# what a broken block leaves behind (None: nothing); anything not listed drops itself
DROPS_AS = {STONE: COBBLESTONE, GRASS: DIRT, LEAVES: None, TALL_GRASS: None, SNOW: None, COAL_ORE: COAL}


def drop_of(kind):
    return DROPS_AS.get(kind, kind)
PICKUP_RADIUS = 1.4         # blocks
PICKUP_DELAY = 0.5          # seconds before a fresh drop can be picked up
ITEM_SIZE = 0.28


def breakable(kind):
    return kind in BREAK_TIME


class Inventory:
    """slots[i] is None or [kind, count]. Slots 0-8 are the item bar; `selected` is one of them."""

    def __init__(self, size=SLOTS):
        self.slots = [None] * size
        self.selected = 0

    def __len__(self):
        return len(self.slots)

    def stack_size(self, kind):
        return 1 if kind in ONE_PER_SLOT else STACK

    def add(self, kind, count=1):
        """Put things in: onto matching stacks first, the item bar before the backpack.
        Returns how many did not fit."""
        limit = self.stack_size(kind)
        for slot in self.slots:
            if count and slot and slot[0] == kind and slot[1] < limit:
                moved = min(count, limit - slot[1])
                slot[1] += moved
                count -= moved
        for i in range(len(self.slots)):
            if count and self.slots[i] is None:
                moved = min(count, limit)
                self.slots[i] = [kind, moved]
                count -= moved
        return count

    def remove(self, kind, count=1):
        """Take things out, from the last slots first. Returns how many were taken."""
        taken = 0
        for i in reversed(range(len(self.slots))):
            slot = self.slots[i]
            if taken < count and slot and slot[0] == kind:
                n = min(count - taken, slot[1])
                slot[1] -= n
                taken += n
                if slot[1] <= 0:
                    self.slots[i] = None
        return taken

    def room_for(self, kind):
        return any(s is None or (s[0] == kind and s[1] < self.stack_size(kind)) for s in self.slots)

    @property
    def selected_kind(self):
        slot = self.slots[self.selected]
        return slot[0] if slot else None

    def take_selected(self):
        """Use one of the selected block; returns its kind, or None if the slot is empty."""
        slot = self.slots[self.selected]
        if not slot:
            return None
        slot[1] -= 1
        if slot[1] <= 0:
            self.slots[self.selected] = None
        return slot[0]

    def count(self, kind):
        return sum(s[1] for s in self.slots if s and s[0] == kind)


class Breaker:
    """Holding 'break' on one block: progress builds while the target stays the same."""

    def __init__(self):
        self.target = None
        self.progress = 0.0     # seconds held on the current target

    def reset(self):
        self.target, self.progress = None, 0.0

    def hold(self, world, cell, dt, tool=None):
        """Keep breaking `cell` for dt seconds (faster with a pickaxe on stony blocks).
        Returns the broken block's kind when it breaks."""
        if cell != self.target:
            self.target, self.progress = cell, 0.0
        x, y, z = cell
        kind = world.block(x, y, z)
        if not breakable(kind):
            self.reset()
            return None
        self.progress += dt * (PICKAXE_SPEED.get(tool, 1.0) if kind in STONY else 1.0)
        if self.progress >= BREAK_TIME[kind]:
            self.reset()
            world.set_block(x, y, z, AIR)
            return kind
        return None

    def fraction(self, world):
        if not self.target:
            return 0.0
        kind = world.block(*self.target)
        return min(1.0, self.progress / BREAK_TIME[kind]) if breakable(kind) else 0.0


class Drop(Character):
    """A block lying around (or falling): a small cube with gravity, picked up by walking near."""

    def __init__(self, kind, x, y, z, rng):
        super().__init__(x, y, z)
        self.kind = kind
        self.age = 0.0
        angle = rng.uniform(0, 2 * math.pi)
        self.vx, self.vy = math.cos(angle) * 1.2, math.sin(angle) * 1.2
        self.vz = 4.0

    def update(self, world, dt):
        self.age += dt
        # a little hop sideways when it pops out, then it settles
        if self.vx or self.vy:
            self.move_small(world, self.vx * dt, self.vy * dt)
            damp = 0.0 if self.on_ground else 0.98
            self.vx, self.vy = self.vx * damp, self.vy * damp
            if abs(self.vx) < 0.05 and abs(self.vy) < 0.05:
                self.vx = self.vy = 0.0
        self.physics(world, dt)

    def move_small(self, world, dx, dy):
        if not self.blocked(world, self.x + dx, self.y, self.z):
            self.x += dx
        if not self.blocked(world, self.x, self.y + dy, self.z):
            self.y += dy

    # a drop is much smaller than a character
    def footprint(self, x, y):
        yield math.floor(x), math.floor(y)

    def blocked(self, world, x, y, z):
        return world.blocking(math.floor(x), math.floor(y), math.floor(z + 0.01))


class Drops:
    """All blocks lying in the world."""

    def __init__(self):
        self.items = []
        self.rng = random.Random(7)

    def spawn(self, kind, x, y, z):
        """A block broken at cell (x, y, z) pops out of its centre."""
        self.items.append(Drop(kind, x + 0.5, y + 0.5, z + 0.3, self.rng))

    def update(self, world, dt, collectors):
        """Move the drops; collectors is [(character, inventory, on_pickup)]. Returns the
        pickups as [(inventory, kind)]."""
        picked = []
        for item in list(self.items):
            item.update(world, dt)
            if item.age < PICKUP_DELAY:
                continue
            for char, inv, on_pickup in collectors:
                if (math.hypot(item.x - char.x, item.y - char.y) <= PICKUP_RADIUS
                        and -1.0 <= item.z - char.z <= 2.0 and inv.room_for(item.kind)):
                    inv.add(item.kind)
                    self.items.remove(item)
                    if on_pickup:
                        on_pickup(item.kind)
                    picked.append((inv, item.kind))
                    break
        return picked

"""Recipes and crafting. Shared by the player (the inventory panel) and Claude (craft())."""

from items import (BUCKET, COAL, IRON_INGOT, STICK, STONE_PICKAXE, WOODEN_PICKAXE, name_of)
from world import CHEST, COBBLESTONE, CRAFTING_TABLE, DOOR, FURNACE, GLASS, IRON_ORE, LOG, PLANKS, SAND, STONE_BRICKS

STATION_RANGE = 4.5   # blocks: how close a crafting table or furnace must be

# name, what it makes, how many, what it takes, which station must be nearby (None: anywhere)
RECIPES = [
    ("planks", PLANKS, 4, {LOG: 1}, None),
    ("sticks", STICK, 4, {PLANKS: 2}, None),
    ("crafting_table", CRAFTING_TABLE, 1, {PLANKS: 4}, None),
    ("chest", CHEST, 1, {PLANKS: 8}, CRAFTING_TABLE),
    ("furnace", FURNACE, 1, {COBBLESTONE: 8}, CRAFTING_TABLE),
    ("wooden_pickaxe", WOODEN_PICKAXE, 1, {PLANKS: 3, STICK: 2}, CRAFTING_TABLE),
    ("stone_pickaxe", STONE_PICKAXE, 1, {COBBLESTONE: 3, STICK: 2}, CRAFTING_TABLE),
    ("iron_ingot", IRON_INGOT, 1, {IRON_ORE: 1, COAL: 1}, FURNACE),
    ("bucket", BUCKET, 1, {IRON_INGOT: 3}, CRAFTING_TABLE),
    ("door", DOOR, 2, {PLANKS: 4}, CRAFTING_TABLE),              # two blocks: one doorway
    ("stone_bricks", STONE_BRICKS, 4, {COBBLESTONE: 4}, CRAFTING_TABLE),
    ("glass", GLASS, 4, {SAND: 4, COAL: 1}, FURNACE),
]
BY_NAME = {r[0]: r for r in RECIPES}
from items import BY_NAME as BY_NAME_KIND  # noqa: E402  item name -> id


def station_near(world, x, y, z, station):
    """Is there a block of type `station` within STATION_RANGE of (x, y, z)?"""
    r = int(STATION_RANGE) + 1
    for tz in range(int(z) - 2, int(z) + 4):
        for ty in range(int(y) - r, int(y) + r + 1):
            for tx in range(int(x) - r, int(x) + r + 1):
                if world.block(tx, ty, tz) == station and \
                        ((tx + 0.5 - x) ** 2 + (ty + 0.5 - y) ** 2 + (tz + 0.5 - z - 1) ** 2) ** 0.5 <= STATION_RANGE:
                    return True
    return False


def missing(inv, recipe, world, char):
    """Why a recipe cannot be made right now ("" if it can)."""
    _name, _out, _count, needs, station = recipe
    short = [f"{name_of(k)} x{n - inv.count(k)}" for k, n in needs.items() if inv.count(k) < n]
    if short:
        return "missing " + ", ".join(short)
    if station is not None and not station_near(world, char.x, char.y, char.z, station):
        return f"needs a {name_of(station)} within {STATION_RANGE:g} blocks"
    return ""


def craft(inv, recipe, world, char):
    """Make one batch of a recipe. Returns "" on success, or the reason it could not."""
    why = missing(inv, recipe, world, char)
    if why:
        return why
    _name, out, count, needs, _station = recipe
    for kind, n in needs.items():
        inv.remove(kind, n)
    left = inv.add(out, count)
    if left:  # no room: give the ingredients back
        inv.remove(out, count - left)
        for kind, n in needs.items():
            inv.add(kind, n)
        return "no room in the inventory"
    return ""


def describe(recipe):
    name, out, count, needs, station = recipe
    return {"name": name, "makes": name_of(out), "count": count,
            "needs": {name_of(k): n for k, n in needs.items()},
            "station": name_of(station) if station is not None else None}

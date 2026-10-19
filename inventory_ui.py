"""The item bar (bottom middle), the inventory panel with recipes (E, or a crafting table),
and the chest panel, drawn onto the UI canvas."""

from items import (BUCKET, COAL, HOTBAR, IRON_INGOT, STICK, STONE_PICKAXE, WATER_BUCKET, WOODEN_PICKAXE, COLORS,
                   name_of)
from ui import S, font
from world import PLANTS

SLOT = S(56)
GAP = S(4)
ICON = S(34)
ROW = S(44)          # recipe row height
RECIPES_W = S(360)   # recipe column width


def shade(rgb, f):
    return tuple(min(255, int(c * f)) for c in rgb)


def block_icon(pygame, kind, size=ICON):
    """A little picture of a block or item."""
    surf = pygame.Surface((size, size), pygame.SRCALPHA)
    w = h = size
    rgb = COLORS[kind]
    draw = pygame.draw
    if kind in PLANTS:
        draw.line(surf, (60, 130, 50), (w * 0.5, h * 0.95), (w * 0.5, h * 0.45), max(2, size // 12))
        if kind == PLANTS[0]:
            for dx in (-0.25, -0.1, 0.12, 0.28):
                draw.line(surf, rgb, (w * (0.5 + dx * 0.3), h * 0.95), (w * (0.5 + dx), h * 0.25), max(2, size // 14))
        else:
            draw.circle(surf, rgb, (w * 0.5, h * 0.35), size * 0.2)
            draw.circle(surf, (240, 210, 70), (w * 0.5, h * 0.35), size * 0.07)
        return surf
    if kind == STICK:
        draw.line(surf, rgb, (w * 0.2, h * 0.85), (w * 0.8, h * 0.15), max(3, size // 8))
        return surf
    if kind == COAL:
        draw.polygon(surf, rgb, [(w * .25, h * .35), (w * .55, h * .2), (w * .8, h * .4), (w * .7, h * .75), (w * .3, h * .78)])
        draw.circle(surf, (70, 70, 76), (w * 0.45, h * 0.42), size * 0.06)
        return surf
    if kind == IRON_INGOT:
        draw.polygon(surf, rgb, [(w * .15, h * .7), (w * .3, h * .4), (w * .85, h * .4), (w * .7, h * .7)])
        draw.polygon(surf, shade(rgb, 0.75), [(w * .15, h * .7), (w * .7, h * .7), (w * .7, h * .8), (w * .15, h * .8)])
        return surf
    if kind in (BUCKET, WATER_BUCKET):
        body = [(w * .2, h * .3), (w * .8, h * .3), (w * .7, h * .85), (w * .3, h * .85)]
        draw.polygon(surf, COLORS[BUCKET], body)
        draw.ellipse(surf, (70, 110, 200) if kind == WATER_BUCKET else (90, 90, 96), (w * .2, h * .22, w * .6, h * .16))
        draw.arc(surf, (90, 90, 96), (w * .25, h * .02, w * .5, h * .5), 0.2, 2.9, max(2, size // 16))
        return surf
    if kind in (WOODEN_PICKAXE, STONE_PICKAXE):
        draw.line(surf, COLORS[STICK], (w * 0.25, h * 0.88), (w * 0.62, h * 0.32), max(3, size // 9))
        head = COLORS[kind] if kind == STONE_PICKAXE else (176, 140, 88)
        draw.arc(surf, head, (w * 0.12, h * 0.06, w * 0.8, h * 0.6), 0.5, 2.6, max(4, size // 7))
        return surf
    top = [(w * 0.5, h * 0.06), (w * 0.95, h * 0.30), (w * 0.5, h * 0.54), (w * 0.05, h * 0.30)]
    left = [(w * 0.05, h * 0.30), (w * 0.5, h * 0.54), (w * 0.5, h * 0.96), (w * 0.05, h * 0.72)]
    right = [(w * 0.5, h * 0.54), (w * 0.95, h * 0.30), (w * 0.95, h * 0.72), (w * 0.5, h * 0.96)]
    draw.polygon(surf, shade(rgb, 1.12), top)
    draw.polygon(surf, shade(rgb, 0.80), left)
    draw.polygon(surf, shade(rgb, 0.62), right)
    for poly in (top, left, right):
        draw.polygon(surf, (25, 25, 30), poly, 1)
    return surf


class InventoryUI:
    """mode: None (just the item bar), "inventory" (with recipes) or "chest" (with a chest)."""

    def __init__(self, pygame, canvas, inventory, recipes=None):
        self.pg, self.canvas, self.inv = pygame, canvas, inventory
        self.recipes = recipes          # (list of recipes, can_make(recipe) -> reason, craft(recipe) -> reason)
        self.font = font(pygame, "segoeui", 15, bold=True)
        self.name_font = font(pygame, "segoeui", 14)
        self.small = font(pygame, "segoeui", 12)
        self.icons = {}
        self.mode = None
        self.chest = None               # the chest's Inventory while one is open
        self.held = None                # a stack picked up with the mouse
        self.slot_rects = {}            # (inventory, index) -> Rect, from the last draw
        self.recipe_rects = []          # (Rect, recipe)
        self.message, self.message_at = "", 0.0

    @property
    def open(self):
        return self.mode is not None

    def icon(self, kind):
        if kind not in self.icons:
            self.icons[kind] = block_icon(self.pg, kind)
        return self.icons[kind]

    # --- opening and closing --------------------------------------------------------

    def toggle(self):
        if self.open:
            self.close()
        else:
            self.mode = "inventory"

    def open_chest(self, chest):
        self.mode, self.chest = "chest", chest

    def close(self):
        self.mode, self.chest = None, None
        self.put_back()

    def put_back(self):
        if self.held:
            left = self.inv.add(*self.held)
            self.held = [self.held[0], left] if left else None

    # --- layout -----------------------------------------------------------------

    def hotbar_rects(self):
        sw, sh = self.canvas.get_viewport().size
        width = HOTBAR * SLOT + (HOTBAR - 1) * GAP
        x0, y0 = (sw - width) // 2, sh - SLOT - S(18)
        return {(self.inv, i): self.pg.Rect(x0 + i * (SLOT + GAP), y0, SLOT, SLOT) for i in range(HOTBAR)}

    def grid(self, inv, first, count, x0, y0):
        rects = {}
        for i in range(first, first + count):
            row, col = divmod(i - first, HOTBAR)
            rects[(inv, i)] = self.pg.Rect(x0 + col * (SLOT + GAP), y0 + row * (SLOT + GAP), SLOT, SLOT)
        return rects

    def panel_layout(self):
        sw, sh = self.canvas.get_viewport().size
        width = HOTBAR * SLOT + (HOTBAR - 1) * GAP
        rows = (len(self.inv) - HOTBAR) // HOTBAR
        inv_h = (rows + 1) * SLOT + rows * GAP + S(18)
        chest_h = 0
        if self.mode == "chest":
            crows = len(self.chest) // HOTBAR
            chest_h = crows * SLOT + (crows - 1) * GAP + S(40)
        extra_w = RECIPES_W + S(24) if self.mode == "inventory" and self.recipes else 0
        total_w = width + extra_w
        x0 = (sw - total_w) // 2
        y0 = (sh - inv_h - chest_h) // 2 + chest_h
        rects = {}
        if self.mode == "chest":
            rects.update(self.grid(self.chest, 0, len(self.chest), x0, y0 - chest_h + S(10)))
        rects.update(self.grid(self.inv, HOTBAR, len(self.inv) - HOTBAR, x0, y0))
        hot_y = y0 + rows * (SLOT + GAP) + S(18)
        rects.update({(self.inv, i): self.pg.Rect(x0 + i * (SLOT + GAP), hot_y, SLOT, SLOT) for i in range(HOTBAR)})
        recipes_h = len(self.recipes[0]) * (ROW + S(4)) if extra_w else 0
        body_h = max(inv_h + chest_h, recipes_h + S(30))
        panel = self.pg.Rect(x0 - S(16), y0 - chest_h - S(40), total_w + S(32), body_h + S(56))
        recipes_box = self.pg.Rect(x0 + width + S(24), y0 - S(4), RECIPES_W, recipes_h) if extra_w else None
        return rects, panel, recipes_box

    # --- input ------------------------------------------------------------------

    def slot_at(self, pos):
        for key, rect in self.slot_rects.items():
            if rect.collidepoint(pos):
                return key
        return None

    def click(self, pos, now=0.0):
        """A left click on the UI. Returns True if it was on the UI (so the world ignores it)."""
        if self.open and self.recipes:
            for rect, recipe in self.recipe_rects:
                if rect.collidepoint(pos):
                    why = self.recipes[2](recipe)
                    self.message = why or f"made {recipe[2]} {name_of(recipe[1]).replace('_', ' ')}"
                    self.message_at = now
                    return True
        key = self.slot_at(pos)
        if key is None:
            return self.open  # clicks around the open panel do nothing in the world
        inv, i = key
        if not self.open:
            self.inv.selected = i  # clicking the item bar selects a slot
            return True
        slots = inv.slots
        limit = inv.stack_size(self.held[0]) if self.held else 0
        if self.held is None:
            self.held, slots[i] = slots[i], None
        elif slots[i] is None:
            slots[i], self.held = self.held, None
        elif slots[i][0] == self.held[0] and slots[i][1] < limit:
            moved = min(self.held[1], limit - slots[i][1])
            slots[i][1] += moved
            self.held[1] -= moved
            if self.held[1] <= 0:
                self.held = None
        else:
            slots[i], self.held = self.held, slots[i]
        return True

    # --- drawing ----------------------------------------------------------------

    def draw_slot(self, surf, rect, slot, selected=False):
        pg = self.pg
        pg.draw.rect(surf, (20, 22, 28, 235), rect, border_radius=S(6))
        pg.draw.rect(surf, (255, 255, 255, 235) if selected else (90, 95, 110, 220), rect,
                     width=S(3) if selected else S(1), border_radius=S(6))
        if slot:
            kind, count = slot
            surf.blit(self.icon(kind), (rect.centerx - ICON // 2, rect.centery - ICON // 2 - S(2)))
            if count > 1:
                text = self.font.render(str(count), True, (255, 255, 255))
                surf.blit(self.font.render(str(count), True, (0, 0, 0)), (rect.right - text.get_width() - S(4), rect.bottom - text.get_height() - S(1)))
                surf.blit(text, (rect.right - text.get_width() - S(5), rect.bottom - text.get_height() - S(2)))

    def draw_recipes(self, surf, box, mouse_pos, now):
        pg = self.pg
        recipes, can_make, _craft = self.recipes
        surf.blit(self.font.render("Crafting (click to make)", True, (230, 230, 235)), (box.x, box.y - S(28)))
        self.recipe_rects = []
        tip = None
        for n, recipe in enumerate(recipes):
            rect = pg.Rect(box.x, box.y + n * (ROW + S(4)), box.w, ROW)
            why = can_make(recipe)
            hover = rect.collidepoint(mouse_pos)
            pg.draw.rect(surf, (44, 48, 60, 245) if hover else (34, 37, 46, 240), rect, border_radius=S(6))
            name, out, count, needs, station = recipe
            icon = pg.transform.smoothscale(self.icon(out), (S(28), S(28)))
            if why:
                icon.set_alpha(90)
            surf.blit(icon, (rect.x + S(6), rect.y + (ROW - S(28)) // 2))
            color = (235, 235, 240) if not why else (120, 120, 130)
            label = name.replace("_", " ") + (f" x{count}" if count > 1 else "")
            surf.blit(self.name_font.render(label, True, color), (rect.x + S(42), rect.y + S(3)))
            need = ", ".join(f"{n_} {name_of(k).replace('_', ' ')}" for k, n_ in needs.items())
            if station is not None:
                need += f"   at a {name_of(station).replace('_', ' ')}"
            surf.blit(self.small.render(need, True, (150, 155, 170) if not why else (100, 100, 110)),
                      (rect.x + S(42), rect.y + S(23)))
            self.recipe_rects.append((rect, recipe))
            if hover and why:
                tip = why
        if tip:
            t = self.name_font.render(tip, True, (255, 200, 190))
            surf.blit(t, (mouse_pos[0] + S(14), mouse_pos[1] + S(10)))
        if self.message and now - self.message_at < 2.5:
            m = self.name_font.render(self.message, True, (200, 240, 200))
            surf.blit(m, (box.x, box.bottom + S(8)))

    def draw(self, mouse_pos, now=0.0):
        pg, surf = self.pg, self.canvas.surface
        if self.open:
            rects, panel, recipes_box = self.panel_layout()
            self.canvas.mark(surf.fill((0, 0, 0, 120)))
            pg.draw.rect(surf, (28, 30, 38, 250), panel, border_radius=S(10))
            title = "Chest" if self.mode == "chest" else "Inventory"
            surf.blit(self.font.render(title, True, (230, 230, 235)), (panel.x + S(16), panel.y + S(12)))
            if self.mode == "chest":
                first_inv = rects[(self.inv, HOTBAR)]
                surf.blit(self.font.render("Inventory", True, (200, 200, 210)), (first_inv.x, first_inv.y - S(26)))
            for (inv, i), rect in rects.items():
                self.draw_slot(surf, rect, inv.slots[i], selected=(inv is self.inv and i == self.inv.selected))
            self.slot_rects = rects
            if recipes_box:
                self.draw_recipes(surf, recipes_box, mouse_pos, now)
            else:
                self.recipe_rects = []
            hover = self.slot_at(mouse_pos)
            if hover is not None and hover[0].slots[hover[1]] and not self.held:
                kind = hover[0].slots[hover[1]][0]
                tip = self.name_font.render(name_of(kind).replace("_", " "), True, (255, 255, 255))
                surf.blit(tip, (mouse_pos[0] + S(14), mouse_pos[1] + S(10)))
            if self.held:
                surf.blit(self.icon(self.held[0]), (mouse_pos[0] - ICON // 2, mouse_pos[1] - ICON // 2))
                if self.held[1] > 1:
                    surf.blit(self.font.render(str(self.held[1]), True, (255, 255, 255)),
                              (mouse_pos[0] + S(8), mouse_pos[1] + S(6)))
        else:
            rects = self.hotbar_rects()
            for (inv, i), rect in rects.items():
                self.draw_slot(surf, rect, inv.slots[i], selected=(i == self.inv.selected))
                self.canvas.mark(rect)
            self.slot_rects = rects
            self.recipe_rects = []
            kind = self.inv.selected_kind
            if kind is not None:
                name = self.name_font.render(name_of(kind).replace("_", " "), True, (240, 240, 240))
                first = rects[(self.inv, 0)]
                self.canvas.mark(surf.blit(name, ((surf.get_width() - name.get_width()) // 2,
                                                  first.y - name.get_height() - S(4))))

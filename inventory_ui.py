"""The item bar (bottom middle) and the inventory panel (E), drawn onto the UI canvas."""

from items import HOTBAR, SLOTS, STACK
from world import TILE_COLORS, TILE_NAMES
from ui import S, font

SLOT = S(56)
GAP = S(4)
ICON = S(34)


def block_icon(pygame, kind, size=ICON):
    """A little cube seen from above: lit top, two shaded sides."""
    surf = pygame.Surface((size, size), pygame.SRCALPHA)
    r, g, b = TILE_COLORS[kind]
    shade = lambda f: (min(255, int(r * f)), min(255, int(g * f)), min(255, int(b * f)))  # noqa: E731
    w, h = size, size
    top = [(w * 0.5, h * 0.06), (w * 0.95, h * 0.30), (w * 0.5, h * 0.54), (w * 0.05, h * 0.30)]
    left = [(w * 0.05, h * 0.30), (w * 0.5, h * 0.54), (w * 0.5, h * 0.96), (w * 0.05, h * 0.72)]
    right = [(w * 0.5, h * 0.54), (w * 0.95, h * 0.30), (w * 0.95, h * 0.72), (w * 0.5, h * 0.96)]
    pygame.draw.polygon(surf, shade(1.12), top)
    pygame.draw.polygon(surf, shade(0.80), left)
    pygame.draw.polygon(surf, shade(0.62), right)
    for poly in (top, left, right):
        pygame.draw.polygon(surf, (25, 25, 30), poly, 1)
    return surf


class InventoryUI:
    def __init__(self, pygame, canvas, inventory):
        self.pg, self.canvas, self.inv = pygame, canvas, inventory
        self.font = font(pygame, "segoeui", 15, bold=True)
        self.name_font = font(pygame, "segoeui", 14)
        self.icons = {kind: block_icon(pygame, kind) for kind in TILE_COLORS}
        self.open = False
        self.held = None            # a stack picked up with the mouse while the panel is open
        self.slot_rects = {}        # slot index -> Rect, from the last draw

    # --- layout -----------------------------------------------------------------

    def hotbar_rects(self):
        sw, sh = self.canvas.get_viewport().size
        width = HOTBAR * SLOT + (HOTBAR - 1) * GAP
        x0, y0 = (sw - width) // 2, sh - SLOT - S(18)
        return {i: self.pg.Rect(x0 + i * (SLOT + GAP), y0, SLOT, SLOT) for i in range(HOTBAR)}

    def panel_rects(self):
        sw, sh = self.canvas.get_viewport().size
        width = HOTBAR * SLOT + (HOTBAR - 1) * GAP
        rows = (SLOTS - HOTBAR) // HOTBAR
        height = (rows + 1) * SLOT + rows * GAP + S(18)
        x0, y0 = (sw - width) // 2, (sh - height) // 2
        rects = {}
        for i in range(HOTBAR, SLOTS):
            row, col = divmod(i - HOTBAR, HOTBAR)
            rects[i] = self.pg.Rect(x0 + col * (SLOT + GAP), y0 + row * (SLOT + GAP), SLOT, SLOT)
        for i in range(HOTBAR):
            rects[i] = self.pg.Rect(x0 + i * (SLOT + GAP), y0 + rows * (SLOT + GAP) + S(18), SLOT, SLOT)
        return rects, self.pg.Rect(x0 - S(16), y0 - S(40), width + S(32), height + S(56))

    # --- input ------------------------------------------------------------------

    def slot_at(self, pos):
        for i, rect in self.slot_rects.items():
            if rect.collidepoint(pos):
                return i
        return None

    def toggle(self):
        self.open = not self.open
        if not self.open:
            self.put_back()

    def put_back(self):
        if self.held:
            left = self.inv.add(*self.held)
            self.held = [self.held[0], left] if left else None

    def click(self, pos):
        """A left click on the UI. Returns True if it was on the UI (so the world ignores it)."""
        i = self.slot_at(pos)
        if i is None:
            return self.open  # clicks around the open panel do nothing in the world
        if not self.open:
            self.inv.selected = i  # clicking the item bar selects a slot
            return True
        slots = self.inv.slots
        if self.held is None:
            self.held, slots[i] = slots[i], None
        elif slots[i] is None:
            slots[i], self.held = self.held, None
        elif slots[i][0] == self.held[0]:
            moved = min(self.held[1], STACK - slots[i][1])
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
            icon = self.icons[kind]
            surf.blit(icon, (rect.centerx - ICON // 2, rect.centery - ICON // 2 - 2))
            if count > 1:
                text = self.font.render(str(count), True, (255, 255, 255))
                surf.blit(self.font.render(str(count), True, (0, 0, 0)), (rect.right - text.get_width() - S(4), rect.bottom - text.get_height() - S(1)))
                surf.blit(text, (rect.right - text.get_width() - S(5), rect.bottom - text.get_height() - S(2)))

    def draw(self, mouse_pos):
        pg, surf = self.pg, self.canvas.surface
        if self.open:
            rects, panel = self.panel_rects()
            surf.fill((0, 0, 0, 120))
            pg.draw.rect(surf, (28, 30, 38, 250), panel, border_radius=S(10))
            title = self.font.render("Inventory", True, (230, 230, 235))
            surf.blit(title, (panel.x + S(16), panel.y + S(12)))
            for i, rect in rects.items():
                self.draw_slot(surf, rect, self.inv.slots[i], selected=(i == self.inv.selected))
            self.slot_rects = rects
            hover = self.slot_at(mouse_pos)
            if hover is not None and self.inv.slots[hover] and not self.held:
                kind = self.inv.slots[hover][0]
                tip = self.name_font.render(TILE_NAMES[kind], True, (255, 255, 255))
                surf.blit(tip, (mouse_pos[0] + S(14), mouse_pos[1] + S(10)))
            if self.held:
                surf.blit(self.icons[self.held[0]], (mouse_pos[0] - ICON // 2, mouse_pos[1] - ICON // 2))
                if self.held[1] > 1:
                    surf.blit(self.font.render(str(self.held[1]), True, (255, 255, 255)),
                              (mouse_pos[0] + S(8), mouse_pos[1] + S(6)))
        else:
            rects = self.hotbar_rects()
            for i, rect in rects.items():
                self.draw_slot(surf, rect, self.inv.slots[i], selected=(i == self.inv.selected))
            self.slot_rects = rects
            kind = self.inv.selected_kind
            if kind is not None:
                name = self.name_font.render(TILE_NAMES[kind], True, (240, 240, 240))
                first = rects[0]
                surf.blit(name, ((surf.get_width() - name.get_width()) // 2, first.y - name.get_height() - S(4)))

"""In-game chat panel, drawn with the GPU renderer.

Each message is rendered to a texture once and reused until its text or the
panel width changes, so an open chat costs next to nothing per frame. The
message being streamed is re-rendered at most every 50 ms.
"""

import ctypes
import sys
import time

PANEL_BG = (16, 18, 24, 230)
INPUT_BG = (32, 36, 46, 255)
BORDER = (70, 76, 92, 255)
TEXT = (232, 232, 236)
MUTED = (150, 154, 166)
YOU = (255, 140, 120)
THEM = (120, 180, 255)
ERROR = (255, 110, 110)

PAD = 14
GAP = 12
BLEND = 1  # SDL_BLENDMODE_BLEND


def wrap(font, text, width):
    lines = []
    for para in text.split("\n"):
        line = ""
        for word in para.split(" "):
            candidate = word if not line else f"{line} {word}"
            if font.size(candidate)[0] <= width:
                line = candidate
                continue
            if line:
                lines.append(line)
            # break words longer than a whole line
            while font.size(word)[0] > width and len(word) > 1:
                cut = len(word)
                while cut > 1 and font.size(word[:cut])[0] > width:
                    cut -= 1
                lines.append(word[:cut])
                word = word[cut:]
            line = word
        lines.append(line)
    return lines


def clipboard_text():
    if sys.platform != "win32":
        return ""
    user32, kernel32 = ctypes.windll.user32, ctypes.windll.kernel32
    user32.GetClipboardData.restype = ctypes.c_void_p
    kernel32.GlobalLock.restype = ctypes.c_void_p
    kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
    kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
    if not user32.OpenClipboard(None):
        return ""
    try:
        handle = user32.GetClipboardData(13)  # CF_UNICODETEXT
        if not handle:
            return ""
        ptr = kernel32.GlobalLock(handle)
        try:
            return ctypes.wstring_at(ptr) if ptr else ""
        finally:
            kernel32.GlobalUnlock(handle)
    finally:
        user32.CloseClipboard()


class Entry:
    def __init__(self, role, text):
        self.role, self.text = role, text
        self.tex, self.key, self.rendered_at = None, None, 0.0


class ChatPanel:
    def __init__(self, pygame, renderer, name, model):
        from pygame._sdl2.video import Texture
        self.pg, self.r, self.Texture = pygame, renderer, Texture
        self.name, self.model = name, model
        self.font = pygame.font.SysFont("segoeui", 19)
        self.small = pygame.font.SysFont("segoeui", 15)
        self.bold = pygame.font.SysFont("segoeui", 16, bold=True)
        self.title_tex = Texture.from_surface(renderer, pygame.font.SysFont("segoeui", 20, bold=True)
                                              .render(name, True, TEXT))
        self.model_tex = Texture.from_surface(renderer, self.small.render(model, True, MUTED))
        self.hint_tex = Texture.from_surface(renderer, self.small.render(
            "Enter send   Shift+Enter new line   Ctrl+V paste   Esc close", True, MUTED))
        self.close_tex = Texture.from_surface(renderer, self.font.render("x", True, MUTED))
        self.entries = []
        self.input = ""
        self.input_tex, self.input_key = None, None
        self.is_open = False
        self.scroll = 0  # pixels scrolled up from the bottom
        self.rect = pygame.Rect(0, 0, 0, 0)
        self.close_rect = pygame.Rect(0, 0, 0, 0)

    # --- state ----------------------------------------------------------------

    def open(self):
        self.is_open = True
        self.pg.key.start_text_input()

    def close(self):
        self.is_open = False
        self.pg.key.stop_text_input()

    def add(self, role, text):
        self.entries.append(Entry(role, text))
        self.scroll = 0

    def append_stream(self, text):
        if not self.entries or self.entries[-1].role != "assistant":
            self.entries.append(Entry("assistant", ""))
        self.entries[-1].text += text
        self.scroll = 0

    # --- input ----------------------------------------------------------------

    def handle_event(self, event, busy):
        """Returns ("send", text), ("close", None), "consumed" or None."""
        pg = self.pg
        if event.type == pg.TEXTINPUT:
            self.input += event.text
            return "consumed"
        if event.type == pg.KEYDOWN:
            mods = pg.key.get_mods()
            if event.key == pg.K_ESCAPE:
                return ("close", None)
            if event.key in (pg.K_RETURN, pg.K_KP_ENTER):
                if mods & pg.KMOD_SHIFT:
                    self.input += "\n"
                elif self.input.strip() and not busy:
                    text, self.input = self.input.strip(), ""
                    return ("send", text)
                return "consumed"
            if event.key == pg.K_BACKSPACE:
                if mods & pg.KMOD_CTRL:
                    self.input = self.input.rstrip()
                    self.input = self.input[:self.input.rfind(" ") + 1] if " " in self.input else ""
                else:
                    self.input = self.input[:-1]
                return "consumed"
            if event.key == pg.K_v and mods & pg.KMOD_CTRL:
                self.input += clipboard_text().replace("\r\n", "\n")
                return "consumed"
            return "consumed"  # keep WASD etc. from reaching the game
        if event.type == pg.MOUSEBUTTONDOWN and self.rect.collidepoint(event.pos):
            if event.button == 1 and self.close_rect.collidepoint(event.pos):
                return ("close", None)
            return "consumed"
        if event.type == pg.MOUSEWHEEL and self.rect.collidepoint(pg.mouse.get_pos()):
            self.scroll = max(0, self.scroll + event.y * 40)
            return "consumed"
        return None

    # --- drawing --------------------------------------------------------------

    def entry_texture(self, entry, width, now):
        key = (entry.text, width)
        if entry.key == key:
            return entry.tex
        streaming = entry.tex is not None and entry.role == "assistant"
        if streaming and now - entry.rendered_at < 0.05:
            return entry.tex
        pg = self.pg
        label, color = {"user": ("You", YOU), "assistant": (self.name, THEM),
                        "error": ("Error", ERROR)}.get(entry.role, ("", MUTED))
        lines = wrap(self.font, entry.text or "...", width)
        lh = self.font.get_linesize()
        surf = pg.Surface((width, self.bold.get_linesize() + 2 + lh * len(lines)), pg.SRCALPHA)
        surf.blit(self.bold.render(label, True, color), (0, 0))
        text_color = ERROR if entry.role == "error" else TEXT
        for i, line in enumerate(lines):
            if line:
                surf.blit(self.font.render(line, True, text_color),
                          (0, self.bold.get_linesize() + 2 + i * lh))
        entry.tex = self.Texture.from_surface(self.r, surf)
        entry.key, entry.rendered_at = key, now
        return entry.tex

    def input_texture(self, width, busy, now):
        caret = "|" if int(now * 2) % 2 == 0 else " "
        shown = self.input + caret
        key = (shown, width, busy)
        if key != self.input_key:
            pg = self.pg
            if not self.input and busy:
                lines = [f"{self.name} is typing..."]
                color = MUTED
            elif not self.input:
                lines = [f"Say something to {self.name}...{caret}"]
                color = MUTED
            else:
                lines = wrap(self.font, shown, width)[-5:]
                color = TEXT
            lh = self.font.get_linesize()
            surf = pg.Surface((width, lh * len(lines)), pg.SRCALPHA)
            for i, line in enumerate(lines):
                surf.blit(self.font.render(line, True, color), (0, i * lh))
            self.input_tex, self.input_key = self.Texture.from_surface(self.r, surf), key
        return self.input_tex

    def draw(self, busy):
        if not self.is_open:
            return
        pg, r = self.pg, self.r
        now = time.perf_counter()
        sw, sh = r.get_viewport().size
        w = max(360, min(600, int(sw * 0.36)))
        self.rect = pg.Rect(sw - w - 16, 16, w, sh - 32)
        x, y, w, h = self.rect
        inner = w - 2 * PAD

        r.draw_blend_mode = BLEND
        r.draw_color = PANEL_BG
        r.fill_rect(self.rect)
        r.draw_color = BORDER
        r.draw_rect(self.rect)

        # header
        self.title_tex.draw(None, pg.Rect(x + PAD, y + PAD, self.title_tex.width, self.title_tex.height))
        self.model_tex.draw(None, pg.Rect(x + PAD, y + PAD + self.title_tex.height,
                                          self.model_tex.width, self.model_tex.height))
        self.close_rect = pg.Rect(x + w - PAD - 24, y + PAD - 2, 24, 28)
        self.close_tex.draw(None, pg.Rect(self.close_rect.centerx - self.close_tex.width // 2,
                                          self.close_rect.centery - self.close_tex.height // 2,
                                          self.close_tex.width, self.close_tex.height))
        header_bottom = y + PAD + self.title_tex.height + self.model_tex.height + 10
        r.draw_color = BORDER
        r.fill_rect(pg.Rect(x + 1, header_bottom, w - 2, 1))

        # input box
        itex = self.input_texture(inner - 16, busy, now)
        ih = itex.height + 16
        hint_y = y + h - PAD - self.hint_tex.height
        ibox = pg.Rect(x + PAD, hint_y - 6 - ih, inner, ih)
        r.draw_color = INPUT_BG
        r.fill_rect(ibox)
        r.draw_color = BORDER
        r.draw_rect(ibox)
        itex.draw(None, pg.Rect(ibox.x + 8, ibox.y + 8, itex.width, itex.height))
        self.hint_tex.draw(None, pg.Rect(x + PAD, hint_y, self.hint_tex.width, self.hint_tex.height))

        # messages, newest at the bottom, clipped to the area between header and input
        area = pg.Rect(x + PAD, header_bottom + 8, inner, ibox.y - 10 - header_bottom - 8)
        texes = [self.entry_texture(e, inner, now) for e in self.entries]
        total = sum(t.height for t in texes) + GAP * max(0, len(texes) - 1)
        self.scroll = min(self.scroll, max(0, total - area.h))
        cursor = area.bottom + self.scroll
        for tex in reversed(texes):
            top = cursor - tex.height
            if top >= area.bottom:
                cursor = top - GAP
                continue
            if cursor <= area.top:
                break
            # clip the texture to the visible area
            src_y = max(0, area.top - top)
            src_h = min(tex.height, area.bottom - top) - src_y
            if src_h > 0:
                tex.draw(pg.Rect(0, src_y, tex.width, src_h),
                         pg.Rect(area.x, top + src_y, tex.width, src_h))
            cursor = top - GAP

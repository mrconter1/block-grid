"""Minecraft-style proximity chat: a log in the bottom left, an input line
opened with T, and speech bubbles above whoever is talking.

Everything is drawn with the GPU renderer. Each line and bubble is rendered
to a texture once and reused, so the chat costs next to nothing per frame.
"""

import ctypes
import sys
import time

import gamelog
from ui import S, font

log = gamelog.get("chat")

HEAR_RADIUS = 24.0   # blocks; you only hear (and are heard by) characters this close
LINE_LIFE = 10.0     # seconds a log line stays visible while the chat is closed
FADE = 1.5           # seconds of fade-out at the end of that
BUBBLE_LIFE = 9.0     # seconds a speech bubble lives
BUBBLE_SOLID = 2.0    # ... of which it is fully visible, then it fades out
BUBBLES_MAX = 4       # per speaker; older ones are dropped
LOG_LINES_CLOSED = 10
LOG_LINES_OPEN = 18

TEXT = (240, 240, 240)
MUTED = (170, 170, 180)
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


class ChatLog:
    def __init__(self, pygame, renderer):
        self.pg, self.r, self.Texture = pygame, renderer, renderer.Texture
        self.font = font(pygame, "segoeui", 19)
        self.bubble_font = font(pygame, "segoeui", 16)
        self.bubble_name_font = font(pygame, "segoeui", 14, bold=True)
        self.lines = []  # [(time, texture)]
        self.is_open = False
        self.input = ""
        self.input_tex, self.input_key = None, None
        self.swallow_text = False
        self.tail = None
        self.bubbles = {}  # character id -> [{"born", "tex", "y"}], newest last

    # --- content --------------------------------------------------------------

    def add(self, speaker, text, color):
        """Append one message to the log. speaker=None for system lines."""
        if not speaker:
            log.info("system: %s", text)
        pg = self.pg
        width = S(640)
        prefix = f"<{speaker}> " if speaker else ""
        rows = wrap(self.font, prefix + text, width)
        lh = self.font.get_linesize()
        surf = pg.Surface((width + S(16), lh * len(rows) + S(4)), pg.SRCALPHA)
        for i, row in enumerate(rows):
            if i == 0 and speaker:
                head = self.font.render(f"<{speaker}>", True, color)
                surf.blit(head, (S(8), S(2)))
                rest = row[len(prefix) - 1:]
                surf.blit(self.font.render(rest, True, TEXT), (S(8) + head.get_width(), S(2)))
            else:
                surf.blit(self.font.render(row, True, TEXT if speaker else MUTED), (S(8), S(2) + i * lh))
        self.lines.append((time.perf_counter(), self.Texture.from_surface(self.r, surf)))
        self.lines = self.lines[-100:]

    def bubble(self, key, text, name=None, color=(25, 25, 30)):
        """A speech bubble over a character: the speaker's name, then the text. Earlier
        bubbles of the same speaker are pushed up and fade out on their own."""
        pg = self.pg
        rows = wrap(self.bubble_font, text, S(300))
        if len(rows) > 6:
            rows = rows[:6]
            rows[-1] = rows[-1][:-3] + "..."
        lh = self.bubble_font.get_linesize()
        head = self.bubble_name_font.render(name, True, color) if name else None
        head_h = head.get_height() if head else 0
        w = max([self.bubble_font.size(r)[0] for r in rows] + [head.get_width() if head else 0]) + S(16)
        h = head_h + lh * len(rows) + S(10)
        surf = pg.Surface((w, h), pg.SRCALPHA)
        pg.draw.rect(surf, (255, 255, 255, 235), (0, 0, w, h), border_radius=S(8))
        if head:
            surf.blit(head, (S(8), S(4)))
        for i, row in enumerate(rows):
            surf.blit(self.bubble_font.render(row, True, (25, 25, 30)), (S(8), S(5) + head_h + i * lh))
        stack = self.bubbles.setdefault(key, [])
        stack.append({"born": time.perf_counter(), "tex": self.Texture.from_surface(self.r, surf), "y": None})
        del stack[:-BUBBLES_MAX]

    # --- input ----------------------------------------------------------------

    def open(self, initial=""):
        self.is_open = True
        self.input = initial
        self.swallow_text = True  # the key that opened the chat must not be typed
        self.pg.key.start_text_input()

    def close(self):
        self.is_open = False
        self.input = ""
        self.pg.key.stop_text_input()

    def handle_event(self, event):
        """While open: returns ("send", text), "consumed" or None."""
        pg = self.pg
        if event.type == pg.TEXTINPUT:
            if not self.swallow_text:
                self.input += event.text
            return "consumed"
        if event.type == pg.KEYDOWN:
            mods = pg.key.get_mods()
            if event.key == pg.K_ESCAPE:
                self.close()
            elif event.key in (pg.K_RETURN, pg.K_KP_ENTER):
                text = self.input.strip()
                self.close()
                if text:
                    return ("send", text)
            elif event.key == pg.K_BACKSPACE:
                if mods & pg.KMOD_CTRL:
                    self.input = self.input.rstrip()
                    self.input = self.input[:self.input.rfind(" ") + 1] if " " in self.input else ""
                else:
                    self.input = self.input[:-1]
            elif event.key == pg.K_v and mods & pg.KMOD_CTRL:
                self.input += clipboard_text().replace("\r\n", " ").replace("\n", " ")
            return "consumed"  # keep WASD etc. from reaching the game
        return None

    def end_frame(self):
        self.swallow_text = False

    # --- drawing --------------------------------------------------------------

    def draw_bubbles(self, speakers):
        """speakers: [(key, cx, bottom)] for everyone on screen, bottom = just above the head.
        Speakers standing close together on screen share one stack, in the order things were
        said (each bubble carries its speaker's name), so their bubbles never overlap. Newest
        lowest; older ones slide up and fade out as they get old."""
        now = time.perf_counter()
        for key in list(self.bubbles):
            self.bubbles[key] = [b for b in self.bubbles[key] if now - b["born"] < BUBBLE_LIFE]
        talking = [(k, cx, bottom) for k, cx, bottom in speakers if self.bubbles.get(k)]
        if not talking:
            return
        if self.tail is None:
            tail = self.pg.Surface((S(14), S(7)), self.pg.SRCALPHA)
            self.pg.draw.polygon(tail, (255, 255, 255, 235), [(0, 0), (S(14), 0), (S(7), S(7))])
            self.tail = self.Texture.from_surface(self.r, tail)
        # group speakers whose heads are close on screen
        groups = []
        for sp in sorted(talking, key=lambda t: t[1]):
            for g in groups:
                if any(abs(sp[1] - o[1]) < S(260) and abs(sp[2] - o[2]) < S(160) for o in g):
                    g.append(sp)
                    break
            else:
                groups.append([sp])
        for g in groups:
            where = {k: (cx, bottom) for k, cx, bottom in g}
            stack = sorted(((b, k) for k in where for b in self.bubbles[k]), key=lambda t: t[0]["born"])
            cx = int(sum(c for c, _b in where.values()) / len(where))
            y = min(b for _c, b in where.values()) - S(7)
            for i, (b, k) in enumerate(reversed(stack)):
                tex = b["tex"]
                target = y - tex.height
                b["y"] = target if b.get("y") is None else b["y"] + (target - b["y"]) * 0.25   # slide up
                age = now - b["born"]
                alpha = 1.0 if age < BUBBLE_SOLID else max(0.0, 1 - (age - BUBBLE_SOLID) / (BUBBLE_LIFE - BUBBLE_SOLID))
                tex.alpha = int(255 * alpha)
                left = cx - tex.width // 2
                tex.draw(None, self.pg.Rect(left, int(b["y"]), tex.width, tex.height))
                if i == 0:  # the tail points at whoever said the newest thing
                    tx = max(left + S(8), min(left + tex.width - S(22), where[k][0] - S(7)))
                    self.tail.alpha = int(255 * alpha)
                    self.tail.draw(None, self.pg.Rect(tx, int(b["y"]) + tex.height, S(14), S(7)))
                y = target - S(4)

    def draw(self):
        pg, r = self.pg, self.r
        now = time.perf_counter()
        sh = r.get_viewport().height
        y = sh - S(44) - S(56) - S(24)   # above the item bar
        lh = self.font.get_linesize()

        if self.is_open:
            caret = "|" if int(now * 2) % 2 == 0 else " "
            shown = self.input + caret
            if shown != self.input_key:
                surf = self.font.render(shown, True, TEXT)
                self.input_tex, self.input_key = self.Texture.from_surface(r, surf), shown
            box = pg.Rect(S(8), y - lh - S(4), max(S(660), self.input_tex.width + S(24)), lh + S(8))
            r.draw_blend_mode = BLEND
            r.draw_color = (0, 0, 0, 170)
            r.fill_rect(box)
            src_w = min(self.input_tex.width, box.w - S(16))
            self.input_tex.draw(pg.Rect(self.input_tex.width - src_w, 0, src_w, self.input_tex.height),
                                pg.Rect(box.x + S(8), box.y + S(4), src_w, self.input_tex.height))
            y = box.y - S(6)

        shown_lines = self.lines[-(LOG_LINES_OPEN if self.is_open else LOG_LINES_CLOSED):]
        for born, tex in reversed(shown_lines):
            age = now - born
            if not self.is_open and age > LINE_LIFE:
                break
            alpha = 1.0 if self.is_open else min(1.0, (LINE_LIFE - age) / FADE)
            y -= tex.height
            r.draw_blend_mode = BLEND
            r.draw_color = (0, 0, 0, int(120 * alpha))
            r.fill_rect(pg.Rect(S(8), y, tex.width, tex.height))
            tex.alpha = int(255 * alpha)
            tex.draw(None, pg.Rect(S(8), y, tex.width, tex.height))

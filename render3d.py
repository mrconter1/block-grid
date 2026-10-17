"""Isometric 3D rendering with moderngl.

World coordinates: x east, y south, z up (blocks). OpenGL wants a right-handed
space, so geometry is sent as (x, -y, z). The camera is orthographic and looks
from the south-east at the classic isometric angle, so only top, east and south
faces can ever be seen; north and west faces are never generated.

The world is cut into CHUNK x CHUNK column chunks, each one vertex/index buffer
built with numpy. When the world changes, only the chunks whose columns (or
whose neighbours' faces) changed are rebuilt.

The UI is drawn with ordinary pygame onto a transparent full-window surface
(the Canvas), uploaded once per frame and composited over the 3D.
"""

import math

import moderngl
import numpy as np

from world import (CHAR_HEIGHT, CHAR_SIZE, DIRT, GRASS, GRID_H, GRID_W, MAX_HEIGHT, SAND, STONE,
                   TILE_COLORS, WATER)

CHUNK = 32
AZIMUTH = math.radians(45)          # camera sits south-east of what it looks at
ELEVATION = math.radians(35.264)    # true isometric
TOP_LIGHT, EAST_LIGHT, SOUTH_LIGHT = 1.0, 0.80, 0.64
BG = (0.08, 0.08, 0.10)

WORLD_VS = """
#version 330
uniform mat4 mvp;
in vec3 in_pos;
in vec3 in_color;
in vec2 in_uv;
out vec3 v_color;
out vec2 v_uv;
void main() {
    gl_Position = mvp * vec4(in_pos, 1.0);
    v_color = in_color;
    v_uv = in_uv;
}
"""

WORLD_FS = """
#version 330
uniform float grid;
in vec3 v_color;
in vec2 v_uv;
out vec4 f_color;
void main() {
    // block edges: about one pixel wide at any zoom
    vec2 w = fwidth(v_uv);
    float ex = min(v_uv.x, 1.0 - v_uv.x) / max(w.x, 1e-5);
    float ey = min(v_uv.y, 1.0 - v_uv.y) / max(w.y, 1e-5);
    float line = 1.0 - clamp(min(ex, ey), 0.0, 1.0);
    f_color = vec4(v_color * (1.0 - 0.32 * line * grid), 1.0);
}
"""

FLAT_VS = """
#version 330
uniform mat4 mvp;
in vec3 in_pos;
in vec3 in_color;
out vec3 v_color;
void main() {
    gl_Position = mvp * vec4(in_pos, 1.0);
    v_color = in_color;
}
"""

FLAT_FS = """
#version 330
uniform float alpha;
in vec3 v_color;
out vec4 f_color;
void main() {
    f_color = vec4(v_color, alpha);
}
"""

OVERLAY_VS = """
#version 330
in vec2 in_pos;
out vec2 v_uv;
void main() {
    gl_Position = vec4(in_pos, 0.0, 1.0);
    v_uv = vec2((in_pos.x + 1.0) * 0.5, (1.0 - in_pos.y) * 0.5);  // pygame rows run downwards
}
"""

OVERLAY_FS = """
#version 330
uniform sampler2D tex;
in vec2 v_uv;
out vec4 f_color;
void main() {
    f_color = texture(tex, v_uv);
}
"""

COLOR_TABLE = np.zeros((8, 3), dtype=np.float32)
for _kind, _rgb in TILE_COLORS.items():
    COLOR_TABLE[_kind] = np.array(_rgb, dtype=np.float32) / 255.0


def look_at(eye, target, up):
    f = target - eye
    f /= np.linalg.norm(f)
    s = np.cross(f, up)
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.identity(4, dtype=np.float64)
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def ortho(half_w, half_h, near, far):
    m = np.identity(4, dtype=np.float64)
    m[0, 0], m[1, 1] = 1 / half_w, 1 / half_h
    m[2, 2] = -2 / (far - near)
    m[2, 3] = -(far + near) / (far - near)
    return m


def layer_types(top, depth):
    """Vectorised world.layer_below: block type `depth` under a column's top."""
    out = np.full(top.shape, STONE, dtype=np.int64)
    out[depth == 0] = top[depth == 0]
    shallow = (depth >= 1) & (depth <= 2)
    out[shallow & np.isin(top, (GRASS, DIRT))] = DIRT
    out[shallow & np.isin(top, (SAND, WATER))] = SAND
    return out


def jitter(x, y):
    return (((x * 73856093) ^ (y * 19349663)) % 17 - 8).astype(np.float32) / 255.0


class Canvas:
    """The subset of SDL's renderer/texture API the UI code uses, drawing onto a
    transparent pygame surface instead. Lets chat.py and the HUD stay as they were."""

    def __init__(self, pygame, size):
        self.pg = pygame
        self.resize(size)
        self.draw_color = (0, 0, 0, 255)
        self.draw_blend_mode = 1
        canvas = self

        class Texture:
            def __init__(self, surf):
                self.surf = surf
                self.width, self.height = surf.get_size()
                self.alpha = 255

            @classmethod
            def from_surface(cls, _renderer, surf):
                # convert_alpha() needs a non-OpenGL display surface, so copy by hand
                if not surf.get_flags() & pygame.SRCALPHA:
                    copy = pygame.Surface(surf.get_size(), pygame.SRCALPHA)
                    copy.blit(surf, (0, 0))
                    surf = copy
                return cls(surf)

            def draw(self, src, dst):
                surf = self.surf if src is None else self.surf.subsurface(
                    pygame.Rect(src).clip(self.surf.get_rect()))
                dst = pygame.Rect(dst)
                if dst.size != surf.get_size():
                    surf = pygame.transform.scale(surf, dst.size)
                surf.set_alpha(self.alpha if self.alpha < 255 else None)
                canvas.surface.blit(surf, dst.topleft)

        self.Texture = Texture

    def resize(self, size):
        self.surface = self.pg.Surface(size, self.pg.SRCALPHA)

    def get_viewport(self):
        return self.surface.get_rect()

    def clear_canvas(self):
        self.surface.fill((0, 0, 0, 0))

    def fill_rect(self, rect):
        color = tuple(self.draw_color) + ((255,) if len(self.draw_color) == 3 else ())
        self.surface.fill(color, self.pg.Rect(rect))

    def draw_rect(self, rect):
        color = tuple(self.draw_color) + ((255,) if len(self.draw_color) == 3 else ())
        self.pg.draw.rect(self.surface, color, self.pg.Rect(rect), 1)


class Renderer3D:
    def __init__(self, world, size):
        self.world = world
        self.ctx = moderngl.create_context()
        self.world_prog = self.ctx.program(vertex_shader=WORLD_VS, fragment_shader=WORLD_FS)
        self.flat_prog = self.ctx.program(vertex_shader=FLAT_VS, fragment_shader=FLAT_FS)
        self.overlay_prog = self.ctx.program(vertex_shader=OVERLAY_VS, fragment_shader=OVERLAY_FS)
        quad = np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype=np.float32)
        self.overlay_vao = self.ctx.vertex_array(self.overlay_prog, [(self.ctx.buffer(quad), "2f", "in_pos")])
        self.overlay_tex = None
        self.size = size
        self.ppb = 32.0  # pixels per block (zoom)
        self.mvp = np.identity(4)
        self.chunks = {}
        self.heights = np.array(world.height, dtype=np.int64)
        self.version = world.version
        for cy in range(0, GRID_H, CHUNK):
            for cx in range(0, GRID_W, CHUNK):
                self.build_chunk(cx, cy)

    # --- world mesh ------------------------------------------------------------------

    def resize(self, size):
        self.size = size
        self.ctx.viewport = (0, 0, size[0], size[1])

    def build_chunk(self, cx, cy):
        w = self.world
        x1, y1 = min(cx + CHUNK, GRID_W), min(cy + CHUNK, GRID_H)
        H = np.array([row[cx:x1] for row in w.height[cy:y1]], dtype=np.int64)
        T = np.array([row[cx:x1] for row in w.top[cy:y1]], dtype=np.int64)
        ys, xs = np.mgrid[cy:y1, cx:x1]
        # neighbours to the east and south (0 at the world edge, so the edge shows its side)
        east = np.zeros_like(H)
        east[:, :-1] = H[:, 1:]
        if x1 < GRID_W:
            east[:, -1] = [w.height[y][x1] for y in range(cy, y1)]
        south = np.zeros_like(H)
        south[:-1, :] = H[1:, :]
        if y1 < GRID_H:
            south[-1, :] = w.height[y1][cx:x1]

        quads = []  # (corners[n,4,3], color[n,3], uv corners)
        # tops
        x, y, h = xs.ravel(), ys.ravel(), H.ravel()
        tint = (0.88 + 0.12 * np.clip(h / (MAX_HEIGHT - 4), 0, 1)).astype(np.float32)[:, None]
        color = (COLOR_TABLE[T.ravel()] + jitter(x, y)[:, None]) * tint * TOP_LIGHT
        X, Y, Z = x.astype(np.float32), -y.astype(np.float32), h.astype(np.float32)
        corners = np.stack([np.stack([X, Y, Z], 1), np.stack([X + 1, Y, Z], 1),
                            np.stack([X + 1, Y - 1, Z], 1), np.stack([X, Y - 1, Z], 1)], 1)
        quads.append((corners, color))
        # sides, one quad per exposed block so each shows its own layer
        for neighbour, light, side in ((east, EAST_LIGHT, "east"), (south, SOUTH_LIGHT, "south")):
            counts = np.clip(H - neighbour, 0, None).ravel()
            total = int(counts.sum())
            if not total:
                continue
            sx = np.repeat(xs.ravel(), counts)
            sy = np.repeat(ys.ravel(), counts)
            sh = np.repeat(H.ravel(), counts)
            st = np.repeat(T.ravel(), counts)
            starts = np.cumsum(counts) - counts
            sz = np.repeat(neighbour.ravel(), counts) + (np.arange(total) - np.repeat(starts, counts))
            kinds = layer_types(st, sh - 1 - sz)
            for i in np.nonzero([(int(a), int(b)) in w.edited for a, b in zip(sx, sy)])[0] if w.edited else ():
                kinds[i] = w.block(int(sx[i]), int(sy[i]), int(sz[i]))
            color = (COLOR_TABLE[kinds] + jitter(sx * 7 + sz, sy)[:, None]) * light
            X, Y, Z = sx.astype(np.float32), -sy.astype(np.float32), sz.astype(np.float32)
            if side == "east":
                corners = np.stack([np.stack([X + 1, Y, Z], 1), np.stack([X + 1, Y - 1, Z], 1),
                                    np.stack([X + 1, Y - 1, Z + 1], 1), np.stack([X + 1, Y, Z + 1], 1)], 1)
            else:
                corners = np.stack([np.stack([X, Y - 1, Z], 1), np.stack([X + 1, Y - 1, Z], 1),
                                    np.stack([X + 1, Y - 1, Z + 1], 1), np.stack([X, Y - 1, Z + 1], 1)], 1)
            quads.append((corners, color))

        corners = np.concatenate([q[0] for q in quads])
        colors = np.concatenate([q[1] for q in quads]).astype(np.float32)
        n = len(corners)
        uv = np.tile(np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32), (n, 1, 1))
        verts = np.concatenate([corners, np.repeat(colors[:, None, :], 4, 1), uv], 2).astype(np.float32)
        base = (np.arange(n, dtype=np.uint32) * 4)[:, None]
        idx = (base + np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)).ravel()
        old = self.chunks.pop((cx, cy), None)
        if old:
            old.release()
        vbo = self.ctx.buffer(verts.tobytes())
        ibo = self.ctx.buffer(idx.tobytes())
        vao = self.ctx.vertex_array(self.world_prog, [(vbo, "3f 3f 2f", "in_pos", "in_color", "in_uv")], ibo)
        self.chunks[(cx, cy)] = vao

    def sync_world(self):
        """Rebuild the chunks touched by world edits since the last frame."""
        if self.world.version == self.version:
            return
        self.version = self.world.version
        new = np.array(self.world.height, dtype=np.int64)
        changed = np.argwhere(new != self.heights)
        self.heights = new
        dirty = set()
        for y, x in changed:
            # a column's own faces, and the east/south faces of its west/north neighbours
            for nx, ny in ((x, y), (x - 1, y), (x, y - 1)):
                if 0 <= nx < GRID_W and 0 <= ny < GRID_H:
                    dirty.add((nx // CHUNK * CHUNK, ny // CHUNK * CHUNK))
        for cx, cy in dirty:
            self.build_chunk(cx, cy)

    # --- camera ------------------------------------------------------------------------

    def set_camera(self, x, y, z):
        target = np.array([x, -y, z], dtype=np.float64)
        d = np.array([math.cos(AZIMUTH) * math.cos(ELEVATION), -math.sin(AZIMUTH) * math.cos(ELEVATION),
                      math.sin(ELEVATION)])
        eye = target + d * 300.0
        view = look_at(eye, target, np.array([0.0, 0.0, 1.0]))
        sw, sh = self.size
        proj = ortho(sw / 2 / self.ppb, sh / 2 / self.ppb, 1.0, 800.0)
        self.view, self.proj = view, proj
        self.mvp = proj @ view
        self.eye, self.forward = eye, -d

    def to_screen(self, x, y, z):
        """World point -> window pixel (x, y)."""
        clip = self.mvp @ np.array([x, -y, z, 1.0])
        sw, sh = self.size
        return (clip[0] / clip[3] + 1) * 0.5 * sw, (1 - clip[1] / clip[3]) * 0.5 * sh

    def mouse_ray(self, mx, my):
        """Window pixel -> (origin, direction) of the camera ray, in world coordinates."""
        sw, sh = self.size
        inv = np.linalg.inv(self.mvp)
        ndc_x, ndc_y = mx / sw * 2 - 1, 1 - my / sh * 2
        p0 = inv @ np.array([ndc_x, ndc_y, -1.0, 1.0])
        p1 = inv @ np.array([ndc_x, ndc_y, 1.0, 1.0])
        p0, p1 = p0[:3] / p0[3], p1[:3] / p1[3]
        d = p1 - p0
        d /= np.linalg.norm(d)
        # back to world axes (y south)
        return np.array([p0[0], -p0[1], p0[2]]), np.array([d[0], -d[1], d[2]])

    def pick_column(self, mx, my):
        """The column the mouse points at, walking the ray through the column grid
        (2D DDA) from the height of the tallest possible column down to the ground.
        Returns (x, y) or None."""
        o, d = self.mouse_ray(mx, my)
        if d[2] >= -1e-6:
            return None
        w = self.world
        t = (MAX_HEIGHT + 1 - o[2]) / d[2]        # where the ray comes down through the top
        t_end = (0 - o[2]) / d[2]                 # and where it reaches the bottom
        px, py = o[0] + d[0] * t, o[1] + d[1] * t
        cx, cy = math.floor(px), math.floor(py)
        step_x, step_y = (1 if d[0] > 0 else -1), (1 if d[1] > 0 else -1)
        next_x = ((cx + (step_x > 0)) - o[0]) / d[0] if d[0] else math.inf
        next_y = ((cy + (step_y > 0)) - o[1]) / d[1] if d[1] else math.inf
        dt_x, dt_y = (abs(1 / d[0]) if d[0] else math.inf), (abs(1 / d[1]) if d[1] else math.inf)
        while t < t_end:
            t_exit = min(next_x, next_y, t_end)
            if w.inside(cx, cy):
                h = w.height[cy][cx]
                if o[2] + d[2] * t_exit <= h:  # the ray is below this column's top when it leaves it
                    return cx, cy
            t = t_exit
            if next_x < next_y:
                cx, next_x = cx + step_x, next_x + dt_x
            else:
                cy, next_y = cy + step_y, next_y + dt_y
        return None

    def screen_box(self, char):
        """Screen rectangle (x0, y0, x1, y1) around a character's box."""
        h = CHAR_SIZE / 2
        pts = [self.to_screen(char.x + dx, char.y + dy, char.z + dz)
               for dx in (-h, h) for dy in (-h, h) for dz in (0, CHAR_HEIGHT)]
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        return min(xs), min(ys), max(xs), max(ys)

    # --- drawing ---------------------------------------------------------------------

    def outline(self, tx, ty, color, alpha):
        """Line vertices around the top of column (tx, ty), lifted a hair to avoid z-fighting."""
        z = self.world.height[ty][tx] + 0.02
        c = [v / 255 for v in color]
        pts = [(tx, -ty, z), (tx + 1, -ty, z), (tx + 1, -ty - 1, z), (tx, -ty - 1, z)]
        out = []
        for i in range(4):
            for p in (pts[i], pts[(i + 1) % 4]):
                out.extend(p)
                out.extend(c)
        return out

    def box(self, x, y, z, w, h, color):
        """Vertices for a box centred on (x, y) with its bottom at z. Only the top, east and
        south faces: the camera never sees the others, and leaving them out keeps the
        silhouette pass from tinting a character through its own back faces."""
        x0, x1, y0, y1 = x - w / 2, x + w / 2, -(y - w / 2), -(y + w / 2)
        z0, z1 = z, z + h
        c = np.array(color, dtype=np.float32) / 255.0
        faces = [
            ([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], 1.0),    # top
            ([(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)], 0.80),   # east
            ([(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)], 0.64),   # south
        ]
        out = []
        for quad, light in faces:
            a, b, cc, d = quad
            for p in (a, b, cc, a, cc, d):
                out.extend(p)
                out.extend(c * light)
        return out

    def frame(self, characters, show_grid, canvas, hover=None):
        """characters: [(character, (r, g, b), highlight)]; hover: (tx, ty, color, alpha) or
        None. Draws world, characters, the hover outline and the UI."""
        self.sync_world()
        ctx = self.ctx
        ctx.clear(*BG, depth=1.0)
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.BLEND)
        mvp = self.mvp.T.astype(np.float32).tobytes()  # column-major for GL
        self.world_prog["mvp"].write(mvp)
        self.world_prog["grid"].value = 1.0 if show_grid and self.ppb >= 12 else 0.0
        for vao in self.chunks.values():
            vao.render()

        verts = []
        for char, color, highlight in characters:
            if highlight:
                verts += self.box(char.x, char.y, char.z, CHAR_SIZE + 0.12, CHAR_HEIGHT + 0.06, (255, 255, 255))
            verts += self.box(char.x, char.y, char.z, CHAR_SIZE, CHAR_HEIGHT, color)
        if verts:
            vbo = ctx.buffer(np.array(verts, dtype=np.float32).tobytes())
            vao = ctx.vertex_array(self.flat_prog, [(vbo, "3f 3f", "in_pos", "in_color")])
            self.flat_prog["mvp"].write(mvp)
            self.flat_prog["alpha"].value = 1.0
            vao.render()
            # silhouettes where a character is hidden behind terrain
            ctx.enable(moderngl.BLEND)
            ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
            ctx.depth_func = ">"
            self.flat_prog["alpha"].value = 0.35
            vao.render()
            ctx.depth_func = "<"
            vao.release()
            vbo.release()

        if hover:
            tx, ty, color, alpha = hover
            vbo = ctx.buffer(np.array(self.outline(tx, ty, color, alpha), dtype=np.float32).tobytes())
            vao = ctx.vertex_array(self.flat_prog, [(vbo, "3f 3f", "in_pos", "in_color")])
            ctx.disable(moderngl.DEPTH_TEST)  # always visible, even where a hill hides the block's top
            ctx.enable(moderngl.BLEND)
            self.flat_prog["mvp"].write(mvp)
            self.flat_prog["alpha"].value = 0.9 * alpha
            ctx.line_width = 2.0
            vao.render(moderngl.LINES)
            vao.release()
            vbo.release()

        # UI on top
        ctx.disable(moderngl.DEPTH_TEST)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        surf = canvas.surface
        size = surf.get_size()
        if self.overlay_tex is None or self.overlay_tex.size != size:
            if self.overlay_tex:
                self.overlay_tex.release()
            self.overlay_tex = ctx.texture(size, 4)
            self.overlay_tex.filter = moderngl.NEAREST, moderngl.NEAREST
            # the surface's own byte order (BGRA on Windows), so no conversion per frame
            # output channel R/G/B/A <- the byte (texture component) that holds it
            byte = {0xFF << (8 * i): "RGBA"[i] for i in range(4)}
            self.overlay_tex.swizzle = "".join(byte[m] for m in surf.get_masks())
        self.overlay_tex.write(surf.get_view("2"))
        self.overlay_tex.use(0)
        self.overlay_vao.render(moderngl.TRIANGLE_STRIP)

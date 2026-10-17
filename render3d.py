"""3D rendering with moderngl.

World coordinates: x east, y south, z up (blocks). OpenGL wants a right-handed
space, so geometry is sent as (x, -y, z). The camera orbits the player: yaw
around the vertical axis, pitch above the horizon, and a distance (zoom).

The world is cut into CHUNK x CHUNK column chunks, each one vertex/index buffer
built with numpy: a top face per column and a side face per exposed block, each
with a normal and per-vertex ambient occlusion (corners and creases darker).
When the world changes, only the chunks it touches are rebuilt.

The UI is drawn with ordinary pygame onto a transparent full-window surface
(the Canvas), uploaded once per frame and composited over the 3D.
"""

import math

import moderngl
import numpy as np

from world import (CHAR_HEIGHT, CHAR_SIZE, DIRT, GRASS, GRID_H, GRID_W, MAX_HEIGHT, SAND, STONE,
                   TILE_COLORS, WATER)

CHUNK = 32
PITCH_MIN, PITCH_MAX = math.radians(15), math.radians(85)
FOV = math.radians(50)
DISTANCE_MIN, DISTANCE_MAX = 6.0, 120.0   # camera distance from the player, in blocks
# 0..3 open sides at a corner; the shader turns colours into linear light (gamma 2.2),
# so these become about 0.49 / 0.65 / 0.81 / 1.0 of the light
AO_CURVE = np.array([0.72, 0.82, 0.91, 1.0], dtype=np.float32)
CONTACT_AO = 0.76                                                  # where a wall meets the ground
SUN = np.array([-0.42, 0.38, 0.72])                                # towards the sun, in GL axes
SUN = SUN / np.linalg.norm(SUN)
SHADOW_SIZE = 2048
SKY_ZENITH, SKY_HORIZON = (0.33, 0.55, 0.85), (0.74, 0.84, 0.94)
FOG_START, FOG_END = 95.0, 190.0                                   # blocks from the player
VERTEX_FORMAT = "3f 3f 3f 2f"   # position, colour (albedo x AO), normal, uv

WORLD_VS = """
#version 330
uniform mat4 mvp;
uniform mat4 light_mvp;
in vec3 in_pos;
in vec3 in_color;
in vec3 in_normal;
in vec2 in_uv;
out vec3 v_color;
out vec3 v_normal;
out vec2 v_uv;
out vec4 v_light;
out vec3 v_pos;
void main() {
    gl_Position = mvp * vec4(in_pos, 1.0);
    v_color = in_color;
    v_normal = in_normal;
    v_uv = in_uv;
    v_pos = in_pos;
    // look the shadow up a little off the surface, along the normal: no acne, no gaps
    v_light = light_mvp * vec4(in_pos + in_normal * 0.06, 1.0);
}
"""

WORLD_FS = """
#version 330
uniform float grid;
uniform vec3 sun;
uniform vec3 eye;           // camera position
uniform vec3 focus;         // the player, for distance haze
uniform vec3 sky_horizon;
uniform float fog_start;
uniform float fog_end;
uniform sampler2DShadow shadow_map;
in vec3 v_color;
in vec3 v_normal;
in vec2 v_uv;
in vec4 v_light;
in vec3 v_pos;
out vec4 f_color;

float sun_visible() {
    vec3 p = v_light.xyz / v_light.w * 0.5 + 0.5;
    if (p.x <= 0.0 || p.x >= 1.0 || p.y <= 0.0 || p.y >= 1.0 || p.z >= 1.0) return 1.0;
    float lit = 0.0;
    vec2 texel = 1.0 / vec2(textureSize(shadow_map, 0));
    for (int x = -1; x <= 1; x++)
        for (int y = -1; y <= 1; y++)
            lit += texture(shadow_map, vec3(p.xy + vec2(x, y) * texel, p.z - 0.0004));
    return lit / 9.0;
}

vec3 aces(vec3 x) {
    return clamp(x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void main() {
    vec3 n = normalize(v_normal);
    vec3 albedo = pow(v_color, vec3(2.2));                // colours and AO into linear light
    float ndl = max(dot(n, sun), 0.0);
    float shadow = ndl > 0.0 ? sun_visible() : 0.0;
    vec3 sun_light = vec3(1.0, 0.93, 0.82) * 1.5 * ndl * shadow;
    vec3 sky_light = mix(vec3(0.15, 0.13, 0.10), vec3(0.28, 0.36, 0.50), 0.5 + 0.5 * n.z);  // bounce .. sky
    vec3 color = albedo * (sun_light + sky_light);
    // water: a sun glint
    if (v_color.b > v_color.r * 1.6 && v_color.b > v_color.g * 1.15 && n.z > 0.5) {
        vec3 h = normalize(sun + normalize(eye - v_pos));
        color += vec3(1.0, 0.95, 0.85) * pow(max(dot(n, h), 0.0), 90.0) * 1.6 * shadow;
    }
    color = aces(color * 0.6);
    vec2 w = fwidth(v_uv);
    float ex = min(v_uv.x, 1.0 - v_uv.x) / max(w.x, 1e-5);
    float ey = min(v_uv.y, 1.0 - v_uv.y) / max(w.y, 1e-5);
    color *= 1.0 - 0.25 * (1.0 - clamp(min(ex, ey), 0.0, 1.0)) * grid;
    color = pow(color, vec3(1.0 / 2.2));
    float haze = smoothstep(fog_start, fog_end, distance(v_pos.xy, focus.xy));
    f_color = vec4(mix(color, sky_horizon, haze), 1.0);
}
"""

SHADOW_VS = """
#version 330
uniform mat4 light_mvp;
in vec3 in_pos;
void main() {
    gl_Position = light_mvp * vec4(in_pos, 1.0);
}
"""

SHADOW_FS = """
#version 330
void main() {}
"""

SKY_VS = """
#version 330
in vec2 in_pos;
out float v_h;
void main() {
    gl_Position = vec4(in_pos, 0.9999, 1.0);
    v_h = in_pos.y * 0.5 + 0.5;
}
"""

SKY_FS = """
#version 330
uniform vec3 zenith;
uniform vec3 horizon;
in float v_h;
out vec4 f_color;
void main() {
    f_color = vec4(mix(horizon, zenith, smoothstep(0.0, 1.0, v_h)), 1.0);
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


def perspective(fov, aspect, near, far):
    f = 1 / math.tan(fov / 2)
    m = np.zeros((4, 4), dtype=np.float64)
    m[0, 0], m[1, 1] = f / aspect, f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = 2 * far * near / (near - far)
    m[3, 2] = -1.0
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


def corner_ao(side1, side2, corner):
    """Classic voxel AO: how open a vertex is, from its two side neighbours and the diagonal."""
    level = 3 - (side1.astype(np.int64) + side2 + corner)
    level[side1 & side2] = 0
    return AO_CURVE[level]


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


def quads_to_buffers(corners, colors, normals, ao):
    """corners [n,4,3], colors [n,3], normals [n,3], ao [n,4] -> vertex bytes, index bytes.
    Each quad is split along the diagonal that keeps AO gradients smooth."""
    n = len(corners)
    uv = np.broadcast_to(np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32), (n, 4, 2))
    vcol = colors[:, None, :] * ao[:, :, None]
    vnorm = np.broadcast_to(normals[:, None, :], (n, 4, 3))
    verts = np.concatenate([corners, vcol, vnorm, uv], 2).astype(np.float32)
    flip = (ao[:, 0] + ao[:, 2]) < (ao[:, 1] + ao[:, 3])
    pattern = np.where(flip[:, None], np.array([1, 2, 3, 1, 3, 0]), np.array([0, 1, 2, 0, 2, 3]))
    idx = (np.arange(n, dtype=np.uint32)[:, None] * 4 + pattern.astype(np.uint32)).ravel()
    return verts.tobytes(), idx.astype(np.uint32).tobytes()


class Renderer3D:
    def __init__(self, world, size):
        self.world = world
        self.ctx = moderngl.create_context()
        self.world_prog = self.ctx.program(vertex_shader=WORLD_VS, fragment_shader=WORLD_FS)
        self.flat_prog = self.ctx.program(vertex_shader=FLAT_VS, fragment_shader=FLAT_FS)
        self.overlay_prog = self.ctx.program(vertex_shader=OVERLAY_VS, fragment_shader=OVERLAY_FS)
        self.shadow_prog = self.ctx.program(vertex_shader=SHADOW_VS, fragment_shader=SHADOW_FS)
        self.sky_prog = self.ctx.program(vertex_shader=SKY_VS, fragment_shader=SKY_FS)
        self.shadow_tex = self.ctx.depth_texture((SHADOW_SIZE, SHADOW_SIZE))
        self.shadow_tex.compare_func = "<="
        self.shadow_tex.filter = moderngl.LINEAR, moderngl.LINEAR   # hardware 2x2 PCF on top of ours
        self.shadow_fbo = self.ctx.framebuffer(depth_attachment=self.shadow_tex)
        self.light_mvp = np.identity(4)
        quad = np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype=np.float32)
        quad_buf = self.ctx.buffer(quad)
        self.overlay_vao = self.ctx.vertex_array(self.overlay_prog, [(quad_buf, "2f", "in_pos")])
        self.sky_vao = self.ctx.vertex_array(self.sky_prog, [(quad_buf, "2f", "in_pos")])
        self.overlay_tex = None
        self.size = size
        self.distance = 30.0             # zoom: camera distance from the player
        self.yaw = math.radians(45)      # camera sits south-east of the player
        self.pitch = math.radians(38)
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
        # heights with a one-column border (0 outside the world) so neighbours are plain slices
        P = np.zeros((y1 - cy + 2, x1 - cx + 2), dtype=np.int64)
        gy0, gy1, gx0, gx1 = max(cy - 1, 0), min(y1 + 1, GRID_H), max(cx - 1, 0), min(x1 + 1, GRID_W)
        P[gy0 - (cy - 1):gy1 - (cy - 1), gx0 - (cx - 1):gx1 - (cx - 1)] = self.heights[gy0:gy1, gx0:gx1]
        H = P[1:-1, 1:-1]
        N, S, W, E = P[:-2, 1:-1], P[2:, 1:-1], P[1:-1, :-2], P[1:-1, 2:]
        NW, NE, SW, SE = P[:-2, :-2], P[:-2, 2:], P[2:, :-2], P[2:, 2:]
        T = np.array([row[cx:x1] for row in w.top[cy:y1]], dtype=np.int64)
        ys, xs = np.mgrid[cy:y1, cx:x1]

        corners_l, colors_l, normals_l, ao_l = [], [], [], []

        # tops: corners NW, NE, SE, SW (world), AO from the columns around each corner
        x, y, h = xs.ravel(), ys.ravel(), H.ravel()
        X, Y, Z = x.astype(np.float32), -y.astype(np.float32), h.astype(np.float32)
        corners_l.append(np.stack([np.stack([X, Y, Z], 1), np.stack([X + 1, Y, Z], 1),
                                   np.stack([X + 1, Y - 1, Z], 1), np.stack([X, Y - 1, Z], 1)], 1))
        colors_l.append(COLOR_TABLE[T.ravel()] + jitter(x, y)[:, None])
        normals_l.append(np.broadcast_to(np.array([0, 0, 1], dtype=np.float32), (len(x), 3)))
        hi = lambda a: (a > H).ravel()  # noqa: E731
        ao_l.append(np.stack([corner_ao(hi(N), hi(W), hi(NW)), corner_ao(hi(N), hi(E), hi(NE)),
                              corner_ao(hi(S), hi(E), hi(SE)), corner_ao(hi(S), hi(W), hi(SW))], 1))

        # sides: one quad per exposed block, so each shows its own layer
        sides = (
            (E, (1, 0, 0), lambda X, Y, Z: [(X + 1, Y, Z), (X + 1, Y - 1, Z), (X + 1, Y - 1, Z + 1), (X + 1, Y, Z + 1)]),
            (W, (-1, 0, 0), lambda X, Y, Z: [(X, Y - 1, Z), (X, Y, Z), (X, Y, Z + 1), (X, Y - 1, Z + 1)]),
            (S, (0, -1, 0), lambda X, Y, Z: [(X, Y - 1, Z), (X + 1, Y - 1, Z), (X + 1, Y - 1, Z + 1), (X, Y - 1, Z + 1)]),
            (N, (0, 1, 0), lambda X, Y, Z: [(X + 1, Y, Z), (X, Y, Z), (X, Y, Z + 1), (X + 1, Y, Z + 1)]),
        )
        for neighbour, normal, quad in sides:
            counts = np.clip(H - neighbour, 0, None).ravel()
            total = int(counts.sum())
            if not total:
                continue
            sx = np.repeat(xs.ravel(), counts)
            sy = np.repeat(ys.ravel(), counts)
            sh = np.repeat(H.ravel(), counts)
            st = np.repeat(T.ravel(), counts)
            base = np.repeat(neighbour.ravel(), counts)
            starts = np.cumsum(counts) - counts
            sz = base + (np.arange(total) - np.repeat(starts, counts))
            kinds = layer_types(st, sh - 1 - sz)
            if w.edited:
                for i in np.nonzero([(int(a), int(b)) in w.edited for a, b in zip(sx, sy)])[0]:
                    kinds[i] = w.block(int(sx[i]), int(sy[i]), int(sz[i]))
            X, Y, Z = sx.astype(np.float32), -sy.astype(np.float32), sz.astype(np.float32)
            corners_l.append(np.stack([np.stack(p, 1) for p in quad(X, Y, Z)], 1))
            colors_l.append(COLOR_TABLE[kinds] + jitter(sx * 7 + sz, sy)[:, None])
            normals_l.append(np.broadcast_to(np.array(normal, dtype=np.float32), (total, 3)))
            # contact shadow: the bottom edge of the lowest exposed block meets the ground in front
            bottom = np.where(sz == base, CONTACT_AO, 1.0).astype(np.float32)
            ao_l.append(np.stack([bottom, bottom, np.ones(total, np.float32), np.ones(total, np.float32)], 1))

        verts, idx = quads_to_buffers(np.concatenate(corners_l), np.concatenate(colors_l).astype(np.float32),
                                      np.concatenate(normals_l), np.concatenate(ao_l))
        old = self.chunks.pop((cx, cy), None)
        if old:
            for res in old:
                res.release()
        vbo, ibo = self.ctx.buffer(verts), self.ctx.buffer(idx)
        vao = self.ctx.vertex_array(self.world_prog, [(vbo, VERTEX_FORMAT, "in_pos", "in_color", "in_normal", "in_uv")],
                                    ibo)
        shadow_vao = self.ctx.vertex_array(self.shadow_prog, [(vbo, "3f 3x4 3x4 2x4", "in_pos")], ibo)
        self.chunks[(cx, cy)] = (vao, shadow_vao, vbo, ibo)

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
            # its own faces, its neighbours' side faces and the AO of every column around it
            for ny in (y - 1, y, y + 1):
                for nx in (x - 1, x, x + 1):
                    if 0 <= nx < GRID_W and 0 <= ny < GRID_H:
                        dirty.add((nx // CHUNK * CHUNK, ny // CHUNK * CHUNK))
        for cx, cy in dirty:
            self.build_chunk(cx, cy)

    # --- camera ------------------------------------------------------------------------

    def zoom(self, steps):
        """Mouse wheel: each step moves the camera 12% closer (or further)."""
        self.distance = max(DISTANCE_MIN, min(DISTANCE_MAX, self.distance * 0.88 ** steps))

    def orbit(self, d_yaw, d_pitch):
        self.yaw = (self.yaw + d_yaw) % (2 * math.pi)
        self.pitch = max(PITCH_MIN, min(PITCH_MAX, self.pitch + d_pitch))

    def ground_axes(self):
        """(forward, right) on the ground in world axes: where screen-up and
        screen-right point, for walking relative to the camera."""
        forward = (-math.cos(self.yaw), -math.sin(self.yaw))
        right = (math.sin(self.yaw), -math.cos(self.yaw))
        return forward, right

    def set_camera(self, x, y, z):
        target = np.array([x, -y, z], dtype=np.float64)
        cp = math.cos(self.pitch)
        d = np.array([math.cos(self.yaw) * cp, -math.sin(self.yaw) * cp, math.sin(self.pitch)])
        eye = target + d * self.distance
        view = look_at(eye, target, np.array([0.0, 0.0, 1.0]))
        sw, sh = self.size
        proj = perspective(FOV, sw / max(1, sh), 0.3, 900.0)
        self.view, self.proj = view, proj
        self.mvp = proj @ view
        self.eye = eye
        self.focus = target
        # shadows matter most near the player; cover roughly what fills the screen around them
        self.set_light(target, self.distance * math.tan(FOV / 2) * 2.2 * sw / max(1, sh) + 10)

    def set_light(self, target, view_half):
        """Orthographic sun camera around the player, big enough for what is on screen,
        snapped to whole shadow-map texels so shadows do not shimmer as the player moves."""
        half = max(40.0, min(170.0, view_half * 1.15))
        up = np.array([0.0, 0.0, 1.0])
        side = np.cross(SUN, up)
        side /= np.linalg.norm(side)
        upv = np.cross(side, SUN)
        texel = 2 * half / SHADOW_SIZE
        snapped = target - side * (np.dot(target, side) % texel) - upv * (np.dot(target, upv) % texel)
        eye = snapped + SUN * 200.0
        view = look_at(eye, snapped, up)
        self.light_mvp = ortho(half, half, 50.0, 400.0) @ view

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
        return np.array([p0[0], -p0[1], p0[2]]), np.array([d[0], -d[1], d[2]])

    def pick_column(self, mx, my):
        """The column the mouse points at: walk the ray through the column grid (2D DDA)
        and stop at the first column the ray is below the top of. Returns (x, y) or None."""
        o, d = self.mouse_ray(mx, my)
        w = self.world
        top = MAX_HEIGHT + 1
        if d[2] < -1e-9:
            t = max(0.0, (top - o[2]) / d[2])      # skip the empty air above the tallest column
            t_end = (0 - o[2]) / d[2]
        else:
            t, t_end = 0.0, 600.0
        if t_end <= t:
            return None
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
                if min(o[2] + d[2] * t, o[2] + d[2] * t_exit) <= h:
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

    def hover_block(self, tx, ty, color):
        """(faces, edges) vertex lists for the top block of column (tx, ty), grown a hair so
        the tint sits on top of the real faces: 6 faces as triangles, 12 edges as lines."""
        e = 0.012
        z1 = self.world.height[ty][tx] + e
        z0 = max(0, self.world.height[ty][tx] - 1) - e
        x0, x1, y0, y1 = tx - e, tx + 1 + e, -(ty - e), -(ty + 1 + e)
        c = [v / 255 for v in color]
        p = [(x, y, z) for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)]  # 8 corners
        quads = [(4, 5, 7, 6), (0, 2, 3, 1), (1, 3, 7, 5), (0, 4, 6, 2), (2, 6, 7, 3), (0, 1, 5, 4)]
        faces = []
        for a, b, cc, d in quads:
            for i in (a, b, cc, a, cc, d):
                faces.extend(p[i])
                faces.extend(c)
        edges = []
        for a, b in ((0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7),
                     (0, 4), (1, 5), (2, 6), (3, 7)):
            for i in (a, b):
                edges.extend(p[i])
                edges.extend(c)
        return faces, edges

    def box(self, x, y, z, w, h, color):
        """World-format vertices (6 per face, no index) for a character box centred on
        (x, y) with its bottom at z: top and four sides."""
        x0, x1, y0, y1 = x - w / 2, x + w / 2, -(y - w / 2), -(y + w / 2)
        z0, z1 = z, z + h
        c = list(np.array(color, dtype=np.float32) / 255.0)
        faces = [
            ([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], (0, 0, 1)),
            ([(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)], (1, 0, 0)),
            ([(x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1)], (-1, 0, 0)),
            ([(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)], (0, -1, 0)),
            ([(x1, y0, z0), (x0, y0, z0), (x0, y0, z1), (x1, y0, z1)], (0, 1, 0)),
        ]
        out = []
        for quad, normal in faces:
            a, b, cc, d = quad
            for p in (a, b, cc, a, cc, d):
                out.extend(p)
                out.extend(c)
                out.extend(normal)
                out.extend((0.5, 0.5))
        return out

    def frame(self, characters, show_grid, canvas, hover=None):
        """characters: [(character, (r, g, b), highlight)]; hover: (tx, ty, color, alpha) or
        None. Draws world, characters, the hover outline and the UI."""
        self.sync_world()
        ctx = self.ctx
        mvp = self.mvp.T.astype(np.float32).tobytes()  # column-major for GL
        light_mvp = self.light_mvp.T.astype(np.float32).tobytes()

        verts = []
        for char, color, highlight in characters:
            if highlight:  # lighter, as if lit up
                color = tuple(int(c + (255 - c) * 0.45) for c in color)
            verts += self.box(char.x, char.y, char.z, CHAR_SIZE, CHAR_HEIGHT, color)
        char_vbo = ctx.buffer(np.array(verts, dtype=np.float32).tobytes()) if verts else None

        # 1. shadow map: the depth of everything as the sun sees it
        self.shadow_fbo.use()
        self.shadow_fbo.clear(depth=1.0)
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.BLEND)
        self.shadow_prog["light_mvp"].write(light_mvp)
        for _vao, shadow_vao, _vbo, _ibo in self.chunks.values():
            shadow_vao.render()
        if char_vbo:
            sv = ctx.vertex_array(self.shadow_prog, [(char_vbo, "3f 3x4 3x4 2x4", "in_pos")])
            sv.render()
            sv.release()

        # 2. the screen: sky, then world and characters lit by sun and sky
        ctx.screen.use()
        ctx.viewport = (0, 0, self.size[0], self.size[1])
        ctx.clear(*SKY_HORIZON, depth=1.0)
        ctx.disable(moderngl.DEPTH_TEST)
        self.sky_prog["zenith"].value = SKY_ZENITH
        self.sky_prog["horizon"].value = SKY_HORIZON
        self.sky_vao.render(moderngl.TRIANGLE_STRIP)
        ctx.enable(moderngl.DEPTH_TEST)
        prog = self.world_prog
        prog["mvp"].write(mvp)
        prog["light_mvp"].write(light_mvp)
        prog["sun"].value = tuple(SUN)
        prog["eye"].value = tuple(self.eye)
        prog["focus"].value = tuple(self.focus)
        prog["sky_horizon"].value = SKY_HORIZON
        prog["fog_start"].value = FOG_START
        prog["fog_end"].value = FOG_END
        prog["grid"].value = 1.0 if show_grid else 0.0
        self.shadow_tex.use(1)
        prog["shadow_map"].value = 1
        for vao, _sv, _vbo, _ibo in self.chunks.values():
            vao.render()

        if char_vbo:
            vbo = char_vbo
            prog["grid"].value = 0.0
            vao = ctx.vertex_array(prog, [(vbo, VERTEX_FORMAT, "in_pos", "in_color", "in_normal", "in_uv")])
            vao.render()
            vao.release()
            # silhouettes where a character is hidden behind terrain
            sil = ctx.vertex_array(self.flat_prog, [(vbo, "3f 3f 3x4 2x4", "in_pos", "in_color")])
            ctx.enable(moderngl.BLEND)
            ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
            ctx.depth_func = ">"
            self.flat_prog["mvp"].write(mvp)
            self.flat_prog["alpha"].value = 0.35
            sil.render()
            ctx.depth_func = "<"
            sil.release()
            vbo.release()

        if hover:
            # the whole hovered block lights up: a tint over its visible faces, plus its edges
            tx, ty, color, alpha = hover
            faces, edges = self.hover_block(tx, ty, color)
            ctx.enable(moderngl.DEPTH_TEST)
            ctx.enable(moderngl.BLEND)
            ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
            ctx.depth_func = "<="
            ctx.screen.depth_mask = False
            self.flat_prog["mvp"].write(mvp)
            for data, mode, a in ((faces, moderngl.TRIANGLES, 0.30), (edges, moderngl.LINES, 0.85)):
                vbo = ctx.buffer(np.array(data, dtype=np.float32).tobytes())
                vao = ctx.vertex_array(self.flat_prog, [(vbo, "3f 3f", "in_pos", "in_color")])
                self.flat_prog["alpha"].value = a * alpha
                ctx.line_width = 2.0
                vao.render(mode)
                vao.release()
                vbo.release()
            ctx.screen.depth_mask = True
            ctx.depth_func = "<"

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
            # the surface's own byte order (BGRA on Windows), so no conversion per frame:
            # output channel R/G/B/A <- the byte (texture component) that holds it
            byte = {0xFF << (8 * i): "RGBA"[i] for i in range(4)}
            self.overlay_tex.swizzle = "".join(byte[m] for m in surf.get_masks())
        self.overlay_tex.write(surf.get_view("2"))
        self.overlay_tex.use(0)
        self.overlay_prog["tex"].value = 0
        self.overlay_vao.render(moderngl.TRIANGLE_STRIP)

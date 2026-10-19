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

from items import COLORS, ITEM_SIZE
from world import (AIR, BLOCK_TYPES, CHAR_HEIGHT, CHAR_SIZE, DOOR, GLASS, GRID_H, GRID_W, MAX_HEIGHT, OPAQUE, PLANTS, SEA_LEVEL,
                   TILE_COLORS, WATER)

CHUNK = 32
PITCH_MIN, PITCH_MAX = math.radians(2), math.radians(89)
FOV = math.radians(50)
DISTANCE_MIN, DISTANCE_MAX = 6.0, 120.0   # camera distance from the player, in blocks
# 0..3 open sides at a corner; the shader turns colours into linear light (gamma 2.2),
# so these become about 0.49 / 0.65 / 0.81 / 1.0 of the light
AO_CURVE = np.array([0.72, 0.82, 0.91, 1.0], dtype=np.float32)
DAY_LENGTH = 20 * 60.0        # seconds for a whole day and night
START_TIME = 0.30             # time of day at the start (0 sunrise, 0.25 noon, 0.5 sunset, 0.75 midnight)
SUN_TILT = 0.35               # the sun and moon pass a little to the south
SHADOW_SIZE = 2048
SKY_ZENITH, SKY_HORIZON = (0.33, 0.55, 0.85), (0.74, 0.84, 0.94)   # midday


def mix(a, b, t):
    t = max(0.0, min(1.0, t))
    return tuple(x + (y - x) * t for x, y in zip(a, b))


def smoothstep(a, b, x):
    t = max(0.0, min(1.0, (x - a) / (b - a)))
    return t * t * (3 - 2 * t)


def sky_state(time_of_day):
    """Everything the light depends on at a time of day (0..1): directions to the sun and
    moon (GL axes), which of them lights the world, its colour, the sky light from above
    and below, the sky colours, and how much the stars show."""
    a = 2 * math.pi * time_of_day          # 0: sunrise in the east, pi/2: noon, pi: sunset
    sun = np.array([math.cos(a), -SUN_TILT, math.sin(a)])
    sun /= np.linalg.norm(sun)
    moon = np.array([-sun[0], sun[1], -sun[2]])
    day = smoothstep(-0.10, 0.25, sun[2])            # 0 at night, 1 in daylight
    dusk = smoothstep(0.35, 0.0, abs(sun[2])) * smoothstep(-0.25, 0.0, sun[2])   # low sun glow
    if sun[2] > -0.04:
        light_dir = sun
        strength = smoothstep(-0.04, 0.2, sun[2]) * 1.5
        color = mix((1.0, 0.93, 0.82), (1.0, 0.62, 0.38), dusk)
    else:
        light_dir = moon
        strength = smoothstep(-0.04, 0.2, moon[2]) * 0.32
        color = (0.62, 0.72, 1.0)
    sun_color = tuple(c * strength for c in color)
    night_amb = 0.10
    amb = night_amb + (1 - night_amb) * day
    sky_up = tuple(c * amb for c in mix((0.28, 0.36, 0.50), (0.35, 0.30, 0.42), dusk * 0.6))
    sky_down = tuple(c * amb for c in (0.15, 0.13, 0.10))
    zenith = mix(mix((0.015, 0.025, 0.07), SKY_ZENITH, day), (0.30, 0.34, 0.58), dusk * 0.7)
    horizon = mix(mix((0.05, 0.07, 0.14), SKY_HORIZON, day), (0.96, 0.62, 0.42), dusk)
    return {"sun": sun, "moon": moon, "light_dir": light_dir, "sun_color": sun_color,
            "sky_up": sky_up, "sky_down": sky_down, "zenith": zenith, "horizon": horizon,
            "stars": 1 - smoothstep(-0.20, 0.05, sun[2]), "day": day, "angle": a}


def clock(time_of_day):
    """'HH:MM', with sunrise at 06:00 and sunset at 18:00."""
    minutes = int(((time_of_day * 24 + 6) % 24) * 60)
    return f"{minutes // 60:02d}:{minutes % 60:02d}"
FOG_START, FOG_END = 95.0, 190.0                                   # blocks from the player
VERTEX_FORMAT = "3f 3f 3f 2f 1f 1f"   # position, colour, normal, uv, ambient occlusion, material
VERTEX_NAMES = ("in_pos", "in_color", "in_normal", "in_uv", "in_ao", "in_material")
POS_ONLY = "3f 3x4 3x4 2x4 1x4 1x4"       # the same vertices, position only (shadow pass)
POS_COLOR = "3f 3f 3x4 2x4 1x4 1x4"       # position and colour (silhouettes)

WORLD_VS = """
#version 330
uniform mat4 mvp;
uniform mat4 light_mvp;
uniform float water;        // 1 while drawing the water surface
uniform float time;
in vec3 in_pos;
in vec3 in_color;
in vec3 in_normal;
in vec2 in_uv;
in float in_ao;
in float in_material;
out vec3 v_color;
out vec3 v_normal;
out vec2 v_uv;
out vec4 v_light;
out vec3 v_pos;
out float v_ao;
flat out int v_material;
void main() {
    vec3 pos = in_pos;
    v_ao = in_ao;
    v_material = int(in_material + 0.5);
    vec3 normal = in_normal;
    if (water > 0.5 && in_normal.z > 0.5) {
        // gentle waves: a few crossing swells, and a normal that leans with them
        float a = pos.x * 0.9 + time * 1.3, b = pos.y * 0.7 - time * 1.1, c = (pos.x + pos.y) * 0.45 + time * 0.8;
        pos.z += 0.045 * (sin(a) + sin(b)) + 0.03 * sin(c);
        normal = normalize(vec3(-0.06 * cos(a) - 0.02 * cos(c), -0.05 * cos(b) - 0.02 * cos(c), 1.0));
    }
    gl_Position = mvp * vec4(pos, 1.0);
    v_color = in_color;
    v_normal = normal;
    v_uv = in_uv;
    v_pos = pos;
    // look the shadow up a little off the surface, along the normal: no acne, no gaps
    v_light = light_mvp * vec4(pos + normal * 0.06, 1.0);
}
"""

WORLD_FS = """
#version 330
uniform float grid;
uniform vec3 sun;           // towards whichever of sun and moon lights the world
uniform vec3 sun_color;
uniform vec3 sky_up;
uniform vec3 sky_down;
uniform vec3 eye;           // camera position
uniform vec3 focus;         // the player, for distance haze
uniform vec3 sky_horizon;
uniform float fog_start;
uniform float fog_end;
uniform float water;
uniform float sea_level;
uniform float clip_z;       // the reflection pass draws only what is above the water
uniform float detail_dist;  // surface patterns only this close (0: none, for the cheap reflection pass)
uniform float cut_z;        // under a roof: nothing from this height up is drawn near the player (1000: off)
uniform float cut_radius;   // how far around the player the roof is cut away
uniform float tunnel;       // occluders this close to the player are seen through along the view line
uniform sampler2D reflection;
uniform vec2 screen;
uniform sampler2DShadow shadow_map;
in vec3 v_color;
in vec3 v_normal;
in vec2 v_uv;
in vec4 v_light;
in vec3 v_pos;
in float v_ao;
flat in int v_material;
out vec4 f_color;

float hash3(vec3 p) {
    p = fract(p * vec3(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yxz + 33.33);
    return fract((p.x + p.y) * p.z);
}

// a block's look: 16x16 "pixels" per face, like a hand-drawn texture, made up from hashes.
// Returns the albedo (display colour); alpha < 0.5 means a hole (plants).
vec4 surface(int m, vec3 base, vec2 uv, vec3 cell, vec3 n) {
    vec2 px = floor(uv * 16.0);
    float face = n.z > 0.5 ? 1.0 : n.z < -0.5 ? 2.0 : abs(n.x) > 0.5 ? 3.0 : 4.0;
    float h = hash3(cell * 17.0 + vec3(px, face * 31.0));
    float h2 = hash3(cell * 5.0 + vec3(floor(px / 2.0), face * 7.0));
    bool top = n.z > 0.5, side = abs(n.z) < 0.5;
    vec3 stone = vec3(0.46, 0.46, 0.49) * (0.82 + 0.3 * h2 + 0.08 * h);
    if (m == 1) {                                                   // grass block
        vec3 grass = base * (0.84 + 0.3 * h);
        if (top) return vec4(grass, 1.0);
        vec3 dirt = vec3(0.525, 0.376, 0.243) * (0.82 + 0.34 * h);
        float edge = 0.80 - 0.10 * hash3(cell + vec3(px.x, 0.0, face));
        return vec4(uv.y > edge ? grass : dirt, 1.0);
    }
    if (m == 2) return vec4(base * (h < 0.07 ? 0.6 : 0.82 + 0.34 * h), 1.0);       // dirt
    if (m == 3) return vec4(base * (0.92 + 0.15 * h), 1.0);                          // sand
    if (m == 5) return vec4(stone, 1.0);                                             // stone
    if (m == 6) {                                                                    // log
        if (!side) {
            float d = length(uv - 0.5);
            if (d > 0.43) return vec4(vec3(0.36, 0.27, 0.17) * (0.8 + 0.3 * h), 1.0);
            float ring = fract(d * 7.0);
            return vec4(mix(vec3(0.70, 0.55, 0.34), vec3(0.55, 0.42, 0.25), step(0.75, ring)) * (0.92 + 0.12 * h), 1.0);
        }
        float streak = hash3(cell + vec3(px.x, 3.0, face));
        return vec4(vec3(0.40, 0.31, 0.19) * (0.7 + 0.45 * streak) * (0.9 + 0.15 * h), 1.0);
    }
    if (m == 7) return vec4(base * (h < 0.12 ? 0.45 : 0.62 + 0.6 * h), 1.0);      // leaves
    if (m == 8 || m == 9) {                                                        // ores
        float blob = hash3(cell * 3.0 + vec3(floor(px / 3.0), face));
        float speck = step(0.78, blob) * step(0.35, h);
        vec3 ore = m == 8 ? vec3(0.08, 0.08, 0.09) : vec3(0.82, 0.62, 0.46);
        return vec4(mix(stone, ore, speck), 1.0);
    }
    if (m == 10) {                                                                 // gravel
        vec3 c = mix(vec3(0.50, 0.48, 0.46), vec3(0.42, 0.37, 0.33), step(0.5, h2));
        return vec4(c * (0.75 + 0.45 * h), 1.0);
    }
    if (m == 11 || m == 12 || m == 13) {                                           // planks and wooden things
        float rows = uv.y * 4.0;
        float row = floor(rows);
        float seam = step(fract(rows), 0.07);
        float joint = step(abs(fract(uv.x + hash3(cell + vec3(row, 9.0, face)) * 0.7) - 0.5), 0.02);
        float grain = hash3(cell + vec3(floor(uv.x * 16.0), row, face));
        vec3 wood = (m == 13 ? vec3(0.63, 0.45, 0.24) : vec3(0.69, 0.55, 0.35)) * (0.86 + 0.2 * grain);
        vec3 c = mix(wood, wood * 0.55, max(seam, joint));
        if (m == 12 && top) {                                                      // crafting table: a 3x3 grid
            vec2 g = fract(uv * 3.0);
            float line = step(min(g.x, g.y), 0.08) + step(0.86, max(abs(uv.x - 0.5), abs(uv.y - 0.5)) * 2.0 - 0.86 + 0.86);
            c = mix(c, vec3(0.30, 0.20, 0.10), clamp(step(min(g.x, g.y), 0.08), 0.0, 1.0));
        }
        if (m == 12 && side && uv.y > 0.5 && uv.y < 0.8 && abs(uv.x - 0.5) < 0.3)
            c = mix(c, vec3(0.32, 0.30, 0.30), step(0.5, hash3(cell + vec3(px, face))));    // tools on the side
        if (m == 13 && side) {                                                     // chest: a dark band and a latch
            if (uv.y > 0.56 && uv.y < 0.63) c = vec3(0.22, 0.15, 0.08);
            if (abs(uv.x - 0.5) < 0.07 && uv.y > 0.48 && uv.y < 0.66) c = vec3(0.75, 0.72, 0.62);
        }
        return vec4(c, 1.0);
    }
    if (m == 14 || m == 19) {                                                      // cobblestone (and the furnace)
        vec2 q = uv * 4.0;
        vec2 cellq = floor(q);
        float best = 9.0;
        vec2 id = vec2(0.0);
        for (int y = -1; y <= 1; y++)
            for (int x = -1; x <= 1; x++) {
                vec2 c = cellq + vec2(x, y);
                vec2 pt = c + vec2(hash3(cell + vec3(c, face)), hash3(cell + vec3(c.yx, face + 3.0))) * 0.8 + 0.1;
                float d = distance(q, pt);
                if (d < best) { best = d; id = c; }
            }
        float shade = 0.75 + 0.35 * hash3(cell + vec3(id, face + 5.0));
        vec3 c = vec3(0.45, 0.45, 0.47) * shade * (best > 0.62 ? 0.55 : 1.0);
        if (m == 14 && side && abs(uv.x - 0.5) < 0.22 && uv.y > 0.15 && uv.y < 0.45) c = vec3(0.08, 0.06, 0.05);
        return vec4(c, 1.0);
    }
    if (m == 18) return vec4(base * (0.94 + 0.06 * h), 1.0);                       // snow
    if (m == 20) {                                                                 // glass: a frame and streaks
        if (px.x == 0.0 || px.x == 15.0 || px.y == 0.0 || px.y == 15.0) return vec4(base * 0.92, 1.0);
        float d = px.x - px.y;
        if ((d == 4.0 || d == 5.0) && px.x > 6.0 && px.x < 12.0) return vec4(1.0, 1.0, 1.0, 1.0);
        if ((d == -3.0) && px.x > 2.0 && px.x < 6.0) return vec4(1.0, 1.0, 1.0, 1.0);
        return vec4(0.0);
    }
    if (m == 21) {                                                                 // door: boards, frame, panes
        vec3 wood = base * (0.86 + 0.2 * hash3(vec3(floor(uv.x * 4.0), cell.z, face)) + 0.06 * h);
        if (!side) return vec4(wood * 0.9, 1.0);
        if (px.x <= 1.0 || px.x >= 14.0 || px.y <= 1.0 || px.y >= 14.0) wood *= 0.72;
        if (fract(uv.x * 4.0) < 0.07) wood *= 0.8;
        if (abs(px.x - 11.5) < 1.0 && abs(px.y - 7.5) < 1.0) return vec4(0.25, 0.22, 0.2, 1.0);   // handle
        return vec4(wood, 1.0);
    }
    if (m == 22) {                                                                 // stone bricks
        float row = floor(uv.y * 4.0);
        float col = floor(uv.x * 2.0 + (mod(row, 2.0) == 0.0 ? 0.0 : 0.5));
        vec2 inb = vec2(fract(uv.x * 2.0 + (mod(row, 2.0) == 0.0 ? 0.0 : 0.5)), fract(uv.y * 4.0));
        if (inb.x < 0.06 || inb.y < 0.12) return vec4(base * 0.55, 1.0);
        return vec4(base * (0.88 + 0.12 * hash3(vec3(col, row, face) + cell) + 0.05 * h), 1.0);
    }
    if (m == 15) {                                                                 // tall grass: blades
        float blade = hash3(vec3(px.x, cell.x, cell.y));
        float tall = 0.35 + 0.6 * blade;
        if (uv.y > tall || hash3(vec3(px.x, 7.0, cell.z)) < 0.35) return vec4(0.0);
        return vec4(base * (0.7 + 0.5 * uv.y) * (0.9 + 0.2 * h), 1.0);
    }
    if (m == 16 || m == 17) {                                                      // flowers: stem and petals
        vec2 c = uv - vec2(0.5, 0.72);
        if (length(c * vec2(1.0, 1.15)) < 0.17) return vec4(base * (0.85 + 0.25 * h), 1.0);
        if (length(c) < 0.05) return vec4(0.95, 0.85, 0.30, 1.0);
        if (abs(uv.x - 0.5) < 0.04 && uv.y < 0.62) return vec4(0.25, 0.55, 0.20, 1.0);
        return vec4(0.0);
    }
    return vec4(base, 1.0);
}

float sun_visible() {
    vec3 p = v_light.xyz / v_light.w * 0.5 + 0.5;
    if (p.x <= 0.0 || p.x >= 1.0 || p.y <= 0.0 || p.y >= 1.0 || p.z >= 1.0) return 1.0;
    if (detail_dist <= 0.0) return texture(shadow_map, vec3(p.xy, p.z - 0.0004));
    // four taps, each filtered 2x2 by the hardware: soft edges at a quarter of a 3x3 kernel's cost
    vec2 texel = 1.0 / vec2(textureSize(shadow_map, 0));
    float lit = 0.0;
    for (int x = 0; x < 2; x++)
        for (int y = 0; y < 2; y++)
            lit += texture(shadow_map, vec3(p.xy + (vec2(x, y) - 0.5) * texel * 1.5, p.z - 0.0004));
    return lit / 4.0;
}

vec3 aces(vec3 x) {
    return clamp(x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void main() {
#ifndef OPAQUE_ONLY
    // (OPAQUE_ONLY: the build for solid terrain away from the player. Without any discard in the
    // shader the GPU can reject hidden fragments before shading them, which is most of the cost)
    if (v_pos.z < clip_z) discard;
    // see the player: a cut-away of the roof over them, and a narrow tunnel through whatever stands
    // between the camera and them close by (walls, trunks); both only near the player
    vec2 off = v_pos.xy - focus.xy;
    float near_player = dot(off, off);
    if (near_player < cut_radius * cut_radius
        && (v_pos.z > cut_z + 0.01 || (v_pos.z > cut_z - 0.01 && v_normal.z < -0.5))) discard;
    if (near_player < tunnel * tunnel && v_pos.z > focus.z - 0.95) {   // never the floor under them
        vec3 seg = focus - eye;
        float t = dot(v_pos - eye, seg) / dot(seg, seg);
        if (t > 0.0 && t < 0.97 && distance(v_pos, eye + seg * t) < 1.1) discard;
    }
#endif
    vec3 n = normalize(v_normal);
    vec3 base = v_color;
    bool plant = (v_material >= 15 && v_material <= 17) || v_material == 20 || v_material == 21;   // cut-outs
    if (v_material > 0 && water < 0.5 && (plant || distance(v_pos, eye) < detail_dist)) {
        vec3 cell = floor(v_pos - n * 0.5);
        vec4 sf = surface(v_material, v_color, v_uv, cell, n);
#ifndef OPAQUE_ONLY
        if (sf.a < 0.5) discard;
#endif
        base = sf.rgb;
    }
    vec3 albedo = pow(base * v_ao, vec3(2.2));            // colours and AO into linear light
    float ndl = max(dot(n, sun), 0.0);
    float shadow = ndl > 0.0 ? sun_visible() : 0.0;
    vec3 sun_light = sun_color * ndl * shadow;
    vec3 sky_light = mix(sky_down, sky_up, 0.5 + 0.5 * n.z);  // bounce .. sky
    vec3 color = albedo * (sun_light + sky_light);
    if (water < 0.5 && v_pos.z < sea_level - 0.01) {
        // under water: light is absorbed with depth, red first, so the bottom turns dark blue-green
        float depth = sea_level - v_pos.z;
        color *= exp(-depth * vec3(0.55, 0.28, 0.18));
    }
    float alpha = 1.0;
    float fresnel = 0.0;
    if (water > 0.5) {
        // see-through at your feet, more mirror-like towards the horizon, and sun glints
        vec3 v = normalize(eye - v_pos);
        fresnel = pow(1.0 - max(dot(n, v), 0.0), 4.0);
        vec3 deep = vec3(0.010, 0.050, 0.110);              // the colour water takes on with depth
        color = mix(deep, color, 0.25);
        vec3 sky = pow(sky_horizon, vec3(2.2)) * 1.2;
        color = mix(color, sky, fresnel * 0.6);
        vec3 h = normalize(sun + v);
        color += sun_color * pow(max(dot(n, h), 0.0), 120.0) * 2.0 * shadow;
        alpha = mix(0.72, 0.96, fresnel);
    }
    color = aces(color * 0.6);
    vec2 w = fwidth(v_uv);
    float ex = min(v_uv.x, 1.0 - v_uv.x) / max(w.x, 1e-5);
    float ey = min(v_uv.y, 1.0 - v_uv.y) / max(w.y, 1e-5);
    color *= 1.0 - 0.25 * (1.0 - clamp(min(ex, ey), 0.0, 1.0)) * grid;
    color = pow(color, vec3(1.0 / 2.2));
    if (water > 0.5) {
        // a mirror image of the world above, rippled by the waves
        vec2 uv = gl_FragCoord.xy / screen + n.xy * 0.035;
        vec3 mirrored = texture(reflection, uv).rgb;
        float amount = 0.14 + 0.46 * fresnel;
        color = mix(color, mirrored, amount);
        alpha = max(alpha, amount);
    }
    float haze = smoothstep(fog_start, fog_end, distance(v_pos.xy, focus.xy));
    f_color = vec4(mix(color, sky_horizon, haze), mix(alpha, 1.0, haze));
}
"""

SHADOW_VS = """
#version 330
uniform mat4 light_mvp;
uniform vec3 offset;        // the clouds drift; everything else passes 0
in vec3 in_pos;
void main() {
    gl_Position = light_mvp * vec4(in_pos + offset, 1.0);
}
"""

CLOUD_VS = """
#version 330
uniform mat4 mvp;
uniform vec3 offset;
in vec3 in_pos;
in vec3 in_normal;
out vec3 v_normal;
out vec3 v_pos;
void main() {
    vec3 pos = in_pos + offset;
    gl_Position = mvp * vec4(pos, 1.0);
    v_normal = in_normal;
    v_pos = pos;
}
"""

CLOUD_FS = """
#version 330
uniform vec3 focus;
uniform vec3 eye;
uniform vec3 sky_horizon;
uniform float light;        // 1 by day, lower at night
in vec3 v_normal;
in vec3 v_pos;
out vec4 f_color;
void main() {
    float up = v_normal.z * 0.5 + 0.5;                  // bright tops, grey undersides
    vec3 color = mix(vec3(0.70, 0.73, 0.78), vec3(1.0), up) * light;
    float dist = distance(v_pos.xy, focus.xy);
    float fade = 1.0 - smoothstep(150.0, 320.0, dist);   // far clouds melt into the sky
    fade *= smoothstep(12.0, 45.0, distance(v_pos, eye));  // and the ones right at the camera clear away
    fade *= clamp((CLOUD_TOP + 8.0 - eye.z) / 20.0, 0.18, 1.0);   // from above the clouds: thin wisps
    f_color = vec4(mix(sky_horizon, color, 0.85), 0.82 * fade);
}
"""

CLOUD_HEIGHT = MAX_HEIGHT + 12.0
CLOUD_CELL = 8          # blocks per cloud cell
CLOUD_TILE = 48         # cells per side of the repeating cloud tile
CLOUD_THICK = 3.0
WIND = 0.9              # blocks per second, towards the east


def cloud_mesh(seed=11):
    """One tile of blocky clouds: (vertices [pos, normal] as float32, vertex count)."""
    rng = np.random.default_rng(seed)
    n = CLOUD_TILE
    field = rng.random((n // 4 + 2, n // 4 + 2))
    # smooth blobs: upsample a coarse random field and threshold it
    yy, xx = np.mgrid[0:n, 0:n] / 4.0
    x0, y0 = np.floor(xx).astype(int), np.floor(yy).astype(int)
    fx, fy = xx - x0, yy - y0
    sx, sy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    top = field[y0, x0] + (field[y0, x0 + 1] - field[y0, x0]) * sx
    bot = field[y0 + 1, x0] + (field[y0 + 1, x0 + 1] - field[y0 + 1, x0]) * sx
    smooth = top + (bot - top) * sy
    cloud = (smooth + rng.random((n, n)) * 0.18) > 0.66
    z0, z1 = CLOUD_HEIGHT, CLOUD_HEIGHT + CLOUD_THICK
    c = CLOUD_CELL
    out = []

    def quad(pts, normal):
        for i in (0, 1, 2, 0, 2, 3):
            out.extend(pts[i])
            out.extend(normal)

    for j in range(n):
        for i in range(n):
            if not cloud[j, i]:
                continue
            x0_, x1_, y0_, y1_ = i * c, (i + 1) * c, -(j * c), -((j + 1) * c)
            quad([(x0_, y0_, z1), (x1_, y0_, z1), (x1_, y1_, z1), (x0_, y1_, z1)], (0, 0, 1))
            quad([(x0_, y1_, z0), (x1_, y1_, z0), (x1_, y0_, z0), (x0_, y0_, z0)], (0, 0, -1))
            if not cloud[j, (i + 1) % n]:
                quad([(x1_, y0_, z0), (x1_, y1_, z0), (x1_, y1_, z1), (x1_, y0_, z1)], (1, 0, 0))
            if not cloud[j, (i - 1) % n]:
                quad([(x0_, y1_, z0), (x0_, y0_, z0), (x0_, y0_, z1), (x0_, y1_, z1)], (-1, 0, 0))
            if not cloud[(j + 1) % n, i]:
                quad([(x0_, y1_, z0), (x1_, y1_, z0), (x1_, y1_, z1), (x0_, y1_, z1)], (0, -1, 0))
            if not cloud[(j - 1) % n, i]:
                quad([(x1_, y0_, z0), (x0_, y0_, z0), (x0_, y0_, z1), (x1_, y0_, z1)], (0, 1, 0))
    data = np.array(out, dtype=np.float32)
    return data, len(data) // 6

SHADOW_FS = """
#version 330
void main() {}
"""

SKY_VS = """
#version 330
in vec2 in_pos;
out vec2 v_ndc;
void main() {
    gl_Position = vec4(in_pos, 0.9999, 1.0);
    v_ndc = in_pos;
}
"""

SKY_FS = """
#version 330
uniform mat4 inv_vp;
uniform vec3 eye;
uniform vec3 zenith;
uniform vec3 horizon;
uniform vec3 sun_dir;
uniform vec3 moon_dir;
uniform float stars;
uniform float angle;        // how far the sky has turned (the sun's angle)
in vec2 v_ndc;
out vec4 f_color;

float hash(vec3 p) {
    p = fract(p * 0.3183099 + 0.1);
    p *= 17.0;
    return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
}

void main() {
    vec4 far = inv_vp * vec4(v_ndc, 1.0, 1.0);
    vec3 dir = normalize(far.xyz / far.w - eye);
    float up = dir.z;
    vec3 color = mix(horizon, zenith, smoothstep(0.0, 0.55, up));
    color = mix(color, horizon * 0.7, smoothstep(0.0, -0.3, up));     // below the horizon
    // the sun: a disc with a glow
    float s = dot(dir, sun_dir);
    color += vec3(1.0, 0.85, 0.6) * pow(max(s, 0.0), 300.0) * 0.6;
    color = mix(color, vec3(1.0, 0.97, 0.88), smoothstep(0.9993, 0.9996, s));
    // the moon: a pale disc
    float m = dot(dir, moon_dir);
    color = mix(color, vec3(0.85, 0.88, 0.95), smoothstep(0.9995, 0.9997, m) * (1.0 - smoothstep(-0.1, 0.0, -moon_dir.z) * 0.0));
    // stars, fixed to the turning sky
    if (stars > 0.0 && up > 0.0) {
        float c = cos(-angle), sn = sin(-angle);
        vec3 d = vec3(c * dir.x - sn * dir.z, dir.y, sn * dir.x + c * dir.z);
        vec3 cell = floor(d * 160.0);
        float h = hash(cell);
        if (h > 0.996) {
            float twinkle = 0.6 + 0.4 * sin(h * 900.0 + angle * 400.0);
            color += vec3(0.9, 0.92, 1.0) * stars * twinkle * smoothstep(0.0, 0.15, up) * (h - 0.996) * 250.0;
        }
    }
    f_color = vec4(color, 1.0);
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

CRACK_VS = """
#version 330
uniform mat4 mvp;
in vec3 in_pos;
in vec2 in_uv;
out vec2 v_uv;
void main() {
    gl_Position = mvp * vec4(in_pos, 1.0);
    v_uv = in_uv;
}
"""

CRACK_FS = """
#version 330
uniform sampler2D cracks;
uniform float stage;        // 0..CRACK_STAGES-1
uniform float stages;
uniform float shade;        // extra darkening as the block weakens
in vec2 v_uv;
out vec4 f_color;
void main() {
    vec4 c = texture(cracks, vec2((v_uv.x + stage) / stages, v_uv.y));
    f_color = vec4(0.0, 0.0, 0.0, max(c.a, shade));
}
"""

CRACK_STAGES = 10
CRACK_SIZE = 64


def crack_atlas(seed=3):
    """CRACK_STAGES crack pictures side by side (RGBA bytes): branching cracks that start
    near the middle and grow outwards stage by stage, each stage keeping the earlier ones."""
    import random

    import pygame
    rng = random.Random(seed)
    n = CRACK_SIZE
    cracks = []
    for _ in range(7):
        x, y = n / 2 + rng.uniform(-8, 8), n / 2 + rng.uniform(-8, 8)
        angle = rng.uniform(0, 2 * math.pi)
        pts = [(x, y)]
        for _ in range(14):
            angle += rng.uniform(-0.7, 0.7)
            x, y = x + math.cos(angle) * rng.uniform(2.5, 4.5), y + math.sin(angle) * rng.uniform(2.5, 4.5)
            pts.append((x, y))
        cracks.append(pts)
        if rng.random() < 0.6:   # a side branch from halfway
            bx, by = pts[len(pts) // 2]
            a2 = angle + rng.choice((-1, 1)) * rng.uniform(0.8, 1.4)
            branch = [(bx, by)]
            for _ in range(6):
                a2 += rng.uniform(-0.5, 0.5)
                bx, by = bx + math.cos(a2) * 3.5, by + math.sin(a2) * 3.5
                branch.append((bx, by))
            cracks.append(branch)
    atlas = pygame.Surface((n * CRACK_STAGES, n), pygame.SRCALPHA)
    for stage in range(CRACK_STAGES):
        tile = pygame.Surface((n, n), pygame.SRCALPHA)
        grow = (stage + 1) / CRACK_STAGES
        for pts in cracks:
            k = max(2, int(len(pts) * grow))
            pygame.draw.lines(tile, (0, 0, 0, 215), False, pts[:k], 2)
        atlas.blit(tile, (stage * n, 0))
    return pygame.image.tobytes(atlas, "RGBA"), atlas.get_size()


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

COLOR_TABLE = np.zeros((BLOCK_TYPES, 3), dtype=np.float32)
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


def jitter(x, y):
    return (((x * 73856093) ^ (y * 19349663)) % 17 - 8).astype(np.float32) / 255.0


def corner_ao(side1, side2, corner):
    """Classic voxel AO: how open a vertex is, from its two side neighbours and the diagonal."""
    level = 3 - (side1.astype(np.int64) + side2 + corner)
    level[side1 & side2] = 0
    return AO_CURVE[level]


# the six faces of a voxel: outward normal in world axes (x east, y south, z up) and the
# four corners of the unit cell, going round the face
FACES = (
    ((1, 0, 0), ((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1))),
    ((-1, 0, 0), ((0, 1, 0), (0, 0, 0), (0, 0, 1), (0, 1, 1))),
    ((0, 1, 0), ((0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1))),
    ((0, -1, 0), ((1, 0, 0), (0, 0, 0), (0, 0, 1), (1, 0, 1))),
    ((0, 0, 1), ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))),
    ((0, 0, -1), ((0, 1, 0), (1, 1, 0), (1, 0, 0), (0, 0, 0))),
)


class Canvas:
    """The subset of SDL's renderer/texture API the UI code uses, drawing onto a
    transparent pygame surface instead. Lets chat.py and the HUD stay as they were.

    It keeps track of the area drawn on (`drawn`), so a frame clears and uploads only that and
    what the frame before drew, not the whole screen. Code that draws on .surface directly
    reports where with mark()."""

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
                # set_alpha(None) would switch blending off: the text's clear pixels would then
                # overwrite the box under it and punch a see-through hole around the letters
                surf.set_alpha(self.alpha)
                canvas.mark(canvas.surface.blit(surf, dst.topleft))

        self.Texture = Texture

    def resize(self, size):
        self.surface = self.pg.Surface(size, self.pg.SRCALPHA)
        self.drawn = self.surface.get_rect()     # this frame's drawing so far
        self.cleared = self.surface.get_rect()   # what clear_canvas() wiped at the start of it

    def get_viewport(self):
        return self.surface.get_rect()

    def mark(self, rect):
        rect = self.pg.Rect(rect).clip(self.surface.get_rect())
        if rect.w and rect.h:
            self.drawn = rect if self.drawn is None else self.drawn.union(rect)

    def changed(self):
        """The area that differs from the previous frame's canvas (None: nothing)."""
        if self.drawn is None:
            return self.cleared
        return self.drawn if self.cleared is None else self.drawn.union(self.cleared)

    def clear_canvas(self):
        if self.drawn is not None:
            self.surface.fill((0, 0, 0, 0), self.drawn)
        self.cleared, self.drawn = self.drawn, None

    def fill_rect(self, rect):
        color = tuple(self.draw_color) + ((255,) if len(self.draw_color) == 3 else ())
        self.mark(self.surface.fill(color, self.pg.Rect(rect)))

    def draw_rect(self, rect):
        color = tuple(self.draw_color) + ((255,) if len(self.draw_color) == 3 else ())
        self.mark(self.pg.draw.rect(self.surface, color, self.pg.Rect(rect), 1))


def quads_to_buffers(corners, colors, normals, ao, materials):
    """corners [n,4,3], colors [n,3], normals [n,3], ao [n,4], materials [n] -> vertex bytes,
    index bytes. Each quad is split along the diagonal that keeps AO gradients smooth."""
    n = len(corners)
    uv = np.broadcast_to(np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32), (n, 4, 2))
    vcol = np.broadcast_to(colors[:, None, :], (n, 4, 3))
    vnorm = np.broadcast_to(normals[:, None, :], (n, 4, 3))
    vmat = np.broadcast_to(np.asarray(materials, dtype=np.float32)[:, None, None], (n, 4, 1))
    verts = np.concatenate([corners, vcol, vnorm, uv, ao[:, :, None], vmat], 2).astype(np.float32)
    flip = (ao[:, 0] + ao[:, 2]) < (ao[:, 1] + ao[:, 3])
    # every face wound clockwise seen from outside (FACES mixes both once y is flipped), so the
    # backs of faces can be culled; faces with no outward normal (plants) are left as they are
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    ccw = (cross * normals).sum(1) > 0
    flip, ccw = flip[:, None], ccw[:, None]
    pattern = np.select([flip & ccw, flip, ccw],
                        [np.array([1, 3, 2, 1, 0, 3]), np.array([1, 2, 3, 1, 3, 0]), np.array([0, 2, 1, 0, 3, 2])],
                        np.array([0, 1, 2, 0, 2, 3]))
    idx = (np.arange(n, dtype=np.uint32)[:, None] * 4 + pattern.astype(np.uint32)).ravel()
    return verts.tobytes(), idx.astype(np.uint32).tobytes()


# Character models: boxes in the character's own frame (u forward, v to its left, w up from the
# feet), each with a colour ("main" = the character's colour) and an optional swing about a
# horizontal axis through `pivot` (the height of a hip or shoulder) for the walking animation.
SKIN, HAIR, JEANS, DARK, METAL, LENS = (222, 180, 142), (78, 52, 34), (52, 70, 140), (40, 40, 46), (150, 152, 160), (225, 230, 236)
MODELS = {
    "human": [
        # (center u, v, w), (size u, v, w), colour, pivot w, swing direction
        ((0, 0.12, 0.31), (0.24, 0.22, 0.62), JEANS, 0.62, 1),      # legs
        ((0, -0.12, 0.31), (0.24, 0.22, 0.62), JEANS, 0.62, -1),
        ((0, 0, 0.895), (0.28, 0.5, 0.55), "main", None, 0),        # shirt
        ((0, 0.34, 0.9), (0.2, 0.18, 0.55), "main", 1.15, -1),      # arms (sleeves)
        ((0, -0.34, 0.9), (0.2, 0.18, 0.55), "main", 1.15, 1),
        ((0, 0.34, 0.66), (0.2, 0.18, 0.08), SKIN, 1.15, -1),       # hands
        ((0, -0.34, 0.66), (0.2, 0.18, 0.08), SKIN, 1.15, 1),
        ((0, 0, 1.38), (0.4, 0.4, 0.4), SKIN, None, 0),             # head
        ((-0.02, 0, 1.56), (0.44, 0.44, 0.08), HAIR, None, 0),      # hair
        ((-0.12, 0, 1.45), (0.2, 0.44, 0.2), HAIR, None, 0),
        ((0.201, 0.09, 1.4), (0.01, 0.07, 0.06), DARK, None, 0),    # eyes
        ((0.201, -0.09, 1.4), (0.01, 0.07, 0.06), DARK, None, 0),
    ],
    "robot": [
        ((0, 0.13, 0.13), (0.16, 0.14, 0.26), DARK, 0.26, 1),       # legs
        ((0, -0.13, 0.13), (0.16, 0.14, 0.26), DARK, 0.26, -1),
        ((0, 0, 0.7), (0.56, 0.62, 0.9), "main", None, 0),          # body
        ((0, 0, 1.17), (0.46, 0.52, 0.06), "main", None, 0),        # rounded top
        ((0, 0, 0.98), (0.6, 0.66, 0.1), DARK, None, 0),            # goggle strap
        ((0.29, 0, 0.98), (0.06, 0.32, 0.28), METAL, None, 0),      # goggle
        ((0.315, 0, 0.98), (0.02, 0.22, 0.2), LENS, None, 0),       # lens
        ((0.328, 0, 0.98), (0.01, 0.09, 0.09), DARK, None, 0),      # pupil
        ((0.282, 0, 0.55), (0.02, 0.3, 0.04), DARK, None, 0),       # mouth
        ((0, 0.36, 0.72), (0.1, 0.08, 0.38), METAL, 0.9, -1),       # arms
        ((0, -0.36, 0.72), (0.1, 0.08, 0.38), METAL, 0.9, 1),
        ((0, 0, 1.33), (0.04, 0.04, 0.26), METAL, None, 0),         # antenna
        ((0, 0, 1.5), (0.09, 0.09, 0.09), (255, 120, 70), None, 0),
    ],
    # a cow: legs move in diagonal pairs like a real walk (front left with back right)
    "cow": [
        ((0.42, 0.2, 0.37), (0.17, 0.17, 0.74), "main", 0.74, 1),     # legs
        ((0.42, -0.2, 0.37), (0.17, 0.17, 0.74), "main", 0.74, -1),
        ((-0.42, 0.2, 0.37), (0.17, 0.17, 0.74), "main", 0.74, -1),
        ((-0.42, -0.2, 0.37), (0.17, 0.17, 0.74), "main", 0.74, 1),
        ((0.42, 0.2, 0.03), (0.18, 0.18, 0.06), (40, 34, 30), 0.74, 1),     # hooves
        ((0.42, -0.2, 0.03), (0.18, 0.18, 0.06), (40, 34, 30), 0.74, -1),
        ((-0.42, 0.2, 0.03), (0.18, 0.18, 0.06), (40, 34, 30), 0.74, -1),
        ((-0.42, -0.2, 0.03), (0.18, 0.18, 0.06), (40, 34, 30), 0.74, 1),
        ((0, 0, 1.06), (1.25, 0.66, 0.62), "main", None, 0),          # body
        ((0.15, 0.333, 1.12), (0.42, 0.01, 0.34), (34, 30, 28), None, 0),   # patches
        ((-0.35, -0.333, 1.0), (0.38, 0.01, 0.3), (34, 30, 28), None, 0),
        ((-0.2, 0.0, 1.373), (0.5, 0.4, 0.01), (34, 30, 28), None, 0),
        ((0.25, 0, 0.73), (0.32, 0.3, 0.06), (232, 160, 160), None, 0),     # udder
        ((0.8, 0, 1.28), (0.38, 0.46, 0.44), "main", None, 0),        # head
        ((1.0, 0, 1.17), (0.06, 0.38, 0.22), (232, 160, 160), None, 0),     # muzzle
        ((0.995, 0.11, 1.38), (0.01, 0.07, 0.07), (20, 18, 16), None, 0),   # eyes
        ((0.995, -0.11, 1.38), (0.01, 0.07, 0.07), (20, 18, 16), None, 0),
        ((0.85, 0.25, 1.52), (0.06, 0.12, 0.06), (230, 220, 190), None, 0), # horns
        ((0.85, -0.25, 1.52), (0.06, 0.12, 0.06), (230, 220, 190), None, 0),
        ((0.75, 0.0, 1.505), (0.24, 0.3, 0.01), (34, 30, 28), None, 0),      # dark crown
        ((-0.64, 0, 1.0), (0.05, 0.06, 0.5), "main", None, 0),        # tail
    ],
}


ANIMALS = ("cow",)
_MODEL_ARRAYS = {}
_SIGNS = np.array([[1, 1, 1], [1, 1, -1], [1, -1, 1], [1, -1, -1], [-1, 1, 1], [-1, 1, -1], [-1, -1, 1], [-1, -1, -1]],
                  dtype=np.float64)
# the 6 faces of a box as corner indices (two triangles each) and their outward normals
_QUADS = np.array([(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)])
_FACE_TRIS = _QUADS[:, [0, 1, 2, 0, 2, 3]].reshape(-1)                         # 36 corner indices
_FACE_NORMALS = np.array([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)], dtype=np.float64)


def _model_arrays(style):
    """Per style: every part's 36 triangle corners and normals in the model frame, plus its swing."""
    if style not in _MODEL_ARRAYS:
        parts = MODELS[style]
        centres = np.array([p[0] for p in parts], dtype=np.float64)
        sizes = np.array([p[1] for p in parts], dtype=np.float64)
        corners = centres[:, None, :] + _SIGNS[None] * (sizes[:, None, :] / 2)       # [P, 8, 3]
        _MODEL_ARRAYS[style] = (
            corners[:, _FACE_TRIS],                                                    # [P, 36, 3]
            np.repeat(_FACE_NORMALS, 6, 0),                                            # [36, 3]
            [p[2] for p in parts],
            np.array([p[3] if p[3] is not None else 0.0 for p in parts]),
            np.array([p[4] if p[3] is not None else 0 for p in parts], dtype=np.float64))
    return _MODEL_ARRAYS[style]


_PART_COLORS = {}


def _part_colors(style, color, highlight):
    """[parts, 3] colours (0..1) of a model in a character colour, cached."""
    key = (style, color, highlight)
    if key not in _PART_COLORS:
        rgb = np.array([color if c == "main" else c for c in _model_arrays(style)[2]], dtype=np.float32)
        if highlight:
            rgb += (255 - rgb) * 0.45
        _PART_COLORS[key] = rgb / 255.0
    return _PART_COLORS[key]


def models_vertices(chars, style, colors, highlights):
    """World-format vertices (float32, flat) for several characters drawn as the same model, each
    turned to face its .facing with limbs swinging by its stride. One numpy pass for all of them."""
    pts, normals, cols, pivots, dirs = _model_arrays(style)
    C, P = len(chars), len(pts)
    facing = np.array([c.facing for c in chars])
    swing = np.array([math.sin(c.stride * 3.2) * 0.65 * c.walking for c in chars])
    pos = np.array([(c.x, c.y, c.z) for c in chars], dtype=np.float64)
    # limb swing: rotate about the horizontal axis through the pivot (u, w plane)
    a = swing[:, None] * dirs[None]                                                    # [C, P]
    ca, sa = np.cos(a)[..., None], np.sin(a)[..., None]
    u, v, w = pts[None, ..., 0], pts[None, ..., 1], pts[None, ..., 2] - pivots[None, :, None]
    u2, w2 = u * ca - w * sa, pivots[None, :, None] + u * sa + w * ca
    nu, nv, nw = normals[:, 0], normals[:, 1], normals[:, 2]
    nu2, nw2 = nu * ca - nw * sa, nu * sa + nw * ca
    # turn to face `facing`, then to GL axes (x, -y, z)
    cf, sf = np.cos(facing)[:, None, None], np.sin(facing)[:, None, None]
    wx = pos[:, 0, None, None] + u2 * cf + v * sf
    wy = pos[:, 1, None, None] + u2 * sf - v * cf
    nx, ny = nu2 * cf + nv * sf, nu2 * sf - nv * cf
    shape = (C, P, 36)
    out = np.empty(shape + (13,), dtype=np.float32)
    out[..., 0], out[..., 1], out[..., 2] = wx, -wy, pos[:, 2, None, None] + w2
    out[..., 3:6] = np.stack([_part_colors(style, tuple(colors[i]), bool(highlights[i])) for i in range(C)])[:, :, None, :]
    out[..., 6], out[..., 7], out[..., 8] = nx, -ny, np.broadcast_to(nw2, shape)
    out[..., 9:13] = (0.5, 0.5, 1.0, 0.0)
    return out.reshape(-1)


def model_vertices(char, style, color, highlight=False):
    return models_vertices([char], style, [color], [highlight])


class _Uniforms:
    """prog["name"].value = v / .write(b) on several programs at once. A program the compiler
    stripped the uniform from (the opaque build has no cut-away) skips it."""

    def __init__(self, *progs):
        self.progs = progs

    def __getitem__(self, name):
        members = [m for m in (p.get(name, None) for p in self.progs) if m is not None]
        return _Uniform(members)


class _Uniform:
    def __init__(self, members):
        object.__setattr__(self, "members", members)

    def __setattr__(self, attr, value):
        for m in self.members:
            setattr(m, attr, value)

    def write(self, data):
        for m in self.members:
            m.write(data)


class Renderer3D:
    def __init__(self, world, size):
        self.world = world
        self.ctx = moderngl.create_context()
        self.ctx.enable(moderngl.BLEND)
        self.samples = self.ctx.screen.samples if hasattr(self.ctx.screen, "samples") else 0
        self.world_prog = self.ctx.program(vertex_shader=WORLD_VS, fragment_shader=WORLD_FS)
        self.opaque_prog = self.ctx.program(
            vertex_shader=WORLD_VS, fragment_shader=WORLD_FS.replace("#version 330", "#version 330\n#define OPAQUE_ONLY", 1))
        self.world_uniforms = _Uniforms(self.world_prog, self.opaque_prog)
        self.flat_prog = self.ctx.program(vertex_shader=FLAT_VS, fragment_shader=FLAT_FS)
        self.overlay_prog = self.ctx.program(vertex_shader=OVERLAY_VS, fragment_shader=OVERLAY_FS)
        self.shadow_prog = self.ctx.program(vertex_shader=SHADOW_VS, fragment_shader=SHADOW_FS)
        self.sky_prog = self.ctx.program(vertex_shader=SKY_VS, fragment_shader=SKY_FS)
        self.cloud_prog = self.ctx.program(vertex_shader=CLOUD_VS,
                                           fragment_shader=CLOUD_FS.replace("CLOUD_TOP", f"{CLOUD_HEIGHT + CLOUD_THICK:.1f}"))
        cloud_data, _count = cloud_mesh()
        self.cloud_vbo = self.ctx.buffer(cloud_data.tobytes())
        self.cloud_vao = self.ctx.vertex_array(self.cloud_prog, [(self.cloud_vbo, "3f 3f", "in_pos", "in_normal")])
        self.cloud_shadow_vao = self.ctx.vertex_array(self.shadow_prog, [(self.cloud_vbo, "3f 3x4", "in_pos")])
        self.crack_prog = self.ctx.program(vertex_shader=CRACK_VS, fragment_shader=CRACK_FS)
        data, size = crack_atlas()
        self.crack_tex = self.ctx.texture(size, 4, data)
        self.crack_tex.filter = moderngl.LINEAR, moderngl.LINEAR
        self.shadow_tex = self.ctx.depth_texture((SHADOW_SIZE, SHADOW_SIZE))
        self.shadow_tex.compare_func = "<="
        self.shadow_tex.filter = moderngl.LINEAR, moderngl.LINEAR   # hardware 2x2 PCF on top of ours
        self.shadow_fbo = self.ctx.framebuffer(depth_attachment=self.shadow_tex)
        self.light_mvp = np.identity(4)
        self.refl_fbo = None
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
        self.time = 0.0                  # seconds, for the waves
        self.day_start = START_TIME      # time of day when the game started (F4 moves it on)
        self.time_of_day = START_TIME
        self.sky = sky_state(self.time_of_day)
        self.chunks = {}
        self._corner_keys = None
        world.dirty.clear()
        for cy in range(0, GRID_H, CHUNK):
            for cx in range(0, GRID_W, CHUNK):
                self.build_chunk(cx, cy)

    # --- world mesh ------------------------------------------------------------------

    def resize(self, size):
        self.size = size
        self.ctx.viewport = (0, 0, size[0], size[1])
        self.make_reflection_target()

    def make_reflection_target(self):
        """Third-resolution colour and depth target for the mirror image in the water."""
        if self.refl_fbo:
            for res in (self.refl_fbo, self.refl_tex, self.refl_depth):
                res.release()
        size = (max(1, self.size[0] // 3), max(1, self.size[1] // 3))
        self.refl_tex = self.ctx.texture(size, 3)
        self.refl_tex.filter = moderngl.LINEAR, moderngl.LINEAR
        self.refl_tex.repeat_x = self.refl_tex.repeat_y = False
        self.refl_depth = self.ctx.depth_renderbuffer(size)
        self.refl_fbo = self.ctx.framebuffer([self.refl_tex], self.refl_depth)

    def build_chunk(self, cx, cy):
        w = self.world
        x1, y1 = min(cx + CHUNK, GRID_W), min(cy + CHUNK, GRID_H)
        # the chunk's voxels with a one-cell border on every side: outside the world sideways
        # and above it is air, below it is solid (so no bottom faces at the floor of the world)
        V = np.zeros((y1 - cy + 2, x1 - cx + 2, MAX_HEIGHT + 2), dtype=np.uint8)
        gy0, gy1, gx0, gx1 = max(cy - 1, 0), min(y1 + 1, GRID_H), max(cx - 1, 0), min(x1 + 1, GRID_W)
        V[gy0 - (cy - 1):gy1 - (cy - 1), gx0 - (cx - 1):gx1 - (cx - 1), 1:-1] = w.voxels[gy0:gy1, gx0:gx1]
        solid = OPAQUE[V]            # opaque: everything but air, water and plants
        solid[:, :, 0] = True
        wet = V == WATER
        inner = solid[1:-1, 1:-1, 1:-1]

        corners_l, colors_l, normals_l, ao_l, mat_l = [], [], [], [], []
        for normal, corners in FACES:
            nx, ny, nz = normal
            neighbour = solid[1 + ny:solid.shape[0] - 1 + ny, 1 + nx:solid.shape[1] - 1 + nx,
                              1 + nz:solid.shape[2] - 1 + nz]
            yy, xx, zz = np.nonzero(inner & ~neighbour)
            if not len(yy):
                continue
            kinds = V[yy + 1, xx + 1, zz + 1]
            wx, wy, wz = xx + cx, yy + cy, zz
            # AO: for each corner, the cells next to it in the layer just outside the face
            py, px, pz = yy + 1 + ny, xx + 1 + nx, zz + 1 + nz
            quad_corners, quad_ao = [], []
            for c in corners:
                t = [2 * c[i] - 1 if normal[i] == 0 else 0 for i in range(3)]   # along the face
                axes = [i for i in range(3) if normal[i] == 0]
                a, b = axes
                ua = [0, 0, 0]
                ua[a] = t[a]
                ub = [0, 0, 0]
                ub[b] = t[b]
                s1 = solid[py + ua[1], px + ua[0], pz + ua[2]]
                s2 = solid[py + ub[1], px + ub[0], pz + ub[2]]
                cc = solid[py + ua[1] + ub[1], px + ua[0] + ub[0], pz + ua[2] + ub[2]]
                quad_ao.append(corner_ao(s1, s2, cc))
                quad_corners.append(np.stack([(wx + c[0]).astype(np.float32), -(wy + c[1]).astype(np.float32),
                                              (wz + c[2]).astype(np.float32)], 1))
            corners_l.append(np.stack(quad_corners, 1))
            ao_l.append(np.stack(quad_ao, 1))
            colors_l.append(COLOR_TABLE[kinds] + jitter(wx * 7 + wz * 3, wy + wz * 5)[:, None] * 0.5)
            mat_l.append(kinds.astype(np.float32))
            normals_l.append(np.broadcast_to(np.array((nx, -ny, nz), dtype=np.float32), (len(yy), 3)))

        # water: faces of water cells that touch air (mostly the surface), the top lowered a
        # little so the shore stands out of it
        wq_corners, wq_normals = [], []
        inner_wet = wet[1:-1, 1:-1, 1:-1]
        air = (V == AIR)
        air[:, :, 0] = False
        for normal, corners in FACES:
            nx, ny, nz = normal
            neighbour_air = air[1 + ny:air.shape[0] - 1 + ny, 1 + nx:air.shape[1] - 1 + nx, 1 + nz:air.shape[2] - 1 + nz]
            yy, xx, zz = np.nonzero(inner_wet & neighbour_air)
            if not len(yy):
                continue
            wx, wy, wz = xx + cx, yy + cy, zz
            quad = []
            for c in corners:
                top = 0.88 if c[2] == 1 else 0.0
                quad.append(np.stack([(wx + c[0]).astype(np.float32), -(wy + c[1]).astype(np.float32),
                                      (wz + top).astype(np.float32)], 1))
            wq_corners.append(np.stack(quad, 1))
            wq_normals.append(np.broadcast_to(np.array((nx, -ny, nz), dtype=np.float32), (len(yy), 3)))

        old = self.chunks.pop((cx, cy), None)
        if old:
            for res in sorted((r for r in old if r is not None), key=lambda r: not isinstance(r, moderngl.VertexArray)):
                res.release()
        resources = [None] * 7
        if corners_l:
            verts, idx = quads_to_buffers(np.concatenate(corners_l), np.concatenate(colors_l).astype(np.float32),
                                          np.concatenate(normals_l), np.concatenate(ao_l), np.concatenate(mat_l))
            vbo, ibo = self.ctx.buffer(verts), self.ctx.buffer(idx)
            resources[0] = self.ctx.vertex_array(
                self.world_prog, [(vbo, VERTEX_FORMAT, *VERTEX_NAMES)], ibo)
            resources[1] = self.ctx.vertex_array(self.shadow_prog, [(vbo, POS_ONLY, "in_pos")], ibo)
            resources[2], resources[3] = vbo, ibo
        if wq_corners:
            corners = np.concatenate(wq_corners)
            n = len(corners)
            colors = np.broadcast_to(COLOR_TABLE[WATER], (n, 3)).astype(np.float32)
            verts, idx = quads_to_buffers(corners, colors, np.concatenate(wq_normals), np.ones((n, 4), np.float32),
                                          np.full(n, WATER, np.float32))
            wvbo, wibo = self.ctx.buffer(verts), self.ctx.buffer(idx)
            resources[4] = self.ctx.vertex_array(
                self.world_prog, [(wvbo, VERTEX_FORMAT, *VERTEX_NAMES)], wibo)
            resources[5], resources[6] = wvbo, wibo
        # cut-outs: plants, glass and doors, drawn without shadows where their pattern has holes
        cut_corners, cut_normals, cut_kinds = [], [], []
        # glass: the faces of glass cells next to anything that is not opaque and not glass
        glass = V == GLASS
        inner_glass = glass[1:-1, 1:-1, 1:-1]
        for normal, corners in FACES:
            nx, ny, nz = normal
            sl = (slice(1 + ny, V.shape[0] - 1 + ny), slice(1 + nx, V.shape[1] - 1 + nx), slice(1 + nz, V.shape[2] - 1 + nz))
            yy, xx, zz = np.nonzero(inner_glass & ~solid[sl] & ~glass[sl])
            if not len(yy):
                continue
            wx, wy, wz = xx + cx, yy + cy, zz
            cut_corners.append(np.stack([np.stack([(wx + c[0]).astype(np.float32), -(wy + c[1]).astype(np.float32),
                                                   (wz + c[2]).astype(np.float32)], 1) for c in corners], 1))
            cut_normals.append(np.broadcast_to(np.array((nx, -ny, nz), dtype=np.float32), (len(yy), 3)))
            cut_kinds.append(np.full(len(yy), GLASS))
        # doors: a thin panel across the doorway, lined up with the wall it stands in
        for y, x, z in zip(*np.nonzero(V[1:-1, 1:-1, 1:-1] == DOOR)):
            along_x = solid[y + 1, x, z + 1] or solid[y + 1, x + 2, z + 1]   # wall to its west or east
            t = 0.09
            x0, y0 = x + cx, y + cy
            lo = (x0, y0 + 0.5 - t, z) if along_x else (x0 + 0.5 - t, y0, z)
            hi = (x0 + 1, y0 + 0.5 + t, z + 1) if along_x else (x0 + 0.5 + t, y0 + 1, z + 1)
            for normal, corners in FACES:
                q = [(lo[0] + c[0] * (hi[0] - lo[0]), -(lo[1] + c[1] * (hi[1] - lo[1])), lo[2] + c[2] * (hi[2] - lo[2]))
                     for c in corners]
                cut_corners.append(np.array([q], dtype=np.float32))
                cut_normals.append(np.array([(normal[0], -normal[1], normal[2])], dtype=np.float32))
                cut_kinds.append(np.array([DOOR]))
        # plants: two crossed quads in the cell, see-through where the leaves are not
        yy, xx, zz = np.nonzero(np.isin(V[1:-1, 1:-1, 1:-1], PLANTS))
        if len(yy):
            kinds = V[yy + 1, xx + 1, zz + 1]
            X, Y, Z = (xx + cx).astype(np.float32), -(yy + cy).astype(np.float32), zz.astype(np.float32)
            hgt = 0.9
            q1 = np.stack([np.stack([X + 0.1, Y - 0.1, Z], 1), np.stack([X + 0.9, Y - 0.9, Z], 1),
                           np.stack([X + 0.9, Y - 0.9, Z + hgt], 1), np.stack([X + 0.1, Y - 0.1, Z + hgt], 1)], 1)
            q2 = np.stack([np.stack([X + 0.9, Y - 0.1, Z], 1), np.stack([X + 0.1, Y - 0.9, Z], 1),
                           np.stack([X + 0.1, Y - 0.9, Z + hgt], 1), np.stack([X + 0.9, Y - 0.1, Z + hgt], 1)], 1)
            cut_corners += [q1, q2]
            cut_normals += [np.broadcast_to(np.array([0, 0, 1], dtype=np.float32), (2 * len(yy), 3))]
            cut_kinds += [kinds, kinds]
        if cut_corners:
            corners = np.concatenate(cut_corners).astype(np.float32)
            kk = np.concatenate(cut_kinds).astype(np.int64)
            n = len(corners)
            verts, idx = quads_to_buffers(corners, COLOR_TABLE[kk], np.concatenate(cut_normals).astype(np.float32),
                                          np.ones((n, 4), np.float32), kk.astype(np.float32))
            pvbo, pibo = self.ctx.buffer(verts), self.ctx.buffer(idx)
            resources += [self.ctx.vertex_array(self.world_prog, [(pvbo, VERTEX_FORMAT, *VERTEX_NAMES)], pibo),
                          pvbo, pibo]
        else:
            resources += [None, None, None]
        resources.append(self.ctx.vertex_array(self.opaque_prog, [(resources[2], VERTEX_FORMAT, *VERTEX_NAMES)],
                                               resources[3]) if resources[2] else None)
        self.chunks[(cx, cy)] = tuple(resources)

    def visible_chunks(self, matrix, near=None, within=None):
        """Chunks whose box is at least partly inside the view of `matrix` (clip-space test on
        all chunks at once: a chunk is skipped when its 8 corners all lie beyond the same side),
        optionally only those within `within` blocks of `near` (world x, y)."""
        keys = list(self.chunks)
        if self._corner_keys != keys:
            self._corner_keys = keys
            boxes = []
            for cx, cy in keys:
                x1, y1 = min(cx + CHUNK, GRID_W), min(cy + CHUNK, GRID_H)
                boxes.append([[x, -y, z, 1.0] for x in (cx, x1) for y in (cy, y1) for z in (0, MAX_HEIGHT)])
            self._corners = np.array(boxes)                      # [chunks, 8, 4]
            self._centres = np.array([(cx + CHUNK / 2, cy + CHUNK / 2) for cx, cy in keys])
        clip = self._corners @ matrix.T                           # [chunks, 8, 4]
        x, y, z, w = clip[..., 0], clip[..., 1], clip[..., 2], clip[..., 3]
        out = ((x > w).all(1) | (x < -w).all(1) | (y > w).all(1) | (y < -w).all(1)
               | (z > w).all(1) | (w <= 0).all(1))
        if near is not None:
            out |= np.hypot(self._centres[:, 0] - near[0], self._centres[:, 1] - near[1]) > within + CHUNK
        return [self.chunks[k] for k, o in zip(keys, out) if not o]

    def chunks_front_to_back(self, matrix):
        """Visible chunks, nearest first (so the depth test throws away what is behind them before
        it is shaded), each with whether it lies clear of the player's cut-away and tunnel."""
        visible = self.visible_chunks(matrix)
        ex, ey = self.eye[0], -self.eye[1]
        fx, fy = self.focus[0], -self.focus[1]
        reach = max(self.CUT_RADIUS, self.TUNNEL) + 1.0
        out = []
        for (cx, cy), res in self._keyed(visible):
            x1, y1 = min(cx + CHUNK, GRID_W), min(cy + CHUNK, GRID_H)
            dx, dy = max(cx - fx, 0.0, fx - x1), max(cy - fy, 0.0, fy - y1)
            far = dx * dx + dy * dy > reach * reach
            out.append(((cx + CHUNK / 2 - ex) ** 2 + (cy + CHUNK / 2 - ey) ** 2, far, res))
        out.sort(key=lambda t: t[0])
        return [(far, res) for _, far, res in out]

    def _keyed(self, resources):
        index = {id(res): key for key, res in self.chunks.items()}
        return [(index[id(res)], res) for res in resources]

    def sync_world(self):
        """Rebuild the chunks touched by world edits since the last frame."""
        if not self.world.dirty:
            return
        changed, self.world.dirty = self.world.dirty, set()
        dirty = set()
        for x, y in changed:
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

    _model_cache = {}

    def set_camera(self, x, y, z):
        target = np.array([x, -y, z], dtype=np.float64)
        self.sky = sky_state(self.time_of_day)
        cp = math.cos(self.pitch)
        d = np.array([math.cos(self.yaw) * cp, -math.sin(self.yaw) * cp, math.sin(self.pitch)])
        eye = target + d * self.camera_clear(x, y, z, d)
        view = look_at(eye, target, np.array([0.0, 0.0, 1.0]))
        sw, sh = self.size
        proj = perspective(FOV, sw / max(1, sh), 0.3, 900.0)
        self.view, self.proj = view, proj
        self.mvp = proj @ view
        self.eye = eye
        self.focus = target
        self.cut = self.cut_for(x, y, z)
        # shadows matter most near the player; cover roughly what fills the screen around them
        self.set_light(target, self.distance * math.tan(FOV / 2) * 2.2 * sw / max(1, sh) + 10)

    def set_light(self, target, view_half):
        """Orthographic sun camera around the player, big enough for what is on screen,
        snapped to whole shadow-map texels so shadows do not shimmer as the player moves."""
        half = max(40.0, min(170.0, view_half * 1.15))
        up = np.array([0.0, 0.0, 1.0])
        light = self.sky["light_dir"]
        side = np.cross(light, up)
        side /= np.linalg.norm(side)
        upv = np.cross(side, light)
        texel = 2 * half / SHADOW_SIZE
        snapped = target - side * (np.dot(target, side) % texel) - upv * (np.dot(target, upv) % texel)
        eye = snapped + light * 200.0
        view = look_at(eye, snapped, up)
        self.light_mvp = ortho(half, half, 50.0, 400.0) @ view

    CUT_RADIUS = 10.0   # blocks around the player where a roof over them is cut away
    TUNNEL = 6.0        # blocks around the player where occluders are seen through

    def cut_for(self, x, y, z):
        """The cut-away for a player whose head-height point is (x, y, z) (world): the height from
        which a roof over them is not drawn, or 1000 when nothing is above their head."""
        w = self.world
        tx, ty, floor_z = math.floor(x), math.floor(y), math.floor(z - 1.0 + 1e-6)
        if not w.inside(tx, ty):
            return 1000.0
        above = w.voxels[ty, tx, min(MAX_HEIGHT, floor_z + 2):]
        return float(floor_z + 3) if OPAQUE[above].any() else 1000.0

    def cut_away(self, x, y, z, eye=None, focus=None):
        """Is cell (x, y, z) (world) hidden by the cut-away, so that the camera and the mouse
        should pass through it?"""
        fx, fy = self.focus[0], -self.focus[1]
        d2 = (x + 0.5 - fx) ** 2 + (y + 0.5 - fy) ** 2
        if d2 < self.CUT_RADIUS ** 2 and z + 1 > self.cut + 0.01:
            return True
        if d2 < self.TUNNEL ** 2 and z + 1 > self.focus[2] - 0.95:
            e = np.array(self.eye if eye is None else eye)
            f = np.array(self.focus if focus is None else focus)
            c = np.array([x + 0.5, -(y + 0.5), z + 0.5])
            seg = f - e
            t = float(np.dot(c - e, seg) / max(1e-9, np.dot(seg, seg)))
            if 0.0 < t < 0.97 and np.linalg.norm(e + seg * t - c) < 1.1:
                return True
        return False

    def camera_clear(self, x, y, z, d):
        """How far back the camera can go towards its distance before it would end up inside a
        block (stepping out from the player along the view direction)."""
        w = self.world
        cut = self.cut_for(x, y, z)
        dist, step = 0.0, 0.25
        while dist + step <= self.distance:
            px, py, pz = x + d[0] * (dist + step), y - d[1] * (dist + step), z + d[2] * (dist + step)
            if pz < MAX_HEIGHT and w.blocking(math.floor(px), math.floor(py), math.floor(pz)) and pz >= 0:
                # near the player, walls and roofs are cut away rather than pulling the camera in
                near = (px - x) ** 2 + (py - y) ** 2
                if near < self.TUNNEL ** 2 or (near < self.CUT_RADIUS ** 2 and math.floor(pz) + 1 > cut + 0.01):
                    dist += step
                    continue
                return max(1.5, dist - 0.3)
            dist += step
        return self.distance

    def to_screen(self, x, y, z):
        """World point -> window pixel (x, y), or None when it is behind the camera."""
        clip = self.mvp @ np.array([x, -y, z, 1.0])
        if clip[3] <= 0.05:
            return None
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

    def pick_block(self, mx, my, max_dist=300.0, include_water=False):
        """The block the mouse points at: walk the ray voxel by voxel (3D DDA) to the first
        non-air block. Returns ((x, y, z), (nx, ny, nz)) with the normal of the face the ray
        came in through, or None."""
        o, d = self.mouse_ray(mx, my)
        w = self.world
        # start where the ray comes down into the world's height range
        t = 0.0
        if o[2] > MAX_HEIGHT and d[2] < 0:
            t = (MAX_HEIGHT - 1e-6 - o[2]) / d[2]
        p = o + d * t
        cell = [math.floor(p[0]), math.floor(p[1]), math.floor(p[2])]
        step = [1 if d[i] > 0 else -1 for i in range(3)]
        t_next, t_delta = [], []
        for i in range(3):
            if d[i]:
                boundary = cell[i] + (1 if step[i] > 0 else 0)
                t_next.append(t + (boundary - p[i]) / d[i])
                t_delta.append(abs(1 / d[i]))
            else:
                t_next.append(math.inf)
                t_delta.append(math.inf)
        normal = (0, 0, 1)
        while t < max_dist:
            x, y, z = cell
            if z < 0 or (z >= MAX_HEIGHT and d[2] > 0):
                return None
            if w.inside(x, y) and 0 <= z < MAX_HEIGHT and w.voxels[y, x, z] != AIR and \
                    (include_water or w.voxels[y, x, z] != WATER) and not self.cut_away(x, y, z):
                return (x, y, z), normal
            axis = min(range(3), key=lambda i: t_next[i])
            t = t_next[axis]
            t_next[axis] += t_delta[axis]
            cell[axis] += step[axis]
            normal = tuple(-step[axis] if i == axis else 0 for i in range(3))
        return None

    def pick_column(self, mx, my):
        """(x, y) of the column whose block the mouse points at, or None."""
        hit = self.pick_block(mx, my)
        return (hit[0][0], hit[0][1]) if hit else None

    def screen_box(self, char):
        """Screen rectangle (x0, y0, x1, y1) around a character's box, or None if any of it
        is behind the camera."""
        h = CHAR_SIZE / 2
        pts = [self.to_screen(char.x + dx, char.y + dy, char.z + dz)
               for dx in (-h, h) for dy in (-h, h) for dz in (0, CHAR_HEIGHT)]
        if None in pts:
            return None
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        return min(xs), min(ys), max(xs), max(ys)

    # --- drawing ---------------------------------------------------------------------

    def hover_face(self, x, y, z, normal, color):
        """(face, edges) vertex lists for one face of block (x, y, z), lifted a hair off it
        along its normal: the face as two triangles and its outline as four lines."""
        corners = dict(FACES)[tuple(normal)]
        e = 0.012
        c = [v / 255 for v in color]
        nx, ny, nz = normal
        pts = [(x + cx + nx * e, -(y + cy + ny * e), z + cz + nz * e) for cx, cy, cz in corners]
        face = []
        for i in (0, 1, 2, 0, 2, 3):
            face.extend(pts[i])
            face.extend(c)
        edges = []
        for i in range(4):
            for j in (i, (i + 1) % 4):
                edges.extend(pts[j])
                edges.extend(c)
        return face, edges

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
                out.extend((0.5, 0.5, 1.0, 0.0))
        return out

    def draw_sky(self, inv_vp, eye):
        sky, sp = self.sky, self.sky_prog
        sp["inv_vp"].write(inv_vp.T.astype(np.float32).tobytes())
        sp["eye"].value = tuple(eye)
        sp["zenith"].value = sky["zenith"]
        sp["horizon"].value = sky["horizon"]
        sp["sun_dir"].value = tuple(sky["sun"])
        sp["moon_dir"].value = tuple(sky["moon"])
        sp["stars"].value = sky["stars"]
        sp["angle"].value = sky["angle"]
        self.sky_vao.render(moderngl.TRIANGLE_STRIP)

    def cloud_offsets(self):
        """Where to draw the repeating cloud tile so it covers the area around the player,
        drifting with the wind."""
        size = CLOUD_TILE * CLOUD_CELL
        drift = (self.time * WIND) % size
        fx, fy = self.focus[0], -self.focus[1]          # world x, y of the player
        base_x = math.floor((fx - drift) / size) * size + drift
        base_y = math.floor(fy / size) * size
        return [(base_x + i * size, -(base_y + j * size), 0.0) for i in (-1, 0) for j in (-1, 0)] + \
               [(base_x + i * size, -(base_y + j * size), 0.0) for i in (1,) for j in (-1, 0)] + \
               [(base_x + i * size, -(base_y + j * size), 0.0) for i in (-1, 0, 1) for j in (1,)]

    def frame(self, characters, show_grid, canvas, hover=None, drops=(), mining=None):
        """characters: [(character, (r, g, b), highlight)]; hover: (x, y, z, normal, color, alpha)
        of the block face under the mouse, or None. Draws world, characters, hover and UI."""
        self.sync_world()
        ctx = self.ctx
        mvp = self.mvp.T.astype(np.float32).tobytes()  # column-major for GL
        light_mvp = self.light_mvp.T.astype(np.float32).tobytes()

        verts = []
        # a character that has not moved keeps last frame's mesh; the rest are built per style in one go
        # people (not animals) come first in the buffer: only they get silhouettes behind terrain
        characters = sorted(characters, key=lambda c: (c[3] if len(c) > 3 else "human") in ANIMALS)
        people = sum(1 for c in characters if (c[3] if len(c) > 3 else "human") not in ANIMALS)
        by_style, cache, fresh = {}, self._model_cache, {}
        for char, color, highlight, *style in characters:
            style = style[0] if style else "human"
            key = (char.x, char.y, char.z, char.facing, char.stride, char.walking, color, highlight, style)
            hit = cache.get(id(char))
            if hit is not None and hit[0] == key:
                fresh[id(char)] = hit
            else:
                by_style.setdefault(style, []).append((char, color, highlight, key))
        for style, group in by_style.items():
            chars, colors, lits, keys = zip(*group)
            built = models_vertices(chars, style, colors, lits).reshape(len(chars), -1)
            for char, key, mesh in zip(chars, keys, built):
                fresh[id(char)] = (key, mesh)
        self._model_cache = fresh
        meshes = [fresh[id(c[0])][1] for c in characters]
        verts = meshes[:]
        people_verts = sum(len(m) for m in meshes[:people]) // 13
        for i, item in enumerate(drops):   # blocks on the ground: small cubes that bob
            bob = 0.08 + 0.05 * math.sin(self.time * 3.0 + i * 1.7)
            verts.append(np.array(self.box(item.x, item.y, item.z + bob, ITEM_SIZE, ITEM_SIZE, COLORS[item.kind]),
                                  dtype=np.float32))
        char_vbo = ctx.buffer(np.concatenate(verts).tobytes()) if verts else None

        # 1. shadow map: the depth of everything as the sun sees it
        self.shadow_fbo.use()
        self.shadow_fbo.clear(depth=1.0)
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.BLEND)
        self.shadow_prog["light_mvp"].write(light_mvp)
        self.shadow_prog["offset"].value = (0.0, 0.0, 0.0)
        for res in self.visible_chunks(self.light_mvp):
            if res[1]:
                res[1].render()
        offsets = self.cloud_offsets()
        for off in offsets:                 # clouds cast drifting shadows
            self.shadow_prog["offset"].value = off
            self.cloud_shadow_vao.render()
        self.shadow_prog["offset"].value = (0.0, 0.0, 0.0)
        if char_vbo:
            sv = ctx.vertex_array(self.shadow_prog, [(char_vbo, POS_ONLY, "in_pos")])
            sv.render()
            sv.release()

        sky = self.sky
        prog = self.world_uniforms
        on_screen = self.chunks_front_to_back(self.mvp)
        prog["light_mvp"].write(light_mvp)
        prog["sun"].value = tuple(sky["light_dir"])
        prog["sun_color"].value = sky["sun_color"]
        prog["sky_up"].value = sky["sky_up"]
        prog["sky_down"].value = sky["sky_down"]
        prog["focus"].value = tuple(self.focus)
        prog["sky_horizon"].value = sky["horizon"]
        prog["fog_start"].value = FOG_START
        prog["fog_end"].value = FOG_END
        prog["water"].value = 0.0
        prog["time"].value = self.time
        prog["sea_level"].value = float(SEA_LEVEL)
        prog["cut_z"].value, prog["cut_radius"].value, prog["tunnel"].value = 1000.0, 0.0, 0.0   # off in the mirror
        prog["grid"].value = 0.0
        self.shadow_tex.use(1)
        prog["shadow_map"].value = 1

        # 2. the mirror image for the water: the world above the surface, flipped about it
        # (only when there is water on screen: otherwise nothing would show it)
        if self.refl_fbo is None:
            self.make_reflection_target()
        any_water = any(res[4] for _, res in on_screen)
        surface = SEA_LEVEL - 0.12
        mirror = np.identity(4)
        mirror[2, 2], mirror[2, 3] = -1.0, 2 * surface
        mvp_r = self.mvp @ mirror
        eye_r = (self.eye[0], self.eye[1], 2 * surface - self.eye[2])
        if any_water:
            self.refl_fbo.use()
            self.refl_fbo.clear(*sky["horizon"], depth=1.0)
            ctx.disable(moderngl.DEPTH_TEST)
            ctx.disable(moderngl.BLEND)
            self.draw_sky(np.linalg.inv(mvp_r), eye_r)
            ctx.enable(moderngl.DEPTH_TEST)
            prog["mvp"].write(mvp_r.T.astype(np.float32).tobytes())
            prog["eye"].value = eye_r
            prog["clip_z"].value = surface
            prog["detail_dist"].value = 0.0
            ctx.enable(moderngl.CULL_FACE)
            ctx.front_face = "ccw"          # the mirror turns every face around
            for res in self.visible_chunks(mvp_r, near=(self.focus[0], -self.focus[1]), within=100.0):
                if res[0]:
                    res[0].render()
            ctx.front_face = "cw"
            ctx.disable(moderngl.CULL_FACE)
        prog["clip_z"].value = -1000.0
        prog["detail_dist"].value = 70.0
        prog["cut_z"].value, prog["cut_radius"].value, prog["tunnel"].value = self.cut, self.CUT_RADIUS, self.TUNNEL

        # 3. the screen: sky, then world and characters lit by sun and sky
        ctx.screen.use()
        ctx.viewport = (0, 0, self.size[0], self.size[1])
        ctx.clear(*sky["horizon"], depth=1.0)
        ctx.disable(moderngl.DEPTH_TEST)
        self.draw_sky(np.linalg.inv(self.mvp), tuple(self.eye))
        ctx.enable(moderngl.DEPTH_TEST)
        prog["mvp"].write(mvp)
        self.refl_tex.use(3)
        prog["reflection"].value = 3
        prog["screen"].value = (float(self.size[0]), float(self.size[1]))
        prog["eye"].value = tuple(self.eye)
        prog["grid"].value = 1.0 if show_grid else 0.0
        # solid terrain nearest first, with the backs of faces culled; chunks clear of the player
        # use the build without discards, so hidden fragments are rejected before they are shaded
        ctx.enable(moderngl.CULL_FACE)
        ctx.front_face = "cw"
        for far, res in on_screen:
            vao = res[10] if far else res[0]
            if vao:
                vao.render()
        ctx.disable(moderngl.CULL_FACE)
        for _, res in on_screen:           # plants, glass and doors: both sides
            if res[7]:
                res[7].render()

        if char_vbo:
            vbo = char_vbo
            # silhouettes where a character is hidden behind terrain: drawn before the characters,
            # against the terrain's depth only and without writing depth, so a character's own
            # parts never show through each other
            sil = ctx.vertex_array(self.flat_prog, [(vbo, POS_COLOR, "in_pos", "in_color")])
            ctx.enable(moderngl.BLEND)
            ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
            ctx.depth_func = ">"
            ctx.screen.depth_mask = False
            self.flat_prog["mvp"].write(mvp)
            self.flat_prog["alpha"].value = 0.35
            if people_verts:
                sil.render(vertices=people_verts)
            ctx.depth_func = "<"
            ctx.screen.depth_mask = True
            sil.release()
            ctx.disable(moderngl.BLEND)
            prog["grid"].value = 0.0
            vao = ctx.vertex_array(self.world_prog, [(vbo, VERTEX_FORMAT, *VERTEX_NAMES)])
            vao.render()
            vao.release()
            vbo.release()

        # clouds: soft white blocks drifting overhead
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        ctx.screen.depth_mask = False
        cp = self.cloud_prog
        cp["mvp"].write(mvp)
        cp["focus"].value = tuple(self.focus)
        cp["eye"].value = tuple(self.eye)
        cp["sky_horizon"].value = sky["horizon"]
        cp["light"].value = 0.12 + 0.88 * sky["day"]
        for off in offsets:
            cp["offset"].value = off
            self.cloud_vao.render()
        ctx.screen.depth_mask = True

        # water last: see-through, so what is under it was drawn first; no depth writes so
        # overlapping water does not hide itself
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        ctx.screen.depth_mask = False
        prog["water"].value = 1.0
        prog["grid"].value = 0.0
        for _, res in on_screen:
            if res[4]:
                res[4].render()
        prog["water"].value = 0.0
        ctx.screen.depth_mask = True

        if mining and mining[3] > 0:
            # the block being broken cracks up stage by stage, and darkens a little
            mx_, my_, mz_, frac = mining
            e = 0.013
            verts = []
            for normal, corners in FACES:
                nx, ny, nz = normal
                pts = [(mx_ + cx + nx * e, -(my_ + cy + ny * e), mz_ + cz + nz * e) for cx, cy, cz in corners]
                uvs = [(0, 1), (1, 1), (1, 0), (0, 0)]
                for i in (0, 1, 2, 0, 2, 3):
                    verts.extend(pts[i])
                    verts.extend(uvs[i])
            vbo = ctx.buffer(np.array(verts, dtype=np.float32).tobytes())
            vao = ctx.vertex_array(self.crack_prog, [(vbo, "3f 2f", "in_pos", "in_uv")])
            ctx.enable(moderngl.DEPTH_TEST)
            ctx.enable(moderngl.BLEND)
            ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
            ctx.depth_func = "<="
            ctx.screen.depth_mask = False
            self.crack_prog["mvp"].write(mvp)
            self.crack_prog["stage"].value = float(min(CRACK_STAGES - 1, int(frac * CRACK_STAGES)))
            self.crack_prog["stages"].value = float(CRACK_STAGES)
            self.crack_prog["shade"].value = 0.05 + 0.2 * frac
            self.crack_tex.use(2)
            self.crack_prog["cracks"].value = 2
            vao.render()
            vao.release()
            vbo.release()
            ctx.screen.depth_mask = True
            ctx.depth_func = "<"

        if hover:
            # the face under the mouse lights up: a tint over it, plus its outline
            hx, hy, hz, normal, color, alpha = hover
            faces, edges = self.hover_face(hx, hy, hz, normal, color)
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
        fresh = self.overlay_tex is None or self.overlay_tex.size != size
        if fresh:
            if self.overlay_tex:
                self.overlay_tex.release()
            self.overlay_tex = ctx.texture(size, 4)
            self.overlay_tex.filter = moderngl.NEAREST, moderngl.NEAREST
            # the surface's own byte order (BGRA on Windows), so no conversion per frame:
            # output channel R/G/B/A <- the byte (texture component) that holds it
            byte = {0xFF << (8 * i): "RGBA"[i] for i in range(4)}
            self.overlay_tex.swizzle = "".join(byte[m] for m in surf.get_masks())
        # upload only the part of the canvas that changed since the last frame (the chat, labels and
        # item bar are a small part of the screen), and draw the overlay only where there is UI
        changed = surf.get_rect() if fresh else canvas.changed()
        if changed is not None:
            pitch = surf.get_pitch()
            rows = np.frombuffer(surf.get_buffer(), dtype=np.uint8).reshape(size[1], pitch)
            part = rows[changed.top:changed.bottom, changed.left * 4:changed.right * 4]
            self.overlay_tex.write(np.ascontiguousarray(part), viewport=(changed.x, changed.y, changed.w, changed.h))
            del rows, part   # they hold a lock on the canvas, which the next frame draws on
        if canvas.drawn is not None:
            d = canvas.drawn
            ctx.scissor = (d.x, size[1] - d.bottom, d.w, d.h)     # GL counts rows from the bottom
            self.overlay_tex.use(0)
            self.overlay_prog["tex"].value = 0
            self.overlay_vao.render(moderngl.TRIANGLE_STRIP)
            ctx.scissor = None

"""GLSL 330 core shaders for the PRISM real-time GPU compositor.

Coordinate convention:
- Vertex shader emits ``v_uv`` in bottom-left OpenGL space ``[0, 1]``.
- Uploaded webcam, blur, object mask, and HUD textures come from top-down
  NumPy arrays (row 0 = top -> GL ``t = 0.0``). Converting ``v_uv`` to top-left
  preview space ``puv = vec2(v_uv.x, 1.0 - v_uv.y)`` therefore maps directly to
  GL texture UV with no extra vertical flip.
"""

from __future__ import annotations

FULLSCREEN_VERTEX_SHADER = """
#version 330 core
in vec2 in_pos;
out vec2 v_uv;

void main() {
    v_uv = in_pos * 0.5 + 0.5;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

BLUR_FRAGMENT_SHADER = """
#version 330 core
uniform sampler2D u_tex;
uniform vec2 u_texel_dir; // e.g. (1.0/w, 0.0) or (0.0, 1.0/h)
in vec2 v_uv;
out vec4 f_color;

void main() {
    // 9-tap separable Gaussian blur kernel.
    vec3 sum = texture(u_tex, v_uv).rgb * 0.227027;
    sum += texture(u_tex, v_uv + u_texel_dir * 1.384615).rgb * 0.316216;
    sum += texture(u_tex, v_uv - u_texel_dir * 1.384615).rgb * 0.316216;
    sum += texture(u_tex, v_uv + u_texel_dir * 3.230769).rgb * 0.070270;
    sum += texture(u_tex, v_uv - u_texel_dir * 3.230769).rgb * 0.070270;
    f_color = vec4(sum, 1.0);
}
"""

DISSOLVE_FRAGMENT_SHADER = """
#version 330 core
uniform sampler2D u_live;
uniform sampler2D u_snapshot;
uniform sampler2D u_background;
uniform sampler2D u_mask;
uniform sampler2D u_hud;
uniform float u_progress;
uniform float u_time;
uniform vec2 u_resolution;
in vec2 v_uv;
out vec4 f_color;

float hash21(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

void main() {
    vec2 uv = vec2(v_uv.x, 1.0 - v_uv.y);
    vec3 live = texture(u_live, uv).rgb;
    vec3 snapshot = texture(u_snapshot, uv).rgb;
    vec3 background = texture(u_background, uv).rgb;
    float mask = texture(u_mask, uv).r;
    float noise = hash21(floor(uv * u_resolution * 0.45) + u_time * 0.11);
    noise += sin(uv.x * 31.0 + uv.y * 17.0 - u_time * 2.5) * 0.08;
    float threshold = 0.08 + u_progress * 0.84;
    float dissolved = step(noise, threshold);
    float edge = exp(-pow((threshold - noise) * 18.0, 2.0));
    vec3 gold = vec3(1.0, 0.78, 0.30);
    vec3 stone = vec3(0.55, 0.25, 1.0);
    vec3 color = mix(live, mix(background, snapshot, 1.0 - dissolved), mask);
    color = mix(color, mix(gold, stone, 0.5 + 0.5 * sin(u_time * 4.0)), edge * mask * 0.75);
    vec4 hud = texture(u_hud, uv);
    color = mix(color, hud.rgb, hud.a);
    f_color = vec4(color, 1.0);
}
"""

COMPOSITE_FRAGMENT_SHADER = """
#version 330 core

uniform sampler2D u_cam;
uniform sampler2D u_blur;
uniform sampler2D u_obj_mask;
uniform sampler2D u_hud;

uniform vec2 u_resolution;
uniform float u_time;
uniform int u_effect;       // 0..7 matching EffectType
uniform float u_intensity;  // 0.0..1.0

// Frame geometry in top-left normalized preview coordinates.
uniform vec2 u_frame_center;
uniform vec2 u_frame_size;
uniform float u_frame_angle;
uniform float u_frame_opacity;
uniform int u_frame_locked;
uniform vec3 u_accent_color;

// Mask policy: 0=INSIDE, 1=OUTSIDE, 2=OBJECT_INSIDE, 3=OBJECT_ONLY, 4=OBJECT_EXCLUDE
uniform int u_mask_mode;
uniform int u_has_obj_mask;

in vec2 v_uv;
out vec4 f_color;

float hash11(float p) {
    p = fract(p * 0.1031);
    p *= p + 33.33;
    p *= p + p;
    return fract(p);
}

float hash21(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

float luminance(vec3 c) {
    return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

// Textures are uploaded from top-down NumPy arrays (row 0 = top -> GL t = 0.0),
// so top-left preview UV (puv) maps directly to GL texture UV with no Y flip.
vec3 sampleCam(vec2 puv) {
    vec2 uv = clamp(puv, vec2(0.001), vec2(0.999));
    return texture(u_cam, uv).rgb;
}

vec3 sampleBlur(vec2 puv) {
    vec2 uv = clamp(puv, vec2(0.001), vec2(0.999));
    return texture(u_blur, uv).rgb;
}

vec3 applyEffect(vec2 puv, vec2 local_norm, vec3 base_rgb) {
    float amp = clamp(u_intensity, 0.0, 1.0);

    // 0: Negative / Invert
    if (u_effect == 0) {
        vec3 inv = vec3(1.0) - base_rgb;
        return clamp((inv - 0.5) * 1.12 + 0.5, 0.0, 1.0);
    }

    // 1: Green Night Vision
    if (u_effect == 1) {
        float lum = pow(max(luminance(base_rgb), 0.0), 0.74) * 1.15;
        float scan = 0.88 + 0.12 * sin(puv.y * u_resolution.y * 1.35 + u_time * 10.0);
        float grain = (hash21(puv * u_resolution + u_time * 60.0) - 0.5) * 0.10;
        float vig = smoothstep(1.35, 0.15, length(local_norm * 0.85));
        float nv = clamp((lum * scan + grain) * (0.72 + 0.35 * vig), 0.0, 1.0);
        return vec3(nv * 0.18, nv * 1.0, nv * 0.28);
    }

    // 2: Frosted Glass (uses separable multi-pass blurred texture)
    if (u_effect == 2) {
        vec3 blurred = sampleBlur(puv);
        float frostNoise = (hash21(floor(puv * u_resolution * 0.5)) - 0.5) * 0.035;
        vec3 iceTint = vec3(0.76, 0.90, 0.98);
        vec3 col = mix(blurred, iceTint, 0.16) + vec3(frostNoise);
        // Subtle diagonal sheen across glass pane.
        float sheen = exp(-pow((local_norm.x + local_norm.y - sin(u_time * 0.55) * 0.8) * 3.8, 2.0));
        return clamp(col + sheen * 0.14, 0.0, 1.0);
    }

    // 3: Cyberpunk Glitch
    if (u_effect == 3) {
        float row = floor(puv.y * 34.0);
        float tick = floor(u_time * 11.0);
        float n = hash11(row * 17.3 + tick * 91.7);
        float burst = step(0.80, n) * (hash11(row + tick * 3.1) - 0.5) * 0.08 * amp;
        vec2 shifted = vec2(puv.x + burst, puv.y);
        float rgbOff = (0.008 + 0.012 * step(0.86, n)) * amp;
        float r = sampleCam(shifted + vec2(rgbOff, 0.0)).r;
        float g = sampleCam(shifted).g;
        float b = sampleCam(shifted - vec2(rgbOff, 0.0)).b;
        vec3 col = vec3(r, g, b);
        float scan = 0.84 + 0.16 * sin(puv.y * u_resolution.y * 1.5);
        col *= scan;
        // Occasional magenta/cyan flash band.
        if (n > 0.93) {
            col = mix(col, vec3(1.0, 0.22, 0.65), 0.28 * amp);
        }
        return clamp(col, 0.0, 1.0);
    }

    // 4: RGB Split (radial chromatic aberration)
    if (u_effect == 4) {
        vec2 dir = puv - u_frame_center;
        float pulse = 0.75 + 0.25 * sin(u_time * 2.8);
        vec2 off = (normalize(dir + vec2(1e-4)) * (0.006 + length(dir) * 0.025)) * amp * pulse;
        float r = sampleCam(puv + off).r;
        float g = sampleCam(puv).g;
        float b = sampleCam(puv - off).b;
        return clamp(vec3(r, g, b), 0.0, 1.0);
    }

    // 5: Pixelation (cyber mosaic)
    if (u_effect == 5) {
        float pxSize = mix(6.0, 26.0, amp);
        vec2 cells = max(u_resolution / pxSize, vec2(8.0));
        vec2 q_uv = (floor(puv * cells) + 0.5) / cells;
        vec3 col = sampleCam(q_uv);
        // Very subtle pixel grid seam.
        vec2 cell_f = fract(puv * cells);
        float grid = smoothstep(0.0, 0.08, cell_f.x) * smoothstep(0.0, 0.08, cell_f.y);
        return col * (0.90 + 0.10 * grid);
    }

    // 6: Wireframe (Sobel neon edges over dark matte backing)
    if (u_effect == 6) {
        vec2 texel = 1.4 / u_resolution;
        float tl = luminance(sampleCam(puv + texel * vec2(-1.0, -1.0)));
        float tc = luminance(sampleCam(puv + texel * vec2( 0.0, -1.0)));
        float tr = luminance(sampleCam(puv + texel * vec2( 1.0, -1.0)));
        float ml = luminance(sampleCam(puv + texel * vec2(-1.0,  0.0)));
        float mr = luminance(sampleCam(puv + texel * vec2( 1.0,  0.0)));
        float bl = luminance(sampleCam(puv + texel * vec2(-1.0,  1.0)));
        float bc = luminance(sampleCam(puv + texel * vec2( 0.0,  1.0)));
        float br = luminance(sampleCam(puv + texel * vec2( 1.0,  1.0)));
        float gx = -tl - 2.0 * ml - bl + tr + 2.0 * mr + br;
        float gy = -tl - 2.0 * tc - tr + bl + 2.0 * bc + br;
        float edge = clamp(sqrt(gx * gx + gy * gy) * 2.4, 0.0, 1.0);
        edge = smoothstep(0.10, 0.85, edge);
        vec3 edgeColor = mix(vec3(0.0, 0.96, 1.0), vec3(1.0, 0.22, 0.72), 0.5 + 0.5 * sin(u_time * 1.4 + puv.x * 4.0));
        vec3 bg = base_rgb * 0.11 + vec3(0.01, 0.02, 0.045);
        return clamp(bg + edge * edgeColor * 1.25, 0.0, 1.0);
    }

    // 7: Liquid Distortion
    if (u_effect == 7) {
        float wAmp = 0.022 * amp;
        vec2 warp = vec2(
            sin(puv.y * 20.0 + u_time * 3.1) * cos(puv.x * 9.0 - u_time * 1.4),
            cos(puv.x * 18.0 - u_time * 2.5) * sin(puv.y * 8.0 + u_time * 1.8)
        ) * wAmp;
        vec3 col = sampleCam(puv + warp);
        // Subtle chromatic ripple edge + violet/cyan sheen.
        float sheen = 0.5 + 0.5 * sin((puv.x + puv.y) * 14.0 + u_time * 2.2);
        vec3 tint = mix(vec3(0.55, 0.92, 1.0), vec3(0.78, 0.52, 1.0), sheen);
        return clamp(mix(col, col * tint * 1.15, 0.40 * amp), 0.0, 1.0);
    }

    return base_rgb;
}

void main() {
    // Preview coords: top-left origin matching CoordinateMapper / VirtualFrame.
    vec2 puv = vec2(v_uv.x, 1.0 - v_uv.y);
    float aspect = u_resolution.x / max(u_resolution.y, 1.0);

    vec3 base_rgb = sampleCam(puv);

    // Rotated rectangle SDF in isotropic space (matches prism/frame.py exactly).
    vec2 d = (puv - u_frame_center) * vec2(aspect, 1.0);
    float ca = cos(-u_frame_angle);
    float sa = sin(-u_frame_angle);
    vec2 local_iso = vec2(d.x * ca - d.y * sa, d.x * sa + d.y * ca);
    vec2 half_ext = max(u_frame_size * vec2(aspect, 1.0) * 0.5, vec2(1e-4));
    vec2 abs_local = abs(local_iso);
    vec2 local_norm = local_iso / half_ext;

    // Exact signed distance to rotated rectangle edge (negative inside).
    vec2 q = abs_local - half_ext;
    float sdf = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0);
    float feather = 1.6 / max(u_resolution.y, 1.0);
    float frame_mask = clamp(0.5 - sdf / (2.0 * feather), 0.0, 1.0) * u_frame_opacity;

    float obj_mask = 0.0;
    if (u_has_obj_mask == 1) {
        obj_mask = texture(u_obj_mask, puv).r;
    }

    // Combine mask policy.
    float eff_mask = frame_mask;
    if (u_mask_mode == 1) {
        eff_mask = (u_frame_opacity > 0.01) ? (1.0 - frame_mask) : 0.0;
    } else if (u_mask_mode == 2) {
        eff_mask = (u_has_obj_mask == 1) ? (frame_mask * obj_mask) : frame_mask;
    } else if (u_mask_mode == 3) {
        eff_mask = (u_has_obj_mask == 1) ? obj_mask : 0.0;
    } else if (u_mask_mode == 4) {
        eff_mask = (u_has_obj_mask == 1) ? (1.0 - obj_mask) : 0.0;
    }

    vec3 out_rgb = base_rgb;
    if (eff_mask > 0.002) {
        vec3 eff_rgb = applyEffect(puv, local_norm, base_rgb);
        out_rgb = mix(base_rgb, eff_rgb, eff_mask * clamp(u_intensity, 0.0, 1.0));
    }

    // Crisp cyberpunk border + outer glow + corner brackets when frame is visible.
    if (u_frame_opacity > 0.01) {
        float px_sdf = sdf * u_resolution.y;
        float border_w = (u_frame_locked == 1) ? 1.8 : 2.5;
        float edge_line = 1.0 - smoothstep(0.0, border_w, abs(px_sdf));
        float glow = exp(-abs(px_sdf) * 0.14) * ((u_frame_locked == 1) ? 0.35 : 0.60);

        // Corner L-brackets highlight.
        vec2 edge_dist = half_ext - abs_local;
        float corner_len = min(half_ext.x, half_ext.y) * 0.28;
        float on_corner = step(edge_dist.x, corner_len) * step(edge_dist.y, corner_len);
        float bracket = (1.0 - smoothstep(0.0, 3.6, abs(px_sdf))) * on_corner;

        vec3 border_col = mix(u_accent_color, vec3(1.0), 0.35 * bracket);
        float pulse = (u_frame_locked == 1) ? 1.0 : (0.85 + 0.15 * sin(u_time * 7.0));
        out_rgb += border_col * (edge_line * 0.85 + glow * 0.55 + bracket * 0.65) * u_frame_opacity * pulse;
    }

    // Subtle global cinema vignette (very light so webcam stays bright).
    float global_vig = smoothstep(1.25, 0.35, length((puv - 0.5) * vec2(1.05, 1.0)));
    out_rgb *= mix(0.88, 1.0, global_vig);

    // Alpha-blend HUD overlay texture on top.
    vec4 hud = texture(u_hud, puv);
    out_rgb = mix(out_rgb, hud.rgb, hud.a);

    f_color = vec4(clamp(out_rgb, 0.0, 1.0), 1.0);
}
"""

"""Real-time ModernGL 3D PBR renderer for the Thanos Infinity Gauntlet model."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path

import cv2
import numpy as np

from prism.thanos.hand_pose import HandPose3D, build_ortho_matrix

logger = logging.getLogger(__name__)

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent.parent.parent / "assets" / "thanos" / "model"

GAUNTLET_VERTEX_SHADER = """
#version 330 core
in vec3 in_pos;
in vec3 in_normal;
in vec2 in_uv;

uniform mat4 u_model;
uniform mat4 u_proj;
uniform mat3 u_normal_mat;

out vec3 v_world_pos;
out vec3 v_normal;
out vec2 v_uv;

void main() {
    vec4 world = u_model * vec4(in_pos, 1.0);
    v_world_pos = world.xyz;
    v_normal = normalize(u_normal_mat * in_normal);
    v_uv = in_uv;
    gl_Position = u_proj * world;
}
"""

GAUNTLET_FRAGMENT_SHADER = """
#version 330 core
in vec3 v_world_pos;
in vec3 v_normal;
in vec2 v_uv;

uniform sampler2D u_albedo;
uniform sampler2D u_metallic;
uniform sampler2D u_roughness;
uniform sampler2D u_ao;

uniform int u_has_textures;
uniform int u_is_stone;
uniform vec3 u_stone_color;
uniform float u_glow_pulse;
uniform float u_charge;
uniform float u_opacity;
uniform float u_time;

out vec4 f_color;

void main() {
    vec3 N = normalize(v_normal);
    if (!gl_FrontFacing) {
        N = -N;
    }
    vec3 V = normalize(vec3(0.0, 0.0, 1.0));
    vec3 L_key = normalize(vec3(0.45, 0.72, 0.85));
    vec3 L_fill = normalize(vec3(-0.65, -0.25, 0.70));
    vec3 L_rim = normalize(vec3(0.0, 0.4, -1.0));

    float NdotV = max(dot(N, V), 0.0);

    if (u_is_stone == 1) {
        float fresnel = pow(1.0 - NdotV, 2.2);
        float ndl = max(dot(N, L_key), 0.0);
        float pulse = 0.80 + 0.20 * sin(u_time * 4.2 + u_glow_pulse * 6.28318);
        float boost = 1.0 + u_charge * 0.85;
        vec3 base = u_stone_color * (0.62 + 0.68 * ndl) * pulse * boost;
        vec3 core = mix(u_stone_color, vec3(1.0, 0.98, 0.90), 0.24 + 0.22 * u_charge);
        vec3 H = normalize(L_key + V);
        float spec = pow(max(dot(N, H), 0.0), 48.0);
        vec3 col = base + core * (fresnel * 0.70 + spec * 1.15);
        f_color = vec4(clamp(col, 0.0, 1.0), u_opacity);
        return;
    }

    vec3 albedo = vec3(0.84, 0.62, 0.18);
    float metallic = 0.92;
    float roughness = 0.32;
    float ao = 1.0;

    if (u_has_textures == 1) {
        albedo = texture(u_albedo, v_uv).rgb;
        metallic = texture(u_metallic, v_uv).r;
        roughness = clamp(texture(u_roughness, v_uv).r, 0.08, 0.95);
        ao = mix(0.45, 1.0, texture(u_ao, v_uv).r);
    }

    // Metallic gold F0 tinting with key + fill + rim lights.
    vec3 f0 = mix(vec3(0.04), albedo, metallic);
    float shininess = mix(110.0, 8.0, roughness * roughness);

    vec3 H_key = normalize(L_key + V);
    float ndl_key = max(dot(N, L_key), 0.0);
    float spec_key = pow(max(dot(N, H_key), 0.0), shininess) * (1.2 - 0.7 * roughness);

    vec3 H_fill = normalize(L_fill + V);
    float ndl_fill = max(dot(N, L_fill), 0.0);
    float spec_fill = pow(max(dot(N, H_fill), 0.0), shininess * 0.6) * 0.45;

    float fresnel = pow(1.0 - NdotV, 3.0);
    float rim = max(dot(-N, L_rim), 0.0) * 0.35 + fresnel * 0.45;

    vec3 diffuse = albedo * (1.0 - metallic * 0.82);
    vec3 key_color = vec3(1.0, 0.96, 0.88);
    vec3 fill_color = vec3(0.68, 0.80, 1.0);
    vec3 rim_color = mix(vec3(1.0, 0.84, 0.42), vec3(1.0, 0.72, 0.18), u_charge * 0.85);

    vec3 ambient = albedo * ao * (0.28 + 0.08 * u_charge);
    vec3 lit = ambient
        + (diffuse * ndl_key + f0 * spec_key) * key_color * 1.15
        + (diffuse * ndl_fill + f0 * spec_fill) * fill_color * 0.62
        + rim_color * rim * (0.50 + 0.48 * u_charge);

    // Subtle tone compression so specular highlights stay crisp and gold-rich.
    lit = lit / (lit + vec3(0.85)) * 1.65;
    f_color = vec4(clamp(lit, 0.0, 1.0), u_opacity);
}
"""

GAUNTLET_BLIT_VERTEX = """
#version 330 core
in vec2 in_pos;
out vec2 v_uv;

void main() {
    v_uv = in_pos * 0.5 + 0.5;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

GAUNTLET_BLIT_FRAGMENT = """
#version 330 core
uniform sampler2D u_gauntlet_tex;
in vec2 v_uv;
out vec4 f_color;

void main() {
    vec4 g = texture(u_gauntlet_tex, v_uv);
    if (g.a < 0.01) {
        discard;
    }
    f_color = g;
}
"""

STONE_NAMES: tuple[str, ...] = ("Time", "Mind", "Power", "Space", "Reality", "Soul")


def load_gauntlet_asset(model_dir: Path = DEFAULT_MODEL_DIR) -> tuple[dict[str, np.ndarray], dict[str, object]] | None:
    """Load the exported 3D Infinity Gauntlet mesh and metadata if present."""
    npz_path = model_dir / "gauntlet_model.npz"
    meta_path = model_dir / "gauntlet_meta.json"
    if not npz_path.exists() or not meta_path.exists():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        with np.load(str(npz_path)) as data:
            arrays = {
                "positions": data["positions"].astype(np.float32),
                "normals": data["normals"].astype(np.float32),
                "uvs": data["uvs"].astype(np.float32),
                "indices": data["indices"].astype(np.uint32),
            }
        return arrays, meta
    except Exception as exc:
        logger.warning("Failed to load 3D gauntlet asset from %s: %s", model_dir, exc)
        return None


class GauntletRendererGL:
    """Uploads the 3D Infinity Gauntlet mesh once and renders it with ModernGL."""

    def __init__(self, ctx, model_dir: Path = DEFAULT_MODEL_DIR) -> None:
        self.ctx = ctx
        self.model_dir = model_dir
        self._available = False
        self._meta: dict[str, object] = {}
        self._prog = None
        self._blit_prog = None
        self._vbo = None
        self._ibo = None
        self._vao = None
        self._blit_vbo = None
        self._blit_vao = None
        self._textures: dict[str, object] = {}
        self._fbo = None
        self._color_tex = None
        self._depth_rb = None
        self._fbo_size = (0, 0)

        self._init_assets()

    @property
    def is_available(self) -> bool:
        return self._available

    def _load_texture(self, rel_path: str, components: int = 3):
        full = self.model_dir / rel_path
        if not full.exists():
            return None
        img = cv2.imread(str(full), cv2.IMREAD_COLOR)
        if img is None:
            return None
        if components == 1:
            data = np.ascontiguousarray(img[:, :, 0])
        else:
            data = np.ascontiguousarray(img[:, :, ::-1])
        tex = self.ctx.texture((data.shape[1], data.shape[0]), components, data.tobytes())
        tex.filter = (self.ctx.LINEAR_MIPMAP_LINEAR, self.ctx.LINEAR)
        tex.build_mipmaps()
        tex.repeat_x = True
        tex.repeat_y = True
        return tex

    def _init_assets(self) -> None:
        loaded = load_gauntlet_asset(self.model_dir)
        if loaded is None:
            logger.info("3D gauntlet asset missing at %s; using 2D fallback.", self.model_dir)
            return

        arrays, meta = loaded
        self._meta = meta
        try:
            positions = arrays["positions"]
            normals = arrays["normals"]
            uvs = arrays["uvs"]
            indices = arrays["indices"]
            interleaved = np.hstack([positions, normals, uvs]).astype(np.float32)

            self._prog = self.ctx.program(
                vertex_shader=GAUNTLET_VERTEX_SHADER,
                fragment_shader=GAUNTLET_FRAGMENT_SHADER,
            )
            self._blit_prog = self.ctx.program(
                vertex_shader=GAUNTLET_BLIT_VERTEX,
                fragment_shader=GAUNTLET_BLIT_FRAGMENT,
            )
            self._vbo = self.ctx.buffer(interleaved.tobytes())
            self._ibo = self.ctx.buffer(indices.tobytes())
            self._vao = self.ctx.vertex_array(
                self._prog,
                [(self._vbo, "3f 3f 2f", "in_pos", "in_normal", "in_uv")],
                index_buffer=self._ibo,
            )

            quad = np.array([-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0], dtype="f4")
            self._blit_vbo = self.ctx.buffer(quad.tobytes())
            self._blit_vao = self.ctx.simple_vertex_array(self._blit_prog, self._blit_vbo, "in_pos")

            tex_meta = meta.get("textures", {}) if isinstance(meta.get("textures"), dict) else {}
            if tex_meta.get("gauntlet_albedo"):
                self._textures["albedo"] = self._load_texture(str(tex_meta["gauntlet_albedo"]), 3)
            if tex_meta.get("gauntlet_metallic"):
                self._textures["metallic"] = self._load_texture(str(tex_meta["gauntlet_metallic"]), 1)
            if tex_meta.get("gauntlet_roughness"):
                self._textures["roughness"] = self._load_texture(str(tex_meta["gauntlet_roughness"]), 1)
            if tex_meta.get("gauntlet_ao"):
                self._textures["ao"] = self._load_texture(str(tex_meta["gauntlet_ao"]), 1)

            self._available = True
            logger.info(
                "Loaded 3D Thanos Infinity Gauntlet (%s tris, %s textures).",
                meta.get("total_triangles", "?"),
                sum(1 for t in self._textures.values() if t is not None),
            )
        except Exception as exc:
            logger.warning("Failed to initialize ModernGL 3D gauntlet renderer: %s", exc)
            self.close()

    def _ensure_fbo(self, width: int, height: int) -> None:
        w = max(1, int(width))
        h = max(1, int(height))
        if self._fbo is not None and self._fbo_size == (w, h):
            return
        self._release_fbo()
        self._color_tex = self.ctx.texture((w, h), 4)
        self._color_tex.filter = (self.ctx.LINEAR, self.ctx.LINEAR)
        self._depth_rb = self.ctx.depth_renderbuffer((w, h))
        self._fbo = self.ctx.framebuffer(
            color_attachments=[self._color_tex],
            depth_attachment=self._depth_rb,
        )
        self._fbo_size = (w, h)

    def _release_fbo(self) -> None:
        for obj in (self._fbo, self._color_tex, self._depth_rb):
            if obj is not None:
                try:
                    obj.release()
                except Exception:
                    pass
        self._fbo = None
        self._color_tex = None
        self._depth_rb = None
        self._fbo_size = (0, 0)

    def render_overlay(
        self,
        pose: HandPose3D,
        width: int,
        height: int,
        time_s: float,
        opacity: float = 1.0,
        charge: float = 0.0,
        target_fbo=None,
    ) -> None:
        """Render the 3D gauntlet to an offscreen RGBA+depth FBO and blend onto screen."""
        if not self._available or opacity <= 0.01:
            return
        self._ensure_fbo(width, height)
        aspect = float(width) / max(float(height), 1.0)
        proj = build_ortho_matrix(aspect)
        model = pose.model_matrix
        try:
            normal_mat = np.linalg.inv(model[:3, :3]).T.astype(np.float32)
        except np.linalg.LinAlgError:
            normal_mat = np.eye(3, dtype=np.float32)

        # Render into offscreen RGBA + depth buffer so depth sorting stays crisp.
        self._fbo.use()
        self.ctx.viewport = (0, 0, self._fbo_size[0], self._fbo_size[1])
        self.ctx.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
        self.ctx.enable(self.ctx.DEPTH_TEST)
        self.ctx.disable(self.ctx.BLEND)
        self.ctx.disable(self.ctx.CULL_FACE)

        p = self._prog
        p["u_model"].write(model.T.tobytes())
        p["u_proj"].write(proj.T.tobytes())
        p["u_normal_mat"].write(normal_mat.T.tobytes())
        p["u_time"].value = float(time_s)
        p["u_charge"].value = float(max(0.0, min(1.0, charge)))
        p["u_opacity"].value = float(max(0.0, min(1.0, opacity)))

        has_tex = all(self._textures.get(k) is not None for k in ("albedo", "metallic", "roughness", "ao"))
        p["u_has_textures"].value = 1 if has_tex else 0
        if has_tex:
            self._textures["albedo"].use(location=0)
            self._textures["metallic"].use(location=1)
            self._textures["roughness"].use(location=2)
            self._textures["ao"].use(location=3)
            p["u_albedo"].value = 0
            p["u_metallic"].value = 1
            p["u_roughness"].value = 2
            p["u_ao"].value = 3

        parts = self._meta.get("parts", {}) if isinstance(self._meta.get("parts"), dict) else {}
        stone_colors = self._meta.get("stone_colors", {}) if isinstance(self._meta.get("stone_colors"), dict) else {}

        # Draw main gauntlet body.
        body = parts.get("gauntlet")
        if isinstance(body, dict):
            p["u_is_stone"].value = 0
            p["u_stone_color"].value = (1.0, 0.85, 0.3)
            p["u_glow_pulse"].value = 0.0
            self._vao.render(
                mode=self.ctx.TRIANGLES,
                vertices=int(body["index_count"]),
                first=int(body["index_offset"]),
            )

        # Draw each of the 6 glowing Infinity Stones.
        for idx, name in enumerate(STONE_NAMES):
            part = parts.get(name)
            if not isinstance(part, dict):
                continue
            color = stone_colors.get(name, [1.0, 0.85, 0.3])
            p["u_is_stone"].value = 1
            p["u_stone_color"].value = (float(color[0]), float(color[1]), float(color[2]))
            p["u_glow_pulse"].value = float(idx) / 6.0 + 0.15 * math.sin(time_s * 1.5 + idx)
            self._vao.render(
                mode=self.ctx.TRIANGLES,
                vertices=int(part["index_count"]),
                first=int(part["index_offset"]),
            )

        # Composite RGBA FBO onto target (or default framebuffer) with standard alpha blending.
        self.ctx.disable(self.ctx.DEPTH_TEST)
        dest = target_fbo if target_fbo is not None else self.ctx.screen
        if dest is None:
            return
        dest.use()
        self.ctx.viewport = (0, 0, width, height)
        self.ctx.enable(self.ctx.BLEND)
        self.ctx.blend_func = (self.ctx.SRC_ALPHA, self.ctx.ONE_MINUS_SRC_ALPHA)
        self._color_tex.use(location=0)
        self._blit_prog["u_gauntlet_tex"].value = 0
        self._blit_vao.render(mode=self.ctx.TRIANGLE_STRIP)
        self.ctx.disable(self.ctx.BLEND)

    def close(self) -> None:
        self._release_fbo()
        for tex in self._textures.values():
            if tex is not None:
                try:
                    tex.release()
                except Exception:
                    pass
        self._textures.clear()
        for obj in (self._vao, self._ibo, self._vbo, self._blit_vao, self._blit_vbo, self._prog, self._blit_prog):
            if obj is not None:
                try:
                    obj.release()
                except Exception:
                    pass
        self._vao = None
        self._ibo = None
        self._vbo = None
        self._blit_vao = None
        self._blit_vbo = None
        self._prog = None
        self._blit_prog = None
        self._available = False

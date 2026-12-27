"""GPU (ModernGL) compositor and automatic CPU (OpenCV) fallback renderer."""

from __future__ import annotations

import logging

import cv2
import numpy as np

from prism.config import EFFECT_COLORS_RGB, EffectType, MaskMode
from prism.effects_cpu import composite_effect_cpu
from prism.frame import VirtualFrame
from prism.thanos.gauntlet_renderer_gl import GauntletRendererGL
from prism.thanos.hand_pose import HandPose3D
from prism.shaders import (
    BLUR_FRAGMENT_SHADER,
    COMPOSITE_FRAGMENT_SHADER,
    DISSOLVE_FRAGMENT_SHADER,
    FULLSCREEN_VERTEX_SHADER,
)

logger = logging.getLogger(__name__)

_MASK_MODE_INT: dict[MaskMode, int] = {
    MaskMode.INSIDE: 0,
    MaskMode.OUTSIDE: 1,
    MaskMode.OBJECT_INSIDE: 2,
    MaskMode.OBJECT_ONLY: 3,
    MaskMode.OBJECT_EXCLUDE: 4,
}


class ModernGLRenderer:
    """Real-time OpenGL 3.3 Core shader compositor using ModernGL."""

    def __init__(self, width: int, height: int) -> None:
        import moderngl

        self.ctx = moderngl.create_context()
        self.width = max(1, int(width))
        self.height = max(1, int(height))
        self.name = f"ModernGL ({self.ctx.info.get('GL_RENDERER', 'OpenGL')})"

        quad = np.array([-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0], dtype="f4")
        self._vbo = self.ctx.buffer(quad.tobytes())

        self._blur_prog = self.ctx.program(
            vertex_shader=FULLSCREEN_VERTEX_SHADER,
            fragment_shader=BLUR_FRAGMENT_SHADER,
        )
        self._comp_prog = self.ctx.program(
            vertex_shader=FULLSCREEN_VERTEX_SHADER,
            fragment_shader=COMPOSITE_FRAGMENT_SHADER,
        )
        self._dissolve_prog = self.ctx.program(
            vertex_shader=FULLSCREEN_VERTEX_SHADER,
            fragment_shader=DISSOLVE_FRAGMENT_SHADER,
        )
        self._blur_vao = self.ctx.simple_vertex_array(self._blur_prog, self._vbo, "in_pos")
        self._comp_vao = self.ctx.simple_vertex_array(self._comp_prog, self._vbo, "in_pos")
        self._dissolve_vao = self.ctx.simple_vertex_array(self._dissolve_prog, self._vbo, "in_pos")

        self._cam_tex = None
        self._hud_tex = None
        self._obj_tex = None
        self._dissolve_snapshot_tex = None
        self._dissolve_background_tex = None
        self._dissolve_mask_tex = None
        self._blur_tex_a = None
        self._blur_tex_b = None
        self._fbo_a = None
        self._fbo_b = None
        self._tex_w = 0
        self._tex_h = 0

        self._allocate_textures(self.width, self.height)
        self._gauntlet_gl = GauntletRendererGL(self.ctx)

    @property
    def has_3d_gauntlet(self) -> bool:
        return self._gauntlet_gl.is_available

    def _allocate_textures(self, w: int, h: int) -> None:
        if w == self._tex_w and h == self._tex_h and self._cam_tex is not None:
            return
        self._release_textures()
        self._tex_w = max(1, w)
        self._tex_h = max(1, h)

        self._cam_tex = self.ctx.texture((self._tex_w, self._tex_h), 3)
        self._cam_tex.filter = (self.ctx.LINEAR, self.ctx.LINEAR)
        self._cam_tex.repeat_x = False
        self._cam_tex.repeat_y = False

        self._hud_tex = self.ctx.texture((self._tex_w, self._tex_h), 4)
        self._hud_tex.filter = (self.ctx.LINEAR, self.ctx.LINEAR)
        self._hud_tex.repeat_x = False
        self._hud_tex.repeat_y = False

        self._obj_tex = self.ctx.texture((self._tex_w, self._tex_h), 1)
        self._obj_tex.filter = (self.ctx.LINEAR, self.ctx.LINEAR)
        self._obj_tex.repeat_x = False
        self._obj_tex.repeat_y = False

        self._dissolve_snapshot_tex = self.ctx.texture((self._tex_w, self._tex_h), 3)
        self._dissolve_background_tex = self.ctx.texture((self._tex_w, self._tex_h), 3)
        self._dissolve_mask_tex = self.ctx.texture((self._tex_w, self._tex_h), 1)
        for texture in (
            self._dissolve_snapshot_tex,
            self._dissolve_background_tex,
            self._dissolve_mask_tex,
        ):
            texture.filter = (self.ctx.LINEAR, self.ctx.LINEAR)
            texture.repeat_x = False
            texture.repeat_y = False


        # Quarter-res ping-pong textures for fast separable Gaussian blur (Frosted Glass).
        bw = max(1, self._tex_w // 4)
        bh = max(1, self._tex_h // 4)
        self._blur_tex_a = self.ctx.texture((bw, bh), 3)
        self._blur_tex_b = self.ctx.texture((bw, bh), 3)
        for bt in (self._blur_tex_a, self._blur_tex_b):
            bt.filter = (self.ctx.LINEAR, self.ctx.LINEAR)
            bt.repeat_x = False
            bt.repeat_y = False
        self._fbo_a = self.ctx.framebuffer(color_attachments=[self._blur_tex_a])
        self._fbo_b = self.ctx.framebuffer(color_attachments=[self._blur_tex_b])

    def _release_textures(self) -> None:
        for obj in (
            self._fbo_a,
            self._fbo_b,
            self._blur_tex_a,
            self._blur_tex_b,
            self._obj_tex,
            self._hud_tex,
            self._cam_tex,
            self._dissolve_snapshot_tex,
            self._dissolve_background_tex,
            self._dissolve_mask_tex,
        ):
            if obj is not None:
                try:
                    obj.release()
                except Exception:
                    pass
        self._fbo_a = None
        self._fbo_b = None
        self._blur_tex_a = None
        self._blur_tex_b = None
        self._obj_tex = None
        self._hud_tex = None
        self._cam_tex = None
        self._dissolve_snapshot_tex = None
        self._dissolve_background_tex = None
        self._dissolve_mask_tex = None

    def resize(self, width: int, height: int) -> None:
        self.width = max(1, int(width))
        self.height = max(1, int(height))

    def render(
        self,
        frame_bgr: np.ndarray,
        hud_rgba: np.ndarray,
        virtual_frame: VirtualFrame,
        effect: EffectType,
        mask_mode: MaskMode,
        object_mask: np.ndarray | None,
        has_objects_enabled: bool,
        time_s: float,
        intensity: float,
        dissolve_snapshot: np.ndarray | None = None,
        dissolve_mask: np.ndarray | None = None,
        dissolve_background: np.ndarray | None = None,
        dissolve_progress: float | None = None,
        thanos_pose: HandPose3D | None = None,
        thanos_opacity: float = 0.0,
        thanos_charge: float = 0.0,
    ) -> None:
        """Upload textures, run optional blur pass, and composite to default framebuffer."""
        h, w = frame_bgr.shape[:2]
        self._allocate_textures(w, h)

        # OpenGL expects RGB; cv2 frames are BGR. Flip vertically when uploading so
        # shader coordinates stay cleanly top-left -> bottom-left consistent.
        rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        self._cam_tex.write(rgb.tobytes())

        if hud_rgba.shape[1] != w or hud_rgba.shape[0] != h:
            hud_rgba = cv2.resize(hud_rgba, (w, h), interpolation=cv2.INTER_LINEAR)
        self._hud_tex.write(np.ascontiguousarray(hud_rgba).tobytes())

        has_obj = 0
        if has_objects_enabled and object_mask is not None and object_mask.size > 0:
            if object_mask.shape[1] != w or object_mask.shape[0] != h:
                obj_resized = cv2.resize(object_mask, (w, h), interpolation=cv2.INTER_LINEAR)
            else:
                obj_resized = object_mask
            obj_u8 = np.clip(obj_resized * 255.0, 0, 255).astype(np.uint8)
            self._obj_tex.write(np.ascontiguousarray(obj_u8).tobytes())
            has_obj = 1

        # Only run separable blur passes when Frosted Glass is active.
        if effect == EffectType.FROSTED_GLASS:
            bw, bh = self._blur_tex_a.size
            self._fbo_a.use()
            self.ctx.viewport = (0, 0, bw, bh)
            self._cam_tex.use(location=0)
            self._blur_prog["u_tex"].value = 0
            self._blur_prog["u_texel_dir"].value = (2.0 / float(bw), 0.0)
            self._blur_vao.render(mode=5)  # TRIANGLE_STRIP

            self._fbo_b.use()
            self._blur_tex_a.use(location=0)
            self._blur_prog["u_texel_dir"].value = (0.0, 2.0 / float(bh))
            self._blur_vao.render(mode=5)

            self._fbo_a.use()
            self._blur_tex_b.use(location=0)
            self._blur_prog["u_texel_dir"].value = (1.5 / float(bw), 0.0)
            self._blur_vao.render(mode=5)

            self._fbo_b.use()
            self._blur_tex_a.use(location=0)
            self._blur_prog["u_texel_dir"].value = (0.0, 1.5 / float(bh))
            self._blur_vao.render(mode=5)

        # Final composite pass to screen.
        self.ctx.screen.use()
        self.ctx.viewport = (0, 0, self.width, self.height)
        self.ctx.clear(0.02, 0.03, 0.05, 1.0)

        self._cam_tex.use(location=0)
        self._blur_tex_b.use(location=1)
        self._obj_tex.use(location=2)
        self._hud_tex.use(location=3)

        accent = EFFECT_COLORS_RGB.get(effect, (0, 245, 255))
        p = self._comp_prog
        p["u_cam"].value = 0
        p["u_blur"].value = 1
        p["u_obj_mask"].value = 2
        p["u_hud"].value = 3
        p["u_resolution"].value = (float(self.width), float(self.height))
        p["u_time"].value = float(time_s)
        p["u_effect"].value = int(effect)
        p["u_intensity"].value = float(intensity)
        p["u_frame_center"].value = (float(virtual_frame.center_x), float(virtual_frame.center_y))
        p["u_frame_size"].value = (float(virtual_frame.width), float(virtual_frame.height))
        p["u_frame_angle"].value = float(virtual_frame.rotation_rad)
        p["u_frame_opacity"].value = float(virtual_frame.opacity if virtual_frame.is_visible else 0.0)
        p["u_frame_locked"].value = 1 if virtual_frame.is_locked else 0
        p["u_accent_color"].value = (accent[0] / 255.0, accent[1] / 255.0, accent[2] / 255.0)
        p["u_mask_mode"].value = _MASK_MODE_INT.get(mask_mode, 0)
        p["u_has_obj_mask"].value = has_obj

        self._comp_vao.render(mode=5)  # TRIANGLE_STRIP

        if dissolve_progress is not None and dissolve_snapshot is not None and dissolve_mask is not None:
            snapshot = cv2.resize(dissolve_snapshot, (w, h), interpolation=cv2.INTER_LINEAR)
            snapshot_rgb = np.ascontiguousarray(snapshot[:, :, ::-1])
            self._dissolve_snapshot_tex.write(snapshot_rgb.tobytes())
            background = (
                cv2.resize(dissolve_background, (w, h), interpolation=cv2.INTER_LINEAR)
                if dissolve_background is not None
                else snapshot
            )
            background_rgb = np.ascontiguousarray(background[:, :, ::-1])
            self._dissolve_background_tex.write(background_rgb.tobytes())
            mask = cv2.resize(dissolve_mask, (w, h), interpolation=cv2.INTER_LINEAR)
            mask_u8 = np.clip(mask * 255.0, 0, 255).astype(np.uint8)
            self._dissolve_mask_tex.write(np.ascontiguousarray(mask_u8).tobytes())

            self.ctx.screen.use()
            self.ctx.viewport = (0, 0, self.width, self.height)
            self._cam_tex.use(location=0)
            self._dissolve_snapshot_tex.use(location=1)
            self._dissolve_background_tex.use(location=2)
            self._dissolve_mask_tex.use(location=3)
            self._hud_tex.use(location=4)
            program = self._dissolve_prog
            program["u_live"].value = 0
            program["u_snapshot"].value = 1
            program["u_background"].value = 2
            program["u_mask"].value = 3
            program["u_hud"].value = 4
            program["u_progress"].value = float(dissolve_progress)
            program["u_time"].value = float(time_s)
            program["u_resolution"].value = (float(self.width), float(self.height))
            self._dissolve_vao.render(mode=5)

        if thanos_pose is not None and thanos_opacity > 0.01 and self._gauntlet_gl.is_available:
            self._gauntlet_gl.render_overlay(
                pose=thanos_pose,
                width=self.width,
                height=self.height,
                time_s=time_s,
                opacity=thanos_opacity,
                charge=thanos_charge,
            )

    def read_bgr(self) -> np.ndarray:
        """Read the current default framebuffer as a top-down BGR uint8 image.

        Call only for explicit user-initiated snapshot exports.
        """
        raw = self.ctx.screen.read(components=3, alignment=1)
        rgb = np.frombuffer(raw, dtype=np.uint8).reshape((self.height, self.width, 3))
        # Flip vertically from OpenGL bottom-left origin and convert RGB -> BGR.
        return np.ascontiguousarray(rgb[::-1, :, ::-1])

    def close(self) -> None:
        self._gauntlet_gl.close()
        self._release_textures()
        for obj in (
            self._dissolve_vao,
            self._dissolve_prog,
            self._comp_vao,
            self._blur_vao,
            self._comp_prog,
            self._blur_prog,
            self._vbo,
        ):
            if obj is not None:
                try:
                    obj.release()
                except Exception:
                    pass
        try:
            self.ctx.release()
        except Exception:
            pass


class OpenCvFallbackRenderer:
    """CPU software compositor used when OpenGL / ModernGL is unavailable."""

    name = "OpenCV CPU Fallback"

    def render_bgr(
        self,
        frame_bgr: np.ndarray,
        hud_rgba: np.ndarray,
        virtual_frame: VirtualFrame,
        effect: EffectType,
        mask_mode: MaskMode,
        object_mask: np.ndarray | None,
        has_objects_enabled: bool,
        time_s: float,
        intensity: float,
    ) -> np.ndarray:
        comp = composite_effect_cpu(
            frame_bgr=frame_bgr,
            virtual_frame=virtual_frame,
            effect=effect,
            mask_mode=mask_mode,
            object_mask=object_mask,
            has_objects_enabled=has_objects_enabled,
            time_s=time_s,
            intensity=intensity,
        )
        h, w = comp.shape[:2]
        if virtual_frame.is_visible and virtual_frame.opacity > 0.01:
            corners = virtual_frame.corners_normalized(float(w) / float(h))
            pts = np.array([[int(round(cx * w)), int(round(cy * h))] for cx, cy in corners], dtype=np.int32)
            r, g, b = EFFECT_COLORS_RGB.get(effect, (0, 245, 255))
            cv2.polylines(comp, [pts], isClosed=True, color=(b, g, r), thickness=2, lineType=cv2.LINE_AA)

        if hud_rgba.shape[1] != w or hud_rgba.shape[0] != h:
            hud_rgba = cv2.resize(hud_rgba, (w, h), interpolation=cv2.INTER_LINEAR)
        alpha = (hud_rgba[:, :, 3:4].astype(np.float32) / 255.0)
        hud_bgr = hud_rgba[:, :, [2, 1, 0]].astype(np.float32)
        blended = comp.astype(np.float32) * (1.0 - alpha) + hud_bgr * alpha
        return np.clip(blended, 0, 255).astype(np.uint8)

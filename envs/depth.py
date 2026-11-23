"""Forward-facing depth camera on top of PyBullet's TINY (CPU) renderer.

PyBullet returns an OpenGL-style non-linear depth buffer ``d`` in [0, 1]. For a
perspective projection with clip planes ``near`` and ``far``,

    d = (1/near - 1/z) / (1/near - 1/far)

where ``z`` is the eye-space depth (distance along the optical axis, which is what
real depth cameras report, *not* the Euclidean ray length). Solving for ``z``:

    z = far * near / (far - (far - near) * d)

so d = 0 maps to ``near`` and d = 1 maps to ``far``. The far plane is set to the
sensor's max range, so empty space and anything beyond it reads as max range.
"""
from __future__ import annotations

import numpy as np
import pybullet as p

from envs.config import CameraConfig


def buffer_to_metric_depth(buf: np.ndarray, near: float, far: float) -> np.ndarray:
    """Convert a PyBullet/OpenGL depth buffer in [0, 1] to metric eye-space depth [m]."""
    buf = np.asarray(buf, dtype=np.float64)
    return far * near / (far - (far - near) * buf)


def metric_depth_to_buffer(z: np.ndarray, near: float, far: float) -> np.ndarray:
    """Inverse of :func:`buffer_to_metric_depth` (used for testing)."""
    z = np.asarray(z, dtype=np.float64)
    return far * (z - near) / (z * (far - near))


def _rot_y(angle: float) -> np.ndarray:
    """Rotation about +y; a positive angle pitches +x (the optical axis) downward."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


class DepthCamera:
    """Renders metric depth from a camera rigidly mounted on a body.

    The camera looks along the body's +x axis (optionally pitched down by
    ``mount_pitch_deg``), with the body's +z axis as "up", so it rolls and pitches
    with the drone like a real rigidly-mounted sensor.
    """

    def __init__(self, cfg: CameraConfig):
        self.cfg = cfg
        self.near = cfg.near
        self.far = cfg.max_range
        self._proj = p.computeProjectionMatrixFOV(
            fov=cfg.fov_deg, aspect=cfg.width / cfg.height, nearVal=self.near, farVal=self.far
        )
        self._mount_offset = np.asarray(cfg.mount_offset, dtype=np.float64)
        self._mount_rot = _rot_y(np.deg2rad(cfg.mount_pitch_deg))

    def pose(self, body_pos: np.ndarray, body_quat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """World-frame camera eye position, optical axis and up vector."""
        r_body = np.asarray(p.getMatrixFromQuaternion(body_quat)).reshape(3, 3)
        r_cam = r_body @ self._mount_rot
        eye = np.asarray(body_pos) + r_body @ self._mount_offset
        return eye, r_cam[:, 0], r_cam[:, 2]

    def view_matrix(self, eye: np.ndarray, forward: np.ndarray, up: np.ndarray) -> tuple:
        return p.computeViewMatrix(
            cameraEyePosition=eye.tolist(),
            cameraTargetPosition=(eye + forward).tolist(),
            cameraUpVector=up.tolist(),
        )

    def render_buffer(self, view: tuple, client: int) -> np.ndarray:
        """Raw depth buffer (H, W) in [0, 1] for a given view matrix."""
        w, h, _, dep, _ = p.getCameraImage(
            width=self.cfg.width,
            height=self.cfg.height,
            viewMatrix=view,
            projectionMatrix=self._proj,
            shadow=int(self.cfg.shadow),
            flags=p.ER_NO_SEGMENTATION_MASK,
            renderer=p.ER_TINY_RENDERER,
            physicsClientId=client,
        )
        return np.asarray(dep, dtype=np.float64).reshape(h, w)

    def render(self, body_pos: np.ndarray, body_quat: np.ndarray, client: int) -> np.ndarray:
        """Metric depth image (H, W) float32 in [near, max_range], row 0 = top."""
        eye, fwd, up = self.pose(body_pos, body_quat)
        buf = self.render_buffer(self.view_matrix(eye, fwd, up), client)
        z = buffer_to_metric_depth(buf, self.near, self.far)
        return np.clip(z, self.near, self.far).astype(np.float32)

    def normalize(self, depth_m: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
        """Normalise metric depth to [0, 1] by max range, applying configured noise/dropout."""
        cfg = self.cfg
        z = depth_m.astype(np.float32, copy=True)
        if rng is not None and (cfg.noise_std_base > 0 or cfg.noise_std_quad > 0):
            std = cfg.noise_std_base + cfg.noise_std_quad * z * z
            z = z + rng.standard_normal(z.shape).astype(np.float32) * std
        out = np.clip(z / self.far, 0.0, 1.0)
        if rng is not None and cfg.dropout_prob > 0:
            out[rng.random(out.shape) < cfg.dropout_prob] = cfg.dropout_value
        return out.astype(np.float32)

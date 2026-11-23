"""Depth-buffer -> metric conversion, checked analytically and against a rendered scene."""
import numpy as np
import pybullet as p
import pytest

from envs.config import load_env_config
from envs.depth import DepthCamera, buffer_to_metric_depth, metric_depth_to_buffer

NEAR, FAR = 0.05, 5.0


def test_endpoints():
    assert buffer_to_metric_depth(0.0, NEAR, FAR) == pytest.approx(NEAR)
    assert buffer_to_metric_depth(1.0, NEAR, FAR) == pytest.approx(FAR)


def test_round_trip():
    z = np.linspace(NEAR, FAR, 101)
    np.testing.assert_allclose(buffer_to_metric_depth(metric_depth_to_buffer(z, NEAR, FAR), NEAR, FAR), z, rtol=1e-12)


def test_matches_opengl_definition():
    # OpenGL: d = (1/near - 1/z) / (1/near - 1/far)
    z = np.array([0.1, 0.5, 1.0, 2.5, 4.9])
    d = (1 / NEAR - 1 / z) / (1 / NEAR - 1 / FAR)
    np.testing.assert_allclose(buffer_to_metric_depth(d, NEAR, FAR), z, rtol=1e-12)


def test_buffer_is_nonlinear():
    # half the buffer range is used up within ~2*near of the camera
    assert buffer_to_metric_depth(0.5, NEAR, FAR) < 0.11


@pytest.fixture
def scene():
    client = p.connect(p.DIRECT)
    yield client
    p.disconnect(client)


def _wall(client, x_face, half=(0.05, 20.0, 20.0)):
    col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half, physicsClientId=client)
    vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half, physicsClientId=client)
    p.createMultiBody(0, col, vis, basePosition=[x_face + half[0], 0, 0], physicsClientId=client)


@pytest.mark.parametrize("distance", [0.5, 1.0, 2.0, 3.7])
def test_rendered_wall_depth_is_metric_z(scene, distance):
    """A wall perpendicular to the optical axis has the same eye-space depth in
    every pixel; ray length would grow towards the image edges instead."""
    cfg = load_env_config()
    cam = DepthCamera(cfg.camera)
    _wall(scene, distance + cfg.camera.mount_offset[0])  # depth is measured from the camera eye
    z = cam.render(np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), scene)  # camera at origin looking +x
    tol = 0.01 * distance + 0.01  # TINY rasterises with float precision
    assert z.shape == (cfg.camera.height, cfg.camera.width)
    assert abs(float(np.median(z)) - distance) < tol
    assert float(np.abs(z - distance).max()) < 2 * tol
    corner_ray = distance / np.cos(np.deg2rad(45.0))  # image edge at 45 deg half-FOV
    assert z[0, 0] < 0.5 * (distance + corner_ray)  # clearly not ray length


def test_empty_view_reads_max_range(scene):
    cfg = load_env_config()
    z = DepthCamera(cfg.camera).render(np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), scene)
    np.testing.assert_allclose(z, cfg.camera.max_range, rtol=1e-5)


def test_beyond_max_range_is_clipped(scene):
    cfg = load_env_config()
    _wall(scene, cfg.camera.max_range + 2.0)
    z = DepthCamera(cfg.camera).render(np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), scene)
    np.testing.assert_allclose(z, cfg.camera.max_range, rtol=1e-5)


def test_normalize_noise_and_dropout():
    cfg = load_env_config(overrides={"camera": {"noise_std_base": 0.05, "dropout_prob": 0.2, "dropout_value": 0.0}})
    cam = DepthCamera(cfg.camera)
    z = np.full((64, 64), 2.0, dtype=np.float32)
    clean = DepthCamera(load_env_config().camera).normalize(z)
    np.testing.assert_allclose(clean, 2.0 / cfg.camera.max_range)
    noisy = cam.normalize(z, np.random.default_rng(0))
    assert noisy.dtype == np.float32 and noisy.min() >= 0.0 and noisy.max() <= 1.0
    assert 0.15 < float(np.mean(noisy == 0.0)) < 0.25
    kept = noisy[noisy > 0]
    assert 0.03 < float(np.std(kept * cfg.camera.max_range)) < 0.07

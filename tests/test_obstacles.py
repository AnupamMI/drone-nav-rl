"""Layout validity: start/goal constraints, clear zones, spacing, arena bounds."""
import numpy as np
import pybullet as p
import pytest

from envs.config import load_env_config
from envs.obstacles import sample_layout

SEEDS = range(200)


def _check_layout(cfg, lay):
    half = np.asarray(cfg.arena.size_xy) / 2.0 - cfg.arena.margin
    o = cfg.obstacles
    assert np.linalg.norm(lay.goal[:2] - lay.start[:2]) >= cfg.task.min_start_goal_dist
    for pt, zr in ((lay.start, cfg.task.start_z_range), (lay.goal, cfg.task.goal_z_range)):
        assert np.all(np.abs(pt[:2]) <= half) and zr[0] <= pt[2] <= zr[1]
    assert len(lay.obstacles) <= lay.requested_obstacles <= o.count_range[1]
    for i, ob in enumerate(lay.obstacles):
        r = ob.footprint_radius
        assert np.all(np.abs(ob.center[:2]) + r <= half + 1e-9), "obstacle leaves arena"
        assert np.linalg.norm(ob.center[:2] - lay.start[:2]) >= r + o.start_clear_radius
        assert np.linalg.norm(ob.center[:2] - lay.goal[:2]) >= r + o.goal_clear_radius
        assert o.height_range[0] <= ob.height <= o.height_range[1]
        assert ob.center[2] == pytest.approx(ob.height / 2)  # stands on the floor
        for other in lay.obstacles[i + 1:]:
            gap = np.linalg.norm(ob.center[:2] - other.center[:2]) - r - other.footprint_radius
            assert gap >= o.min_gap


def test_layouts_valid_over_many_seeds(cfg):
    counts = []
    for seed in SEEDS:
        lay = sample_layout(cfg, np.random.default_rng(seed))
        _check_layout(cfg, lay)
        counts.append(len(lay.obstacles))
    # sanity: the sampler actually places obstacles most of the time
    assert np.mean(counts) > 0.7 * np.mean(cfg.obstacles.count_range)


def test_dense_config_still_valid():
    cfg = load_env_config(overrides={"obstacles": {"count_range": [40, 40], "min_gap": 0.3}})
    for seed in range(30):
        _check_layout(cfg, sample_layout(cfg, np.random.default_rng(seed)))


def test_same_seed_same_layout(cfg):
    a = sample_layout(cfg, np.random.default_rng(7))
    b = sample_layout(cfg, np.random.default_rng(7))
    np.testing.assert_array_equal(a.start, b.start)
    np.testing.assert_array_equal(a.goal, b.goal)
    assert len(a.obstacles) == len(b.obstacles)
    for x, y in zip(a.obstacles, b.obstacles):
        assert x.kind == y.kind
        np.testing.assert_array_equal(x.center, y.center)


def test_start_yaw_faces_goal(cfg):
    for seed in range(50):
        lay = sample_layout(cfg, np.random.default_rng(seed))
        d = lay.goal[:2] - lay.start[:2]
        err = (lay.start_yaw - np.arctan2(d[1], d[0]) + np.pi) % (2 * np.pi) - np.pi
        assert abs(err) <= np.deg2rad(cfg.task.start_yaw_noise_deg) + 1e-9


def test_no_contacts_at_spawn(make_env):
    """In the physics engine: after reset the drone and goal are free of obstacles."""
    env = make_env()
    for seed in range(20):
        env.reset(seed=seed)
        drone = int(env.DRONE_IDS[0])
        assert p.getContactPoints(bodyA=drone, physicsClientId=env.CLIENT) == ()
        for oid in env._obstacle_ids:
            assert p.getClosestPoints(drone, oid, distance=0.5, physicsClientId=env.CLIENT) == ()
        assert len(env._obstacle_ids) == len(env.layout.obstacles)

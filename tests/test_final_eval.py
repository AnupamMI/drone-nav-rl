"""Potential-field planner behaviour, layout metrics and final-eval plumbing."""
import pickle

import numpy as np
import pybullet as p
import pytest
import yaml

from baselines.potential_field import PotentialFieldPlanner, PotentialFieldPolicy, load_pf_config
from envs.config import REPO_ROOT, load_env_config
from envs.depth import DepthCamera
from envs.nav_env import DroneNavEnv
from eval.layout_metrics import blocks_straight_path, layout_for_seed
from envs.obstacles import Layout, Obstacle

CFG = load_env_config()
CAM = CFG.camera
MAXR = CAM.max_range


def planner():
    return PotentialFieldPlanner(load_pf_config(), CAM.width, CAM.height, CAM.fov_deg, MAXR,
                                 CFG.observation.goal_scale)


def obs(depth_m: np.ndarray, goal_body=(5.0, 0.0, 0.0)):
    state = np.zeros(7, dtype=np.float32)
    state[:3] = np.asarray(goal_body) / CFG.observation.goal_scale
    return {"depth": (depth_m / MAXR)[None].astype(np.float32), "state": state}


def free():
    return np.full((CAM.height, CAM.width), MAXR, dtype=np.float32)


def test_free_space_flies_at_goal():
    a = planner().act(obs(free()))
    assert a[0] > 0.9 and abs(a[1]) < 1e-6 and abs(a[3]) < 1e-6


def test_turns_towards_goal_on_the_left():
    a = planner().act(obs(free(), goal_body=(0.0, 5.0, 0.0)))
    assert a[3] > 0.5 and a[0] == 0.0   # yaw left (+), no forward until aligned


def test_climbs_towards_goal_altitude():
    assert planner().act(obs(free(), goal_body=(5.0, 0.0, 0.5)))[2] > 0.4


def test_slows_and_steers_away_from_obstacle_ahead():
    d = free()
    w = CAM.width
    d[:, w // 2 - 6: w // 2 + 3] = 0.8          # obstacle ahead, slightly offset to the left
    a = planner().act(obs(d))
    assert a[0] < 0.4                           # slowed down (clearance 0.8 m < slow_dist)
    assert a[3] < 0 or a[1] < 0                 # pushed to the right (away from the obstacle)


def test_frontal_deadlock_turns_to_freer_side():
    d = free()
    w = CAM.width
    d[:, w // 2 - 10: w // 2 + 10] = 0.4        # wall straight ahead, inside stop_dist
    d[:, : w // 2 - 10] = 1.5                   # left side partly blocked too
    a = planner().act(obs(d))
    assert a[0] == 0.0 and a[3] < 0             # stop and turn right (freer side)


def test_ground_rows_are_ignored():
    d = free()
    h = CAM.height
    d[h // 2 + 4:, :] = 0.6                     # ground close below the horizon band
    a = planner().act(obs(d))
    assert a[0] > 0.9


def test_scan_left_columns_are_left_in_rendered_scene():
    """Orientation check against the real renderer: an obstacle at body +y (left)
    must appear in the left image columns and push the drone right."""
    client = p.connect(p.DIRECT)
    try:
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.2, 0.2, 2.0], physicsClientId=client)
        p.createMultiBody(0, col, col, basePosition=[1.2, 0.6, 0.0], physicsClientId=client)
        cam = DepthCamera(CAM)
        z = cam.render(np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), client)
        pl = planner()
        scan = pl.scan(z / MAXR)
        assert scan[pl.left].min() < 1.5 and scan[~pl.left].min() > 4.0
        f_att, f_rep, _ = pl.forces(z / MAXR, np.array([5.0, 0.0, 0.0]))
        assert f_rep[1] < 0                     # repulsion points right (-y)
    finally:
        p.disconnect(client)


def test_planner_factory_picklable_and_runs_in_env():
    env = DroneNavEnv(load_env_config(overrides={"sim": {"max_episode_s": 2.0}}))
    try:
        act = pickle.loads(pickle.dumps(PotentialFieldPolicy(load_pf_config())))(env)
        o, _ = env.reset(seed=0)
        for _ in range(10):
            a = act(o)
            assert a.shape == (4,) and a.dtype == np.float32 and np.all(np.abs(a) <= 1)
            o, *_ = env.step(a)
    finally:
        env.close()


def test_layout_for_seed_matches_env():
    env = DroneNavEnv(load_env_config(REPO_ROOT / "configs" / "env_easy.yaml"))
    try:
        for s in (0, 7, 1_000_000_000, 1_000_001_234):
            env.reset(seed=s)
            lay = layout_for_seed(env.cfg, s)
            np.testing.assert_array_equal(lay.start, env.layout.start)
            np.testing.assert_array_equal(lay.goal, env.layout.goal)
            assert [o.center.tolist() for o in lay.obstacles] == [o.center.tolist() for o in env.layout.obstacles]
    finally:
        env.close()


def test_blocks_straight_path():
    def lay(obstacles):
        return Layout(start=np.array([0.0, 0.0, 1.0]), goal=np.array([6.0, 0.0, 1.0]), start_yaw=0.0,
                      obstacles=obstacles)
    cyl = lambda x, y, r: Obstacle("cylinder", np.array([x, y, 1.0]), np.array([r, r, 1.0]), 0.0)  # noqa: E731
    assert blocks_straight_path(lay([cyl(3.0, 0.2, 0.3)]), margin=0.0)
    assert not blocks_straight_path(lay([cyl(3.0, 1.0, 0.3)]), margin=0.3)
    assert blocks_straight_path(lay([cyl(3.0, 0.55, 0.3)]), margin=0.3)
    assert not blocks_straight_path(lay([cyl(7.0, 0.0, 0.3)]), margin=0.3)   # beyond the goal
    assert not blocks_straight_path(lay([]), margin=0.3)


@pytest.fixture(autouse=True, scope="module")
def _import_final_eval_script():
    """Make scripts/final_eval.py importable as a module for the config test."""
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location("scripts_final_eval", REPO_ROOT / "scripts" / "final_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sys.modules["scripts_final_eval"] = mod
    yield


def test_final_eval_config_checks():
    from scripts_final_eval import validate, wilson

    cfg = yaml.safe_load((REPO_ROOT / "configs" / "eval_final.yaml").read_text())
    validate(cfg)
    bad = yaml.safe_load((REPO_ROOT / "configs" / "eval_final.yaml").read_text())
    bad["seed_sets"]["heldout"]["start"] = 1_000_000_050    # overlaps selection
    with pytest.raises(ValueError, match="overlap"):
        validate(bad)
    bad = yaml.safe_load((REPO_ROOT / "configs" / "eval_final.yaml").read_text())
    bad["seed_sets"]["selection"]["start"] = 5              # inside the training seed range
    with pytest.raises(ValueError, match="training seeds"):
        validate(bad)
    lo, hi = wilson(95, 100)
    assert 0.88 < lo < 0.90 and 0.97 < hi < 0.99
    assert wilson(0, 31)[0] == 0.0 and wilson(31, 31)[1] == pytest.approx(1.0) and wilson(31, 31)[1] <= 1.0

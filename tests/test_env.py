"""DroneNavEnv: spaces, determinism, rewards/info and full episodes."""
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from envs.nav_env import REWARD_TERMS, STATE_DIM


def test_spaces(make_env, cfg):
    env = make_env()
    obs, info = env.reset(seed=0)
    cam = cfg.camera
    assert env.action_space.shape == (4,) and env.action_space.dtype == np.float32
    assert np.all(env.action_space.low == -1) and np.all(env.action_space.high == 1)
    assert obs["depth"].shape == (cam.frame_stack, cam.height, cam.width)
    assert obs["depth"].dtype == np.float32 and obs["state"].dtype == np.float32
    assert obs["state"].shape == (STATE_DIM,)
    assert env.observation_space.contains(obs)
    assert 0.0 <= obs["depth"].min() and obs["depth"].max() <= 1.0


def test_frame_stack(make_env):
    env = make_env(camera={"frame_stack": 3})
    obs, _ = env.reset(seed=0)
    assert obs["depth"].shape[0] == 3
    np.testing.assert_array_equal(obs["depth"][0], obs["depth"][2])  # filled with first frame
    obs, *_ = env.step(np.array([1, 0, 0, 0.5], dtype=np.float32))
    assert env.observation_space.contains(obs)


def test_gymnasium_env_checker(make_env):
    check_env(make_env(), skip_render_check=True)


def _rollout(env, seed, n=40):
    obs, _ = env.reset(seed=seed)
    rng = np.random.default_rng(123)
    traj = [obs]
    rewards = []
    for _ in range(n):
        obs, r, term, trunc, _ = env.step(rng.uniform(-1, 1, 4).astype(np.float32))
        traj.append(obs)
        rewards.append(r)
        if term or trunc:
            break
    return traj, rewards


def test_seed_determinism(make_env):
    noisy = {"camera": {"noise_std_base": 0.02, "dropout_prob": 0.05}}
    a, b = make_env(**noisy), make_env(**noisy)
    ta, ra = _rollout(a, seed=42)
    tb, rb = _rollout(b, seed=42)
    assert ra == rb
    for oa, ob in zip(ta, tb):
        np.testing.assert_array_equal(oa["depth"], ob["depth"])
        np.testing.assert_array_equal(oa["state"], ob["state"])
    # re-seeding the same env reproduces the episode too
    tc, rc = _rollout(a, seed=42)
    assert rc == ra
    # and a different seed gives a different layout
    a.reset(seed=43)
    lay43 = a.layout
    a.reset(seed=42)
    assert not np.allclose(lay43.start, a.layout.start)


def test_reward_terms_sum_to_reward(make_env):
    env = make_env()
    env.reset(seed=1)
    for _ in range(10):
        _, r, term, trunc, info = env.step(env.action_space.sample())
        assert set(info["reward_terms"]) == set(REWARD_TERMS)
        assert r == pytest.approx(sum(info["reward_terms"].values()))
        if term or trunc:
            break


def test_progress_reward_when_flying_to_goal(make_env):
    env = make_env(obstacles={"count_range": [0, 0]}, task={"start_yaw_noise_deg": 0.0})
    env.reset(seed=3)
    total = 0.0
    for _ in range(20):
        _, _, term, _, info = env.step(np.array([1, 0, 0, 0], dtype=np.float32))
        total += info["reward_terms"]["progress"]
        assert not term
    assert total > 0.5  # ~1 m/s for 1 s towards the goal


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_random_episode_terminates(make_env, cfg, seed):
    env = make_env()
    env.reset(seed=seed)
    env.action_space.seed(seed)
    for step in range(env.max_steps + 1):
        _, _, term, trunc, info = env.step(env.action_space.sample())
        if term or trunc:
            break
    assert term or trunc, "episode did not end within max_steps"
    assert info["termination_reason"] in ("success", "collision", "out_of_bounds", "timeout")
    assert trunc == (info["termination_reason"] == "timeout")
    assert step + 1 <= env.max_steps


def test_collision_detected(make_env):
    """Flying straight into a wall of obstacles ends with a collision."""
    env = make_env(
        obstacles={"count_range": [1, 1], "path_bias": 1.0, "path_bias_std": 0.0,
                   "box_fraction": 1.0, "box_half_extent_range": [0.6, 0.6], "height_range": [3.0, 3.0]},
        task={"start_yaw_noise_deg": 0.0},
    )
    for seed in range(10):
        env.reset(seed=seed)
        if env.layout.obstacles:
            break
    assert env.layout.obstacles, "no obstacle placed in 10 seeds"
    for _ in range(env.max_steps):
        _, r, term, trunc, info = env.step(np.array([1, 0, 0, 0], dtype=np.float32))
        if term or trunc:
            break
    assert info["termination_reason"] == "collision" and info["collision_with"] == "obstacle"
    assert info["reward_terms"]["collision"] == -env.cfg.reward.collision


def test_out_of_bounds_detected(make_env):
    env = make_env(obstacles={"count_range": [0, 0]})
    env.reset(seed=0)
    for _ in range(env.max_steps):
        _, _, term, trunc, info = env.step(np.array([0, 0, 1, 0], dtype=np.float32))  # climb
        if term or trunc:
            break
    assert info["termination_reason"] == "out_of_bounds"


def test_success_detected(make_env):
    """A simple goal-seeking controller with no obstacles reaches the goal."""
    env = make_env(obstacles={"count_range": [0, 0]})
    obs, _ = env.reset(seed=5)
    goal_scale = env.cfg.observation.goal_scale
    for _ in range(env.max_steps):
        g = obs["state"][:3] * goal_scale
        yaw_err = np.arctan2(g[1], g[0])
        act = np.array([np.clip(g[0], -1, 1) * (abs(yaw_err) < 0.5), 0.0, np.clip(g[2], -1, 1),
                        np.clip(2 * yaw_err, -1, 1)], dtype=np.float32)
        obs, _, term, trunc, info = env.step(act)
        if term or trunc:
            break
    assert info["termination_reason"] == "success" and info["is_success"]
    assert info["reward_terms"]["success"] == env.cfg.reward.success


def test_hidden_drone_mesh_does_not_change_depth(make_env):
    """The headless speed-up (transparent drone visuals) must not alter observations."""
    import pybullet as p

    env = make_env()
    env.reset(seed=4)
    for _ in range(20):
        env.step(env.action_space.sample())
    hidden = env.camera.render(env.pos[0], env.quat[0], env.CLIENT)
    drone = int(env.DRONE_IDS[0])
    for link in range(-1, p.getNumJoints(drone, physicsClientId=env.CLIENT)):
        p.changeVisualShape(drone, link, rgbaColor=[0.5, 0.5, 0.5, 1.0], physicsClientId=env.CLIENT)
    visible = env.camera.render(env.pos[0], env.quat[0], env.CLIENT)
    np.testing.assert_array_equal(hidden, visible)

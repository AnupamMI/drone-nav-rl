"""Depth-based point-to-point navigation env on gym-pybullet-drones.

A Crazyflie-style quadrotor must fly from a random start to a random goal through
random floor-standing boxes and cylinders, seeing the world through a small
forward-facing depth camera.

Control structure (all rates from config ``sim``):

* the policy acts at ``policy_freq`` (default 20 Hz) with a normalised action
  ``[v_forward, v_lateral, v_vertical, yaw_rate]`` in [-1, 1]^4;
* each action is held for ``pid_freq / policy_freq`` steps of gym-pybullet-drones'
  ``DSLPIDControl`` velocity controller, which runs at ``pid_freq`` (240 Hz);
* physics runs at ``pyb_freq``; depth is rendered once per policy step.

Frames: "body" = yaw-aligned body frame (x forward, y left, z up, gravity-aligned).
The camera itself is rigidly mounted and follows the full attitude.

Observation (``spaces.Dict``):
    depth: (frame_stack, H, W) float32 in [0, 1], metric depth / max_range
    state: (7,) float32 = [goal_body / goal_scale (3),
                           vel_body / vel_scale (3),
                           yaw_rate / yaw_rate_scale (1)]

``info`` always contains ``reward_terms`` (each shaping term for this step),
``distance_to_goal``, ``position``, ``is_success`` and ``termination_reason``
(``None`` while running; then ``success`` | ``collision`` | ``out_of_bounds`` |
``timeout``).
"""
from __future__ import annotations

import contextlib
import io
import time
from collections import deque
from typing import Any

import gymnasium as gym
import numpy as np
import pybullet as p
from gymnasium import spaces

from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.envs.BaseAviary import BaseAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics

from envs.config import EnvConfig, load_env_config
from envs.depth import DepthCamera
from envs.obstacles import Layout, sample_layout, spawn_obstacles

STATE_DIM = 7
ACTION_DIM = 4
REWARD_TERMS = ("progress", "time", "smoothness", "collision", "out_of_bounds", "success")


def _yaw_rot(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _wrap(angle: float) -> float:
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


class DroneNavEnv(BaseAviary):
    """Gymnasium navigation env; see module docstring."""

    metadata = {"render_modes": []}

    def __init__(self, config: EnvConfig | None = None, gui: bool = False):
        self.cfg = config if config is not None else load_env_config()
        sim = self.cfg.sim
        self.camera = DepthCamera(self.cfg.camera)
        self._layout: Layout | None = None
        self._obstacle_ids: list[int] = []
        drone_model = DroneModel(sim.drone_model)
        if drone_model not in (DroneModel.CF2X, DroneModel.CF2P):
            raise ValueError("DSLPIDControl only supports cf2x / cf2p")
        self.ctrl = DSLPIDControl(drone_model=DroneModel.CF2X)
        # BaseAviary prints a block of URDF parameters on construction; keep logs clean
        with contextlib.redirect_stdout(io.StringIO()):
            super().__init__(
                drone_model=drone_model,
                num_drones=1,
                physics=Physics.PYB,
                pyb_freq=sim.pyb_freq,
                ctrl_freq=sim.pid_freq,  # BaseAviary's "control" step = our inner PID step
                gui=gui,
                record=False,
                obstacles=True,          # routes BaseAviary._housekeeping -> our _addObstacles
                user_debug_gui=False,
                vision_attributes=False,
            )
        self.pid_steps_per_action = sim.pid_freq // sim.policy_freq
        self.max_steps = int(round(sim.max_episode_s * sim.policy_freq))
        a = self.cfg.action
        self._action_scale = np.array([a.max_vel_forward, a.max_vel_lateral, a.max_vel_vertical, a.max_yaw_rate])
        self._frames: deque[np.ndarray] = deque(maxlen=self.cfg.camera.frame_stack)
        self.timing = {"physics_s": 0.0, "render_s": 0.0, "policy_steps": 0}

    # ---------------------------------------------------------------- spaces
    def _actionSpace(self) -> spaces.Box:
        return spaces.Box(-1.0, 1.0, shape=(ACTION_DIM,), dtype=np.float32)

    def _observationSpace(self) -> spaces.Dict:
        cam = self.cfg.camera
        return spaces.Dict({
            "depth": spaces.Box(0.0, 1.0, shape=(cam.frame_stack, cam.height, cam.width), dtype=np.float32),
            "state": spaces.Box(-np.inf, np.inf, shape=(STATE_DIM,), dtype=np.float32),
        })

    # ----------------------------------------------------------------- reset
    @property
    def layout(self) -> Layout | None:
        return self._layout

    def _addObstacles(self) -> None:
        """Called by BaseAviary._housekeeping after loading the plane and drone."""
        self._obstacle_ids = spawn_obstacles(self._layout, self.CLIENT) if self._layout else []

    def _housekeeping(self) -> None:
        super()._housekeeping()
        if not self.GUI:
            # The forward camera sits in front of the drone and never sees it, but
            # the TINY renderer still rasterises its detailed cf2.dae mesh, which
            # costs ~4 ms per frame. Fully transparent visuals are skipped; the
            # depth image is bit-identical (see tests/test_env.py) and collisions
            # are unaffected (visual shapes only).
            drone = int(self.DRONE_IDS[0])
            for link in range(-1, p.getNumJoints(drone, physicsClientId=self.CLIENT)):
                p.changeVisualShape(drone, link, rgbaColor=[0, 0, 0, 0], physicsClientId=self.CLIENT)

    # Config parts that only take effect at reset() and may change between episodes
    # (curriculum stages). Everything else fixes spaces, rates or physics.
    EPISODE_KEYS = ("seed", "task", "obstacles")

    def set_episode_config(self, cfg: EnvConfig) -> None:
        """Use ``cfg`` from the next reset() on. Only ``task``, ``obstacles`` and
        ``sim.max_episode_s`` may differ from the current config."""
        if cfg is self.cfg:
            return
        old, new = self.cfg.to_dict(), cfg.to_dict()
        for k in self.EPISODE_KEYS:
            old.pop(k), new.pop(k)
        old["sim"].pop("max_episode_s"), new["sim"].pop("max_episode_s")
        if old != new:
            diff = sorted(k for k in new if new[k] != old[k])
            raise ValueError(f"set_episode_config: sections {diff} differ; only task, obstacles "
                             "and sim.max_episode_s may change between episodes")
        self.cfg = cfg
        self.max_steps = int(round(cfg.sim.max_episode_s * cfg.sim.policy_freq))

    def reset(self, seed: int | None = None, options: dict | None = None):
        gym.Env.reset(self, seed=seed, options=options)  # seeds self.np_random
        self._layout = sample_layout(self.cfg, self.np_random)
        self.INIT_XYZS = self._layout.start.reshape(1, 3)
        self.INIT_RPYS = np.array([[0.0, 0.0, self._layout.start_yaw]])
        p.resetSimulation(physicsClientId=self.CLIENT)
        self._housekeeping()     # loads plane + drone at INIT_XYZS, then obstacles
        self._updateAndStoreKinematicInformation()
        self.ctrl.reset()
        self._yaw_setpoint = self._layout.start_yaw
        self._prev_action = np.zeros(ACTION_DIM)
        self._prev_dist = self._distance_to_goal()
        self._step_count = 0
        self._frames.clear()
        frame = self._render_depth()
        for _ in range(self.cfg.camera.frame_stack):
            self._frames.append(frame)
        info = self._info(dict.fromkeys(REWARD_TERMS, 0.0), None)
        return self._obs(), info

    # ------------------------------------------------------------------ step
    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(ACTION_DIM), -1.0, 1.0)
        cmd = a * self._action_scale
        v_body, yaw_rate = cmd[:3], cmd[3]

        t0 = time.perf_counter()
        contact_with = None
        for _ in range(self.pid_steps_per_action):
            self._yaw_setpoint = _wrap(self._yaw_setpoint + yaw_rate * self.CTRL_TIMESTEP)
            v_world = _yaw_rot(self.rpy[0, 2]) @ v_body
            rpm, _, _ = self.ctrl.computeControl(
                control_timestep=self.CTRL_TIMESTEP,
                cur_pos=self.pos[0], cur_quat=self.quat[0],
                cur_vel=self.vel[0], cur_ang_vel=self.ang_v[0],
                target_pos=self.pos[0],                 # pure velocity tracking
                target_rpy=np.array([0.0, 0.0, self._yaw_setpoint]),
                target_vel=v_world,
            )
            for _ in range(self.PYB_STEPS_PER_CTRL):
                self._physics(rpm, 0)
                p.stepSimulation(physicsClientId=self.CLIENT)
            self.last_clipped_action = rpm.reshape(1, ACTION_DIM)
            self._updateAndStoreKinematicInformation()
            self.step_counter += self.PYB_STEPS_PER_CTRL
            contact_with = self._contact()
            if contact_with is not None:
                break
        t1 = time.perf_counter()
        self._frames.append(self._render_depth())
        self.timing["physics_s"] += t1 - t0
        self.timing["render_s"] += time.perf_counter() - t1
        self.timing["policy_steps"] += 1
        self._step_count += 1

        dist = self._distance_to_goal()
        w = self.cfg.reward
        collided = contact_with is not None
        oob = not collided and self._out_of_bounds()
        success = not (collided or oob) and dist <= self.cfg.task.success_radius
        terms = {
            "progress": w.progress * (self._prev_dist - dist),
            "time": -w.time,
            "smoothness": -w.smoothness * float(np.sum((a - self._prev_action) ** 2)),
            "collision": -w.collision if collided else 0.0,
            "out_of_bounds": -w.out_of_bounds if oob else 0.0,
            "success": w.success if success else 0.0,
        }
        self._prev_dist, self._prev_action = dist, a

        terminated = collided or oob or success
        truncated = not terminated and self._step_count >= self.max_steps
        reason = ("collision" if collided else "out_of_bounds" if oob else "success" if success
                  else "timeout" if truncated else None)
        info = self._info(terms, reason)
        if collided:
            info["collision_with"] = contact_with
        return self._obs(), float(sum(terms.values())), terminated, truncated, info

    # --------------------------------------------------------------- helpers
    def _distance_to_goal(self) -> float:
        return float(np.linalg.norm(self._layout.goal - self.pos[0]))

    def _contact(self) -> str | None:
        """'ground' / 'obstacle' if the drone touches anything, else None."""
        for cp in p.getContactPoints(bodyA=int(self.DRONE_IDS[0]), physicsClientId=self.CLIENT):
            return "ground" if cp[2] == self.PLANE_ID else "obstacle"
        return None

    def _out_of_bounds(self) -> bool:
        half = np.asarray(self.cfg.arena.size_xy) / 2.0
        x, y, z = self.pos[0]
        return bool(abs(x) > half[0] or abs(y) > half[1] or z > self.cfg.arena.height or z < 0.0)

    def _render_depth(self) -> np.ndarray:
        depth_m = self.camera.render(self.pos[0], self.quat[0], self.CLIENT)
        return self.camera.normalize(depth_m, self.np_random)

    def _state_vector(self) -> np.ndarray:
        r_inv = _yaw_rot(self.rpy[0, 2]).T
        o = self.cfg.observation
        goal_body = r_inv @ (self._layout.goal - self.pos[0])
        vel_body = r_inv @ self.vel[0]
        return np.concatenate([
            goal_body / o.goal_scale,
            vel_body / o.vel_scale,
            [self.ang_v[0, 2] / o.yaw_rate_scale],
        ]).astype(np.float32)

    def _obs(self) -> dict[str, np.ndarray]:
        return {"depth": np.stack(self._frames, axis=0), "state": self._state_vector()}

    def _info(self, terms: dict[str, float], reason: str | None) -> dict[str, Any]:
        return {
            "reward_terms": terms,
            "distance_to_goal": self._prev_dist,
            "position": self.pos[0].copy(),
            "yaw": float(self.rpy[0, 2]),
            "step": self._step_count,
            "is_success": reason == "success",
            "termination_reason": reason,
        }

    def render(self):  # noqa: D401 - BaseAviary.render prints text only
        """Not used; depth frames are in the observation, plots come from scripts."""
        return None

    # BaseAviary abstract hooks that our own step()/reset() replace
    def _computeObs(self):
        return None

    def _preprocessAction(self, action):
        raise NotImplementedError("DroneNavEnv.step handles actions directly")

    def _computeReward(self):
        return 0.0

    def _computeTerminated(self):
        return False

    def _computeTruncated(self):
        return False

    def _computeInfo(self):
        return {}

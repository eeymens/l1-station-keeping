"""Phase 10: Gymnasium environment for the spatial tasks (`cr3bp.tasks`).

Same design as `L1StationKeepingEnv` (phases 4-9), in 3-D and for any task:

Observation (14 values; 17 with obs_source="ekf_bias")
    deviation from the reference: [dx, dy, dz] / 1000 km, [vx, vy, vz] / (1 m/s),
    symlog of the position in km and of the velocity in mm/s, and
    (cos, sin) of the reference phase (0, 0 for a point).
    ``obs_source = "ekf"`` feeds the agent the EKF estimate of the deviation
    (`control.periodic.ExtendedKalmanFilter`, default tuning) instead of the
    raw navigation data - the filter of the classical LQG and Floquet-EKF.
    It has no constant-force state, so under SRP its estimate is biased.
    ``obs_source = "ekf_bias"``: the filter of the classical Bias-LQG
    (three random-walk acceleration states, bias_walk_mps2 = 1e-11); the
    agent also sees the estimated constant acceleration / (1e-7 m/s^2).
Action
    a in [-1, 1]^3 (norm clipped to 1), u = u_max |a|^p a/|a|, p = 3.
Reward per control interval (scaled to one day, so it is the phase 4-9 reward)
    dt_days * (1 - w_pos log10(1 + distance / 1 km)) - w_fuel * delta-v [m/s],
    one-off penalty when lost (> 10,000 km from the reference).
Episodes
    start at a random reference phase, a random offset (up to max_offset_km)
    and a small random velocity.
Options
    dr_srp_max   Sun-Earth only: SRP ~ U(0, dr_srp_max) x the default (no
                 eccentricity: see `scripts/29_phase10_compare.py` for why)
    dr_nav       (lo, hi): navigation error factor ~ log-uniform(lo, hi) per episode
"""

import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ..control.periodic import ExtendedKalmanFilter, halo_model, point_model
from ..perturbations import Perturbation
from ..spatial import NoiseModel3D, SpatialSim
from ..tasks import make_task
from .l1_env import symlog


EKF_BIAS_WALK_MPS2 = 1e-11       # the Bias-LQG filter of scripts/27 (fixed bias_walk)
BIAS_SCALE_MPS2 = 1e-7
OBS_DIM = {"raw": 14, "ekf": 14, "ekf_bias": 17}


def spatial_features(rel, phase_angle, system, periodic):
    pos_km = rel[:3] / system.KM
    vel_mps = rel[3:] / system.MPS
    ph = [math.cos(phase_angle), math.sin(phase_angle)] if periodic else [0.0, 0.0]
    return np.concatenate([pos_km / 1000.0, vel_mps, symlog(pos_km), symlog(vel_mps * 1000.0),
                           ph]).astype(np.float32)


class SpatialObs:
    """Observation and action mapping, shared by the env and `SpatialPolicyController`."""

    def __init__(self, env):
        self.env = env
        self.ekf = None
        if env.obs_source in ("ekf", "ekf_bias"):
            t = env.task
            model = (halo_model(t.reference) if t.periodic
                     else point_model(t.system, t.reference.name, t.dt_days / t.system.time_days))
            kw = {"bias_walk_mps2": EKF_BIAS_WALK_MPS2} if env.obs_source == "ekf_bias" else {}
            self.ekf = ExtendedKalmanFilter(model, t.system, t.reference, env.noise,
                                            substep=t.substep, **kw)

    def reset(self, noise=None):
        if self.ekf is not None:
            if noise is not None:
                self._retune(noise)
            self.ekf.reset()

    def _retune(self, noise):
        # the filter is told the navigation accuracy of this episode, like the classical LQG
        self.ekf.R = np.diag([noise.pos_km ** 2] * 3 + [(noise.vel_mps * 1e3) ** 2] * 3) + \
            1e-12 * np.eye(6)

    def observe(self, obs_raw, phase):
        x = obs_raw if self.ekf is None else self.ekf.update(obs_raw, phase)
        t = self.env.task
        ang = 2 * math.pi * phase / t.reference.period if t.periodic else 0.0
        f = spatial_features(x, ang, t.system, t.periodic)
        if self.env.obs_source == "ekf_bias":
            b = self.ekf.bias / t.system.MPS2 / BIAS_SCALE_MPS2
            f = np.concatenate([f, b]).astype(np.float32)
        return f

    def act(self, action):
        a = np.asarray(action, dtype=float)
        n = float(np.linalg.norm(a))
        if n == 0.0:
            u = np.zeros(3)
        else:
            if n > 1.0:
                a, n = a / n, 1.0
            u = a * n ** (self.env.action_power - 1.0) * self.env.u_max
        if self.ekf is not None:
            self.ekf.u_prev = u
        return u


class SpatialStationKeepingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, task="halo-se-l1", episode_days=365, max_offset_km=1000.0,
                 max_vel_mps=0.05, w_pos=0.3, w_fuel=10.0, fail_penalty=100.0,
                 action_power=3.0, obs_source="raw", dr_srp_max=0.0, dr_nav=None, seed=None):
        super().__init__()
        self.task = make_task(task)
        self.task_name = task
        t = self.task
        self.noise = NoiseModel3D()
        self.sim = SpatialSim(t.system, t.reference, t.dt_days, t.substep, self.noise, seed=seed)
        self.obs_source, self.action_power = obs_source, float(action_power)
        self.dr_srp_max = float(dr_srp_max)
        self.dr_nav = None if dr_nav is None else tuple(dr_nav)
        self.episode_steps = int(round(episode_days / t.dt_days))
        self.max_offset_km, self.max_vel_mps = max_offset_km, max_vel_mps
        self.w_pos, self.w_fuel, self.fail_penalty = w_pos, w_fuel, fail_penalty
        self.u_max = t.u_max_mps2 * t.system.MPS2
        self.action_space = spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)
        if obs_source not in OBS_DIM:
            raise ValueError(f"obs_source must be one of {tuple(OBS_DIM)}")
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(OBS_DIM[obs_source],),
                                            dtype=np.float32)
        self.builder = SpatialObs(self)
        self._steps = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.sim.rng = np.random.default_rng(seed)
        rng = self.np_random
        t = self.task
        r = self.max_offset_km * rng.uniform() ** (1 / 3)          # uniform in the ball
        d = rng.normal(size=3)
        offset = r * d / np.linalg.norm(d)
        vel = rng.normal(0.0, self.max_vel_mps / 2, 3)
        phase = rng.uniform(0.0, t.reference.period) if t.periodic else 0.0
        noise = NoiseModel3D()
        if self.dr_nav is not None:
            lo, hi = np.log(self.dr_nav[0]), np.log(self.dr_nav[1])
            noise = noise.nav_scaled(float(np.exp(rng.uniform(lo, hi))))
        self.sim.noise = noise
        if self.dr_srp_max > 0.0:
            p = Perturbation.from_k(rng.uniform(0.0, self.dr_srp_max))
            p.e = 0.0
            self.sim.perturbation = None if p.is_null else p
        obs = self.sim.reset(offset, vel, phase)
        self.builder.reset(noise)
        self._steps = 0
        return self.builder.observe(obs, self.sim.phase), {}

    def step(self, action):
        t = self.task
        S = t.system
        dv_before = self.sim.dv
        obs, failed = self.sim.step(self.builder.act(action))
        self._steps += 1
        dv_mps = (self.sim.dv - dv_before) / S.MPS
        dist = self.sim.distance_km
        reward = t.dt_days * (1.0 - self.w_pos * math.log10(1.0 + dist)) - self.w_fuel * dv_mps
        if failed:
            reward -= self.fail_penalty
        truncated = self._steps >= self.episode_steps
        return (self.builder.observe(obs, self.sim.phase), float(reward), bool(failed),
                truncated, {"distance_km": dist, "dv_mps": dv_mps})


class SpatialPolicyController:
    """Fly a trained policy with `run_episode3` (``controller(obs, phase)``)."""

    def __init__(self, env, predict):
        self.env, self.predict = env, predict
        self.builder = SpatialObs(env)
        self.noise = None

    def reset(self):
        self.builder.reset(self.noise)

    def __call__(self, obs, phase):
        return self.builder.act(self.predict(self.builder.observe(obs, phase)))

"""Phase 10: spatial simulator, halo orbits, periodic controllers, EKF, spatial env."""

import math

import numpy as np
import pytest

from cr3bp.control.station_keeping import NoiseModel, StationKeepingSim
from cr3bp.dynamics import jacobi_constant
from cr3bp.evaluation import perturbation_for
from cr3bp.lagrange import stability
from cr3bp.spatial import (EARTH_MOON, SUN_EARTH, NoiseModel3D, SpatialSim, er3bp_accel3,
                           run_episode3)
from cr3bp.perturbations import er3bp_accel


@pytest.mark.parametrize("k,moon", [(0, 0), (1, 0), (1, 1)])
def test_spatial_sim_reproduces_planar_sim(k, moon):
    p = perturbation_for(k, 3, moon=moon)
    a = StationKeepingSim(noise=NoiseModel.none(), perturbation=p)
    b = SpatialSim(noise=NoiseModel3D.none(), perturbation=p)
    a.reset((150.0, 30.0), (0.001, 0.0))
    b.reset((150.0, 30.0, 0.0), (0.001, 0.0, 0.0))
    u = np.array([3e-9, -1e-9]) * SUN_EARTH.MPS2
    for _ in range(200):
        a.step(u)
        b.step(np.r_[u, 0.0])
    assert np.abs(a.state - b.state[[0, 1, 3, 4]]).max() <= 1e-16 * np.abs(a.state).max()
    assert b.state[2] == 0.0 and b.state[5] == 0.0


def test_spatial_er3bp_reduces_to_planar_in_the_plane():
    args = (0.7, 0.99, 1e-4, 1e-3, -2e-3, SUN_EARTH.mu, 0.0167, 1e-5)
    ax, ay = er3bp_accel(*args, 1e-7, 2e-7, 1.0, 0.3)
    a3 = er3bp_accel3(0.7, 0.99, 1e-4, 0.0, 1e-3, -2e-3, SUN_EARTH.mu, 0.0167, 1e-5,
                      1e-7, 2e-7, 0.0, 1.0, 0.3)
    assert a3[0] == pytest.approx(ax, rel=1e-15) and a3[1] == pytest.approx(ay, rel=1e-15)
    assert a3[2] == 0.0


def test_spatial_er3bp_z_equation_reduces_to_cr3bp():
    from cr3bp.dynamics import rhs
    s = np.array([0.99, 1e-4, 3e-4, 1e-3, -2e-3, 4e-4])
    a = er3bp_accel3(0.3, *s[:5], SUN_EARTH.mu, 0.0, 0.0, 0.0, 0.0, 0.0)
    assert np.allclose(a, rhs(0.0, s, SUN_EARTH.mu)[3:], rtol=1e-13, atol=1e-18)


def test_earth_moon_system():
    S = EARTH_MOON
    assert S.mu == pytest.approx(0.0121506, rel=1e-4)
    assert S.time_days == pytest.approx(4.3425, rel=1e-4)
    l1, l2 = S.point("L1")[0], S.point("L2")[0]
    assert (1 - S.mu - l1) * S.length_km == pytest.approx(58_019, abs=5)
    assert (l2 - 1 + S.mu) * S.length_km == pytest.approx(64_515, abs=5)
    e1 = S.time_days / stability(S.point("L1"), S.mu, spatial=True)["growth_rate"]
    assert e1 == pytest.approx(1.481, abs=2e-3)


@pytest.fixture(scope="module")
def halo():
    from cr3bp.tasks import make_task
    return make_task("halo-se-l1").reference


def test_halo_is_periodic_and_soho_like(halo):
    S = SUN_EARTH
    assert halo.closure < 1e-10
    assert halo.period * S.time_days == pytest.approx(177.87, abs=0.02)
    from scipy.integrate import solve_ivp
    from cr3bp.dynamics import rhs
    t = np.linspace(0.0, halo.period, 2001)
    y = solve_ivp(lambda t, s: rhs(t, s, S.mu), (0, halo.period), halo.s0, method="DOP853",
                  rtol=1e-12, atol=1e-14, t_eval=t).y
    assert np.abs(y[2]).max() * S.length_km == pytest.approx(120_000, rel=1e-5)
    ext = halo.extent_km()
    assert ext["y"] == pytest.approx(665_385, rel=1e-3)
    C = jacobi_constant(y.T, S.mu)
    assert np.ptp(C) < 1e-12


def test_halo_floquet_multipliers(halo):
    lam, efold = halo.floquet()
    assert abs(lam[0]) == pytest.approx(1735.0, rel=1e-3)
    assert abs(lam[0] * lam[-1]) == pytest.approx(1.0, abs=1e-6)    # reciprocal pair
    assert np.allclose(np.abs(lam[1:5]), 1.0, atol=1e-5)               # centre modes
    assert efold == pytest.approx(23.85, abs=0.05)


def test_periodic_lqr_and_floquet_controller(halo):
    from cr3bp.control.periodic import FloquetController, PeriodicLQR, halo_model
    m = halo_model(halo)
    lqr = PeriodicLQR(m, SUN_EARTH, rho=1.0)
    assert lqr.closed_loop < 1e-3                        # monodromy of the closed loop
    fl = FloquetController(m, SUN_EARTH)
    assert fl.closure < 1e-6                             # left Floquet vector is periodic
    assert fl.lambda_u == pytest.approx(1735.0, rel=1e-3)
    # the controller removes exactly the unstable coordinate (gamma = 0)
    x = np.r_[np.array([3.0, -2.0, 1.0]) * SUN_EARTH.KM, np.array([1e-3, 0, 2e-3]) * SUN_EARTH.MPS]
    k = 17
    u = fl(x, k * halo.h)
    x1 = m.Phi[k] @ x + m.Gamma[k] @ u
    assert abs(fl.coordinate(x1, (k + 1) % m.N)) < 1e-9 * abs(fl.coordinate(x, k))


def test_ekf_beats_raw_navigation(halo):
    from cr3bp.control.periodic import ExtendedKalmanFilter, halo_model
    m = halo_model(halo)
    noise = NoiseModel3D()
    sim = SpatialSim(SUN_EARTH, halo, halo.h * SUN_EARTH.time_days, noise=noise, seed=5)
    ekf = ExtendedKalmanFilter(m, SUN_EARTH, halo, noise)
    obs = sim.reset((1.0, 0.0, 0.0), phase=10.0 * halo.h)
    e_raw, e_ekf = [], []
    for i in range(60):
        xh = ekf.update(obs, sim.phase)
        if i > 20:
            e_raw.append(np.linalg.norm(obs[:3] - sim.rel_state[:3]))
            e_ekf.append(np.linalg.norm(xh[:3] - sim.rel_state[:3]))
        ekf.u_prev = np.zeros(3)
        obs, _ = sim.step(np.zeros(3))
    assert np.mean(e_ekf) < 0.5 * np.mean(e_raw)


def test_earth_moon_lqg_holds_point():
    from cr3bp.control.periodic import ExtendedKalmanFilter, Filtered, PeriodicLQR, point_model
    from cr3bp.tasks import make_task
    t = make_task("point-em-l1")
    S = t.system
    m = point_model(S, "L1", t.dt_days / S.time_days)
    c = Filtered(PeriodicLQR(m, S), ExtendedKalmanFilter(m, S, t.reference, NoiseModel3D(),
                                                         substep=t.substep))
    sim = SpatialSim(S, t.reference, t.dt_days, t.substep, NoiseModel3D(), seed=100)
    r = run_episode3(sim, c, days=60)
    assert r["survived"] and r["mean_dist_km"] < 2.0


def test_spatial_env_api():
    pytest.importorskip("gymnasium")
    from cr3bp.envs.spatial_env import SpatialStationKeepingEnv
    for task, obs in (("halo-se-l1", "raw"), ("point-em-l2", "ekf")):
        env = SpatialStationKeepingEnv(task=task, obs_source=obs, episode_days=5)
        o, _ = env.reset(seed=1)
        assert o.shape == (14,) and np.all(np.isfinite(o))
        for _ in range(3):
            o, r, term, trunc, info = env.step(env.action_space.sample())
            assert np.isfinite(r)
        assert (abs(o[12]) + abs(o[13]) > 0) == (task == "halo-se-l1")


def test_planar_env_dr_nav_default_is_unchanged():
    pytest.importorskip("gymnasium")
    from cr3bp.envs import L1StationKeepingEnv
    a = L1StationKeepingEnv(action_type="continuous", dr_k_max=4)
    b = L1StationKeepingEnv(action_type="continuous", dr_k_max=4, dr_nav=None)
    oa, _ = a.reset(seed=3)
    ob, _ = b.reset(seed=3)
    assert np.array_equal(oa, ob)
    c = L1StationKeepingEnv(action_type="continuous", dr_k_max=4, dr_nav=(0.1, 10.0))
    c.reset(seed=3)
    assert c.sim.noise.pos_km != 1.0 and 0.1 <= c.sim.noise.pos_km <= 10.0


def test_ekf_covariance_linearisation_is_adequate():
    """The EKF propagates its covariance with the reference's Phi_k instead of
    relinearising about the estimate; over one interval that changes Phi by
    < 1e-3 (halo, 1000 km off) and < 5e-3 (Earth-Moon L1, 100 km off)."""
    from cr3bp.halo import propagate_stm
    from cr3bp.tasks import make_task
    for name, off, tol in (("halo-se-l1", 1000.0, 1e-3), ("point-em-l1", 100.0, 5e-3)):
        t = make_task(name)
        S = t.system
        h = t.dt_days / S.time_days
        x0 = t.reference.state(90 * h)
        _, P0, _ = propagate_stm(x0, S.mu, h)
        _, P1, _ = propagate_stm(x0 + np.r_[off * S.KM, 0, 0, 0, 0, 0], S.mu, h)
        assert np.abs(P1 - P0).max() / np.abs(P0).max() < tol


def test_spatial_env_ekf_bias_uses_the_bias_lqg_filter():
    """obs_source="ekf_bias" (audit O1): the agent's filter is the Bias-LQG
    filter of scripts/27 (bias_walk 1e-11, told the episode's navigation
    accuracy), and the three extra features are its bias estimate / 1e-7 m/s^2;
    "raw" and "ekf" keep 14 features and the filter without bias states."""
    pytest.importorskip("gymnasium")
    from cr3bp.control.periodic import (ExtendedKalmanFilter, Filtered, PeriodicLQR,
                                        halo_model)
    from cr3bp.envs.spatial_env import SpatialStationKeepingEnv, spatial_features
    from cr3bp.evaluation3 import srp_perturbation
    from cr3bp.tasks import make_task
    for obs in ("raw", "ekf"):
        env = SpatialStationKeepingEnv(task="halo-se-l1", obs_source=obs, episode_days=5)
        assert env.observation_space.shape == (14,)
        assert (env.builder.ekf is None) == (obs == "raw")
        assert obs == "raw" or env.builder.ekf.nb == 0
    env = SpatialStationKeepingEnv(task="halo-se-l1", obs_source="ekf_bias", episode_days=5,
                                   dr_srp_max=2.0, dr_nav=(0.1, 10.0))
    o, _ = env.reset(seed=4)
    assert o.shape == (17,) == env.observation_space.shape and np.all(np.isfinite(o))
    with pytest.raises(ValueError):
        SpatialStationKeepingEnv(task="halo-se-l1", obs_source="ekf2")

    t = make_task("halo-se-l1")
    S = t.system
    m = halo_model(t.reference)
    noise = NoiseModel3D().nav_scaled(3.0)
    # a Bias-LQG exactly as scripts/27 builds it flies; the agent's filter sees the same data
    ref_ekf = ExtendedKalmanFilter(m, S, t.reference, noise, bias_walk_mps2=1e-11,
                                   substep=t.substep)
    ctrl = Filtered(PeriodicLQR(m, S, rho=0.1, r_ref_km=1000), ref_ekf, cancel_bias=True)
    env.builder.reset(noise)
    agent_ekf = env.builder.ekf
    assert agent_ekf.nb == 3 and agent_ekf.qb == ref_ekf.qb and agent_ekf.qa == ref_ekf.qa
    assert np.array_equal(agent_ekf.R, ref_ekf.R)
    sim = SpatialSim(S, t.reference, t.dt_days, t.substep, noise, seed=100,
                     perturbation=srp_perturbation(1.0))
    y = sim.reset((0.0, 0.0, 0.0), np.zeros(3), 0.0)
    for _ in range(150):
        u = ctrl(y, sim.phase)
        f = env.builder.observe(y, sim.phase)
        agent_ekf.u_prev = ref_ekf.u_prev           # the agent's own thrust in the env
        assert np.array_equal(f[:14], spatial_features((ref_ekf.D @ ref_ekf.x)[:6],
                                                       2 * np.pi * sim.phase / t.reference.period,
                                                       S, True))
        assert np.allclose(f[14:], ref_ekf.bias / S.MPS2 / 1e-7, rtol=1e-6, atol=0)
        y, _ = sim.step(u)
    # SRP at k = 1 is ~6e-8 m/s^2: the bias features converge to ~0.6
    assert 0.3 < np.linalg.norm(f[14:]) < 0.9


def test_spatial_er3bp_matches_inertial_two_body_kepler():
    """The pulsating 3-D ER3BP (e = 0.0167) against an independent integration in
    the inertial frame, the primaries on Kepler orbits: 30 days from the halo,
    agreement well below 1 m (audit: 0.8 mm)."""
    from scipy.integrate import solve_ivp
    from cr3bp.perturbations import mean_from_true, true_from_mean
    from cr3bp.spatial import rk4_er3bp3
    from cr3bp.tasks import make_task
    S = SUN_EARTH
    mu, e = S.mu, 0.0167
    xi0 = make_task("halo-se-l1").reference.state(0.0)
    f0 = 0.4
    T = 30.0 / S.time_days                        # mean motion 1: time = mean anomaly
    f1 = true_from_mean(mean_from_true(f0, e) + T, e)
    f1 += 2 * math.pi * round((f0 - f1) / (2 * math.pi))
    xi1 = rk4_er3bp3(tuple(xi0), mu, e, 0.0, 0.0, 0.0, 0.0, f0, f1, 3000)

    def frame(f):
        c, s = math.cos(f), math.sin(f)
        R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        dR = np.array([[-s, -c, 0.0], [c, -s, 0.0], [0.0, 0.0, 0.0]])
        r = (1 - e * e) / (1 + e * c)
        dr = (1 - e * e) * e * s / (1 + e * c) ** 2
        fdot = (1 + e * c) ** 2 / (1 - e * e) ** 1.5
        return R, dR, r, dr, fdot

    R, dR, r, dr, fdot = frame(f0)
    X0 = R @ (r * xi0[:3])
    V0 = fdot * (dR @ (r * xi0[:3]) + R @ (dr * xi0[:3] + r * xi0[3:]))
    M0 = mean_from_true(f0, e)

    def rhs(t, s):
        f = true_from_mean(M0 + t, e)
        rr = (1 - e * e) / (1 + e * math.cos(f))
        u = rr * np.array([math.cos(f), math.sin(f), 0.0])
        d1, d2 = s[:3] + mu * u, s[:3] - (1 - mu) * u
        a = -(1 - mu) * d1 / np.linalg.norm(d1) ** 3 - mu * d2 / np.linalg.norm(d2) ** 3
        return np.r_[s[3:], a]

    sol = solve_ivp(rhs, (0.0, T), np.r_[X0, V0], method="DOP853", rtol=1e-13, atol=1e-15)
    R1, _, r1, _, _ = frame(f1)
    X1 = R1 @ (r1 * np.asarray(xi1[:3]))
    err_km = np.linalg.norm(X1 - sol.y[:3, -1]) / S.KM
    assert err_km < 1e-3                          # 1 m
    assert abs(xi1[2] - xi0[2]) > 1e-6            # the z motion is exercised


def test_envelope_at_flags_the_staircase_region():
    """Beyond the cheapest Pareto design the envelope is that design (staircase rule):
    flagged, because the ratio is then to a more accurate design (a lower bound)."""
    from cr3bp.evaluation3 import envelope_at
    dist, dv = np.array([1.0, 2.0, 4.0]), np.array([3.0, 2.0, 1.0])
    assert envelope_at(dist, dv, 2.0) == envelope_at(dist, dv, 2.0, flag=True)[0]
    assert envelope_at(dist, dv, 3.0, flag=True)[1] is False
    assert envelope_at(dist, dv, 4.0, flag=True) == (1.0, False)
    v, stair = envelope_at(dist, dv, 8.0, flag=True)
    assert v == 1.0 and stair is True
    v, stair = envelope_at(dist, dv, 0.5, flag=True)
    assert np.isnan(v) and stair is False


def test_staircase_starts_at_the_cheapest_pareto_design_not_the_least_accurate():
    """A dominated design less accurate than the cheapest Pareto design does not move
    the staircase region (audit of PR 4: captions said "less accurate than every design")."""
    from cr3bp.evaluation3 import envelope_at
    dist, dv = np.array([1.0, 2.0, 4.0, 10.0]), np.array([3.0, 2.0, 1.0, 5.0])
    v, stair = envelope_at(dist, dv, 6.0, flag=True)
    assert v == 1.0 and stair is True              # 6 km < 10 km, still the staircase


def _script(name):
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.split("_")[0] + "_m", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_bias_lqg_grid_matches_lqr_and_reaches_rho_1e_minus_3():
    """Audit of PR 4, K-A: Bias-LQG is swept over the same r_ref as LQR and a decade
    further in rho, and the committed halo sweep holds exactly these designs."""
    import csv
    from pathlib import Path
    s27 = _script("27_phase10_classical.py")
    des = s27.designs("halo-se-l1")
    lqr_r = {kw["r_ref_km"] for f, kw in des if f == "LQR"}
    bias = [kw for f, kw in des if f == "Bias-LQG"]
    assert {kw["r_ref_km"] for kw in bias} == lqr_r
    assert min(kw["rho"] for kw in bias) <= 1e-3
    assert {kw["bias_walk_mps2"] for kw in bias} == {1e-11, 1e-10}
    assert not [f for f, _ in s27.designs("point-em-l1") if f == "Bias-LQG"]
    path = Path(__file__).resolve().parents[1] / "experiments" / "phase10_classical_halo-se-l1.csv"
    with open(path) as fh:
        got = {r["params"] for r in csv.DictReader(fh) if r["family"] == "Bias-LQG"}
    assert got == {s27.key(kw) for kw in bias}

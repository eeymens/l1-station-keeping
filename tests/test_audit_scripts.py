"""Helpers of the audit scripts 23 (classical thrust vs. the agents' cap) and
24 (LSTM frontier re-check): envelope interpolation, design round-trip, seed
hygiene, and the thrust recorder."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name.split("_")[0] + "_mod",
                                                  ROOT / "scripts" / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def s24():
    pytest.importorskip("stable_baselines3")
    return _load("24_lstm_frontier_check.py")


@pytest.fixture(scope="module")
def s23():
    return _load("23_classical_thrust_limit.py")


def test_lstm_check_seed_sets_are_disjoint_from_test_and_training(s24):
    screen, fresh = set(s24.SCREEN), set(s24.FRESH)
    assert not screen & fresh
    assert not (screen | fresh) & set(range(100, 120))      # test seeds untouched
    assert not (screen | fresh) & set(range(0, 12))         # training seeds


def test_envelope_at_interpolates_log_log_and_ignores_dominated(s24):
    dist = np.array([1.0, 10.0, 5.0, 100.0])
    dv = np.array([4.0, 1.0, 3.0, 0.5])
    dv_dominated = np.r_[dv, 9.0]
    dist_dominated = np.r_[dist, 2.0]           # (2, 9) is dominated by (1, 4)
    for d in (1.0, 3.0, 10.0, 50.0):
        assert s24.envelope_at(dist, dv, d) == pytest.approx(
            s24.envelope_at(dist_dominated, dv_dominated, d))
    assert s24.envelope_at(dist, dv, 10.0) == pytest.approx(1.0)
    mid = 10 ** np.interp(np.log10(20.0), np.log10([10.0, 100.0]), np.log10([1.0, 0.5]))
    assert s24.envelope_at(dist, dv, 20.0) == pytest.approx(mid)
    assert np.isnan(s24.envelope_at(dist, dv, 0.5))           # outside: no extrapolation
    assert np.isnan(s24.envelope_at(dist, dv, 200.0))


def test_screening_rows_round_trip_to_grid_designs(s24):
    grid = s24.designs()
    assert len(grid) == len(set(grid))
    for d in (grid[0], grid[len(grid) // 2], grid[-1]):
        row = {"family": d[0], "r_ref_km": str(d[1]), "rho": str(d[2]),
               "bias_walk_mps2": "" if d[3] is None else str(d[3]),
               "t_int_days": "" if d[4] is None else str(d[4])}
        assert s24.design_from_row(row) == d


def test_lstm_check_bias_lqr_designs_use_the_balanced_solve(s24):
    d = next(d for d in s24.designs() if d[0] == "Bias-LQR")
    assert s24.build(d).riccati_info["method"] == "balanced"


def test_thrust_recorder_records_magnitude_in_mps2(s23):
    from cr3bp.control.station_keeping import MPS2
    rec = s23.Recorder(lambda obs: np.array([3e-7, 4e-7]) * MPS2)
    rec(None)
    assert rec.u == [pytest.approx(5e-7)]


def test_thrust_check_envelope_keeps_only_surviving_pareto_designs(s23):
    rows = [{"mean_dist_km": "1", "dv_mps": "5", "survival": "1"},
            {"mean_dist_km": "2", "dv_mps": "6", "survival": "1"},     # dominated
            {"mean_dist_km": "3", "dv_mps": "2", "survival": "1"},
            {"mean_dist_km": "4", "dv_mps": "1", "survival": "0.95"}]  # lost a seed
    env = s23.envelope(rows)
    assert [r["mean_dist_km"] for r in env] == ["1", "3"]


def test_thrust_check_capped_designs_carry_the_agents_limit(s23):
    from cr3bp.control.station_keeping import MPS2
    r = {"family": "Bias-LQR", "rho": "1", "r_ref_km": "100"}
    assert s23.build(r).u_max is None                       # the sweeps: no cap
    assert s23.build(r, s23.U_MAX).u_max == pytest.approx(s23.U_MAX * MPS2)


def test_thrust_summary_counts_holding_and_recovery_separately(s23, monkeypatch):
    def row(scen, peak, dv_change=0.0, dist_change=0.0):
        return {"comparison": "phase 7 k=1", "scenario": scen, "family": "LQR",
                "peak_thrust_mps2": peak, "share_days_over_limit": 0.0,
                "dv_free_mps": 1.0, "dist_free_km": 1.0, "dv_capped_mps": 1.0,
                "dist_capped_km": 1.0, "survival_capped": 1.0,
                "dv_change": dv_change, "dist_change": dist_change}
    rows = [row("holding", 5e-7), row("holding", 1.2e-6, 1e-4),
            row("acquisition", 3e-4, -0.5, 2.0)]
    monkeypatch.setattr(s23, "recovery_recheck", lambda rows: {})
    s = s23.summarise(rows)
    assert (s["n_holding"], s["n_over_limit_holding"]) == (2, 1)
    assert s["n_over_limit_acquisition"] == 1
    assert s["dv_change_max_abs_holding"] == pytest.approx(1e-4)
    assert s["peak_max_holding_mps2"] == pytest.approx(1.2e-6)

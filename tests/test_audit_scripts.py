"""Helpers of the audit script 24 (LSTM frontier re-check): envelope
interpolation, design round-trip and seed hygiene."""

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

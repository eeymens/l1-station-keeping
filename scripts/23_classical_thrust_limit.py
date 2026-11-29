"""Audit Ö7: do the classical designs actually use more thrust than the RL agents may?

The RL agents' thrust is capped at u_max = 1e-6 m/s^2 (the action map), the
classical designs of phases 7-9 have no cap (u_max = None). This script checks
whether that asymmetry matters in practice. For every comparison the paper
makes, it takes the classical designs on the fuel/accuracy Pareto envelope
(survival 1, all families; these are the designs that bound or dominate the
agents), flies each of them again

    free     exactly as in the sweep (no cap), recording the commanded thrust
    capped   with u_max_mps2 = 1e-6, the agents' limit

and reports the peak commanded thrust, the share of days above the limit and
how much delta-v and mean distance change when the cap is imposed.

Comparisons (CSV, condition, scenario, seeds flown here):
    model_mismatch_classical.csv   k = 0, 0.5, 1, 2, 4   holding, recovery  test 100-119
    moon_classical.csv             Moon, k = 1 + Moon    holding, recovery  test 100-119
    moon_frontier_designs.csv      Moon, k = 1 + Moon    holding            test 100-119
    confirmation_classical.csv     k = 0.5, 1, 2         holding            fresh 200-219
    frontier_search_designs.csv    k = 0.5, 1            holding            fresh 200-219
    k3_final.csv                   k = 1 + Moon          holding            fresh 200-219
(the fresh-seed sets were flown on 100 seeds; 20 are enough to see the thrust.)

Finally it re-checks the one finding the cap could change: in recovery every
RL agent is dominated by a classical design. Each RL recovery case of phases
7-9 and of the Moon sweep (test seeds) is compared with the same envelope
designs, flown free and capped.

Writes experiments/classical_thrust_limit.csv (one row per envelope design and
comparison) and experiments/classical_thrust_limit_summary.json.

Run from the repository root after scripts 12-21 (~1 h on two cores):
    python scripts/23_classical_thrust_limit.py
    python scripts/23_classical_thrust_limit.py --summary-only   # reuse the CSV
"""

import argparse
import csv
import importlib.util
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from cr3bp.control import (BiasLQRController, HarmonicLQRController, LQIController,
                           LQRController)
from cr3bp.control.station_keeping import MPS2, StationKeepingSim, run_episode
from cr3bp.evaluation import SCENARIOS, perturbation_for

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
U_MAX = 1e-6
CLASSES = {"LQR": LQRController, "LQI": LQIController, "Bias-LQR": BiasLQRController,
           "Harmonic-LQR": HarmonicLQRController}
TEST, FRESH = range(100, 120), range(200, 220)
MOON_CONDS = {"Moon": (0.0, 1.0), "k=1 + Moon": (1.0, 1.0)}

_spec = importlib.util.spec_from_file_location("k3", ROOT / "scripts" / "21_k3_tuning_sweep.py")
k3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(k3)


class Recorder:
    """Wraps a controller and records the commanded thrust magnitude [m/s^2]."""

    def __init__(self, ctrl):
        self.ctrl, self.u = ctrl, []

    def reset(self):
        if hasattr(self.ctrl, "reset"):
            self.ctrl.reset()

    def __call__(self, obs):
        u = self.ctrl(obs)
        self.u.append(float(np.hypot(*u)) / MPS2)
        return u


def read(name):
    with open(EXP / name, newline="") as fh:
        return list(csv.DictReader(fh))


def envelope(rows, dist_key="mean_dist_km", dv_key="dv_mps", ok_key="survival"):
    pts = sorted((r for r in rows if float(r[ok_key]) == 1.0),
                 key=lambda r: (float(r[dist_key]), float(r[dv_key])))
    env, best = [], np.inf
    for r in pts:
        if float(r[dv_key]) < best:
            env.append(r)
            best = float(r[dv_key])
    return env


def comparisons():
    """(label, k, moon, scenario, seeds, [design dicts])"""
    out = []
    mm = read("model_mismatch_classical.csv")
    for k in (0.0, 0.5, 1.0, 2.0, 4.0):
        for scen in SCENARIOS:
            sel = [r for r in mm if float(r["k"]) == k and r["scenario"] == scen]
            out.append((f"phase 7 k={k:g}", k, 0.0, scen, TEST, envelope(sel)))
    mo = read("moon_classical.csv")
    for c, (k, m) in MOON_CONDS.items():
        for scen in SCENARIOS:
            sel = [r for r in mo if r["condition"] == c and r["scenario"] == scen]
            out.append((f"Moon sweep {c}", k, m, scen, TEST, envelope(sel)))
    mf = read("moon_frontier_designs.csv")
    for c, (k, m) in MOON_CONDS.items():
        sel = [r for r in mf if r["condition"] == c]
        out.append((f"Moon dense {c}", k, m, "holding", TEST, envelope(sel)))
    cc = read("confirmation_classical.csv")
    for k in (0.5, 1.0, 2.0):
        out.append((f"confirmation k={k:g}", k, 0.0, "holding", FRESH,
                    envelope([r for r in cc if float(r["k"]) == k])))
    fs = read("frontier_search_designs.csv")
    for k in (0.5, 1.0):
        out.append((f"frontier search k={k:g}", k, 0.0, "holding", FRESH,
                    envelope([r for r in fs if float(r["k"]) == k])))
    kf = read("k3_final.csv")
    out.append(("K3 k=1 + Moon", 1.0, 1.0, "holding", FRESH,
                envelope(kf, "fresh_mean_dist_km", "fresh_dv_mps", "fresh_survival")))
    return out


def build(r, u_max=None):
    if "riccati" in r:                                        # K3 design row
        d = k3.design(r["family"], r["r_ref_km"], r["rho"], r["riccati"],
                      float(r["bias_walk_mps2"]), float(r["t_int_days"]))
        ctrl = k3.build(d)
        if u_max is not None:
            ctrl.u_max = u_max * MPS2
        return ctrl
    kw = {"rho": float(r["rho"]), "r_ref_km": float(r["r_ref_km"])}
    if u_max is not None:
        kw["u_max_mps2"] = u_max
    return CLASSES[r["family"]](**kw)


def fly(job):
    label, k, moon, scen, seeds, r = job
    res = {}
    for mode, cap in (("free", None), ("capped", U_MAX)):
        rec = Recorder(build(r, cap))
        dv, dist, ok, peaks, over = [], [], [], [], []
        for s in seeds:
            rec.u = []
            sim = StationKeepingSim(seed=s, perturbation=perturbation_for(k, s, moon=moon))
            e = run_episode(sim, rec, days=365, offset_km=SCENARIOS[scen])
            u = np.array(rec.u)
            dv.append(e["dv_total_mps"])
            dist.append(e["mean_dist_km"])
            ok.append(e["survived"])
            peaks.append(u.max())
            over.append(float((u > U_MAX * (1 + 1e-9)).mean()))
        res[mode] = {"dv": float(np.mean(dv)), "dist": float(np.mean(dist)),
                     "survival": float(np.mean(ok)), "peak": float(np.max(peaks)),
                     "over": float(np.mean(over))}
    f, c = res["free"], res["capped"]
    return {"comparison": label, "scenario": scen, "family": r["family"],
            "r_ref_km": float(r["r_ref_km"]), "rho": float(r["rho"]),
            "riccati": r.get("riccati", ""), "bias_walk_mps2": r.get("bias_walk_mps2", ""),
            "t_int_days": r.get("t_int_days", ""),
            "peak_thrust_mps2": f["peak"], "share_days_over_limit": f["over"],
            "dv_free_mps": f["dv"], "dist_free_km": f["dist"],
            "dv_capped_mps": c["dv"], "dist_capped_km": c["dist"],
            "survival_capped": c["survival"],
            "dv_change": c["dv"] / f["dv"] - 1, "dist_change": c["dist"] / f["dist"] - 1}


RL_RECOVERY = (("model_mismatch.csv", "phase 7"), ("phase8.csv", "phase 8"),
               ("phase9.csv", "phase 9"), ("moon.csv", "Moon sweep"))
CLASSICAL = set(CLASSES)


def recovery_recheck(rows):
    """Is each RL recovery case dominated by an envelope design, free and capped?"""
    out = {}
    for name, tag in RL_RECOVERY:
        cases = [r for r in read(name) if r["scenario"] == "acquisition"
                 and r["family"] not in CLASSICAL
                 and r["train_seed"] not in ("mean", "std", "-1")]
        res = {"n": 0, "dominated_free": 0, "dominated_capped": 0, "lost": []}
        for r in cases:
            label = (f"Moon sweep {r['condition']}" if "condition" in r
                     else f"phase 7 k={float(r['k']):g}")
            cl = [c for c in rows if c["comparison"] == label and c["scenario"] == "acquisition"]
            if not cl:
                continue
            dv, di = float(r["dv_mps"]), float(r["mean_dist_km"])
            free = any(c["dist_free_km"] <= di and c["dv_free_mps"] <= dv for c in cl)
            cap = any(c["survival_capped"] == 1 and c["dist_capped_km"] <= di
                      and c["dv_capped_mps"] <= dv for c in cl)
            res["n"] += 1
            res["dominated_free"] += free
            res["dominated_capped"] += cap
            if free and not cap:
                res["lost"].append(f"{label} {r['family']} seed {r['train_seed']}")
        out[tag] = res
    return out


def summarise(rows):
    over = [r for r in rows if r["peak_thrust_mps2"] > U_MAX * (1 + 1e-9)]
    hold = [r for r in rows if r["scenario"] == "holding"]
    acq = [r for r in rows if r["scenario"] == "acquisition"]
    summ = {"n_designs": len(rows), "n_comparisons": len({(r["comparison"], r["scenario"])
                                                          for r in rows}),
            "n_holding": len(hold), "n_acquisition": len(acq),
            "n_over_limit": len(over),
            "n_over_limit_holding": sum(r["scenario"] == "holding" for r in over),
            "n_over_limit_acquisition": sum(r["scenario"] == "acquisition" for r in over),
            "peak_max_mps2": max(r["peak_thrust_mps2"] for r in rows),
            "peak_max_holding_mps2": max(r["peak_thrust_mps2"] for r in hold),
            "share_days_over_max": max(r["share_days_over_limit"] for r in rows),
            "share_days_over_max_holding": max(r["share_days_over_limit"] for r in hold),
            "dv_change_max_abs": max(abs(r["dv_change"]) for r in rows),
            "dv_change_max_abs_holding": max(abs(r["dv_change"]) for r in hold),
            "dist_change_max_abs_holding": max(abs(r["dist_change"]) for r in hold),
            "dv_change_min_acquisition": min(r["dv_change"] for r in acq),
            "dist_change_median_acquisition": float(np.median([r["dist_change"] for r in acq])),
            "dist_change_max_acquisition": max(r["dist_change"] for r in acq),
            "dist_change_max_abs": max(abs(r["dist_change"]) for r in rows),
            "survival_capped_min": min(r["survival_capped"] for r in rows),
            "recovery_recheck": recovery_recheck(rows),
            "by_comparison": {}}
    for r in rows:
        key = f"{r['comparison']} | {r['scenario']}"
        b = summ["by_comparison"].setdefault(key, {"n": 0, "n_over": 0, "peak_max": 0.0,
                                                   "dv_change_max_abs": 0.0})
        b["n"] += 1
        b["n_over"] += r["peak_thrust_mps2"] > U_MAX * (1 + 1e-9)
        b["peak_max"] = max(b["peak_max"], r["peak_thrust_mps2"])
        b["dv_change_max_abs"] = max(b["dv_change_max_abs"], abs(r["dv_change"]))
    return summ


def read_rows():
    num = lambda v: float(v) if v not in ("",) else v  # noqa: E731
    keep = {"comparison", "scenario", "family", "riccati"}
    return [{k: (v if k in keep else num(v)) for k, v in r.items()}
            for r in read("classical_thrust_limit.csv")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary-only", action="store_true",
                    help="recompute the summary from experiments/classical_thrust_limit.csv")
    args = ap.parse_args()
    if args.summary_only:
        rows = read_rows()
    else:
        jobs = [(label, k, moon, scen, seeds, r)
                for label, k, moon, scen, seeds, env in comparisons() for r in env]
        print(f"{len(jobs)} envelope designs, flown free and capped at {U_MAX:g} m/s^2",
              flush=True)
        with Pool(2) as pool:
            rows = pool.map(fly, jobs, chunksize=2)
        with open(EXP / "classical_thrust_limit.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
    summ = summarise(rows)
    (EXP / "classical_thrust_limit_summary.json").write_text(json.dumps(summ, indent=1) + "\n")
    for key, b in summ["by_comparison"].items():
        print(f"{key:<40} {b['n']:>3} designs, {b['n_over']:>3} over the limit, "
              f"peak {b['peak_max']:.2e} m/s^2, |d dv| <= {b['dv_change_max_abs']:.2%}")
    print(json.dumps({k: v for k, v in summ.items() if k != "by_comparison"}, indent=1))
    print("Saved experiments/classical_thrust_limit.csv, "
          "experiments/classical_thrust_limit_summary.json")


if __name__ == "__main__":
    main()

"""Phase 10: how does the RL-vs-classical comparison depend on the navigation error?

Phases 3-9 used one navigation error (1 km, 1 mm/s per axis). Here it is
scaled by f = 0.1, 0.3, 1, 3, 10 (planar Sun-Earth L1, realistic mismatch
k = 1, the phase 7-9 setting), and every controller is flown on the same
test seeds 100-119 (holding + acquisition) at each f:

    LQR        on the raw navigation data (rho x r_ref grid)
    Bias-LQR   Kalman filter (state + constant force) + LQR, told the navigation
               accuracy f; rho x r_ref x bias-walk grid. This is the planar LQG
               with disturbance estimation.
    DR-PPO, RES-PPO, LSTM-PPO   the phase 7-9 agents, trained at f = 1 only
    DRN-PPO    DR-PPO retrained with f ~ log-uniform(0.1, 10) per episode (CI,
               .github/workflows/train-phase10.yml)

Comparison per agent and f: delta-v / (classical envelope at the agent's
accuracy), as in scripts/14 and 24; "dominated" if a classical design is
both cheaper and at least as accurate.

Writes experiments/nav_noise_classical.csv, nav_noise_agents.csv and
nav_noise.csv (comparison). ~40 min on two cores.
    python scripts/28_nav_noise.py
    python scripts/28_nav_noise.py --reuse-classical
"""

import argparse
import csv
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from cr3bp.control import BiasLQRController, LQRController
from cr3bp.control.station_keeping import NoiseModel
from cr3bp.evaluation import TEST_SEEDS, evaluate
from cr3bp.evaluation3 import envelope_at
from cr3bp.training import load_policy

ROOT = Path(__file__).resolve().parents[1]
NAVS = (0.1, 0.3, 1.0, 3.0, 10.0)
K = 1.0
RHOS = np.logspace(-3, 4, 11)
RREFS = (10.0, 100.0, 1000.0)
WALKS = (2e-10, 2e-9)
AGENTS = {"DR-PPO": "ppo_dr_s{}", "RES-PPO": "ppo_res_s{}", "LSTM-PPO": "ppo_lstm_s{}",
          "DRN-PPO": "ppo_drn_s{}"}


def noise_at(f):
    n = NoiseModel()
    return NoiseModel(n.pos_km * f, n.vel_mps * f, n.thrust_mag_frac, n.thrust_angle_deg,
                      n.disturbance_mps2)


def designs():
    out = [("LQR", {"rho": r, "r_ref_km": rr}) for rr in RREFS for r in RHOS]
    out += [("Bias-LQR", {"rho": r, "r_ref_km": rr, "bias_walk_mps2": w})
            for w in WALKS for rr in RREFS for r in RHOS]
    return out


def mean_rows(rows):
    out = {}
    for sc in ("holding", "acquisition"):
        sel = [r for r in rows if r["scenario"] == sc]
        out[sc] = {c: float(np.mean([r[c] for r in sel]))
                   for c in ("survived", "dv_mps", "mean_dist_km")}
    return out


def run_design(job):
    f, fam, kw = job
    noise = noise_at(f)
    c = (LQRController(**kw) if fam == "LQR"
         else BiasLQRController(noise=noise, **kw))
    return job, mean_rows(evaluate(c, seeds=TEST_SEEDS, noise=noise, perturbation_k=K))


def _one_thread():
    import torch
    torch.set_num_threads(1)


def run_agent(job):
    f, fam, name = job
    ctrl = load_policy(ROOT / "models", name)[1]
    return job, mean_rows(evaluate(ctrl, seeds=TEST_SEEDS, noise=noise_at(f), perturbation_k=K))


def write(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def read(path):
    with open(path) as fh:
        return [{k: (float(v) if k not in ("family", "params", "scenario", "model") else v)
                 for k, v in r.items()} for r in csv.DictReader(fh)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse-classical", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--families", default="",
                    help="with --reuse-classical: fly only these agent families (comma-"
                         "separated) and keep the other rows of nav_noise_agents.csv")
    ap.add_argument("--compare-only", action="store_true",
                    help="fly nothing: recompute nav_noise.csv from nav_noise_agents.csv and "
                         "nav_noise_classical.csv")
    args = ap.parse_args()
    exp = ROOT / "experiments"
    if args.reuse_classical or args.compare_only:
        classical = read(exp / "nav_noise_classical.csv")
    else:
        jobs = [(f, fam, kw) for f in NAVS for fam, kw in designs()]
        print(f"{len(jobs)} classical jobs", flush=True)
        with Pool(args.workers) as pool:
            res = pool.map(run_design, jobs, chunksize=4)
        classical = []
        for (f, fam, kw), m in res:
            for sc, v in m.items():
                classical.append({"nav": f, "family": fam,
                                  "params": ";".join(f"{a}={b:g}" for a, b in kw.items()),
                                  "scenario": sc, "survival": v["survived"],
                                  "dv_mps": v["dv_mps"], "mean_dist_km": v["mean_dist_km"]})
        write(exp / "nav_noise_classical.csv", classical)

    if args.compare_only:
        agents = read(exp / "nav_noise_agents.csv")
    else:
        agents = fly_agents(args, exp)
    compare(agents, classical, exp)


def fly_agents(args, exp):
    only = [f for f in args.families.split(",") if f]
    jobs = [(f, fam, pat.format(s)) for f in NAVS for fam, pat in AGENTS.items()
            for s in range(5) if not only or fam in only]
    missing = [j[2] for j in jobs if not (ROOT / "models" / f"{j[2]}.zip").exists()]
    if missing:
        raise SystemExit(f"missing models: {sorted(set(missing))}")
    with Pool(args.workers, initializer=_one_thread) as pool:
        res = pool.map(run_agent, jobs)
    agents = []
    if only:
        agents = [r for r in read(exp / "nav_noise_agents.csv") if r["family"] not in only]
    for (f, fam, name), m in res:
        for sc, v in m.items():
            agents.append({"nav": f, "family": fam, "model": name, "scenario": sc,
                           "survival": v["survived"], "dv_mps": v["dv_mps"],
                           "mean_dist_km": v["mean_dist_km"]})
    write(exp / "nav_noise_agents.csv", agents)
    return agents


def compare(agents, classical, exp):
    out = []
    for a in agents:
        pts = [c for c in classical if c["nav"] == a["nav"] and c["scenario"] == a["scenario"]
               and c["survival"] == 1.0]
        for fams, tag in ((("LQR", "Bias-LQR"), "all"), (("LQR",), "lqr")):
            sel = [c for c in pts if c["family"] in fams]
            d = np.array([c["mean_dist_km"] for c in sel])
            v = np.array([c["dv_mps"] for c in sel])
            a[f"ratio_{tag}"] = (a["dv_mps"] / envelope_at(d, v, a["mean_dist_km"]) if a["survival"] == 1.0 else float("nan"))
            a[f"dominated_{tag}"] = float(a["survival"] < 1.0 or bool(
                np.any((d <= a["mean_dist_km"]) & (v <= a["dv_mps"]))))
        for tag in ("all", "lqr"):
            # beyond the least accurate design of that envelope (staircase rule): a
            # ratio there only says "not dominated", so it is flagged
            sel = [c for c in pts if c["family"] in ({"all": ("LQR", "Bias-LQR"),
                                                     "lqr": ("LQR",)}[tag])]
            a[f"staircase_{tag}"] = float(envelope_at(
                np.array([c["mean_dist_km"] for c in sel]),
                np.array([c["dv_mps"] for c in sel]), a["mean_dist_km"], flag=True)[1])
        out.append(a)
    write(exp / "nav_noise.csv", out)
    for f in NAVS:
        for fam in AGENTS:
            sel = [o for o in out if o["nav"] == f and o["family"] == fam
                   and o["scenario"] == "holding"]
            if sel:
                r = [o["ratio_all"] for o in sel]
                print(f"f={f:<4g} {fam:9s} hold: x envelope {np.nanmin(r):.3f}-{np.nanmax(r):.3f}"
                      f"  dominated {sum(o['dominated_all'] for o in sel):.0f}/{len(sel)}"
                      f"  x LQR-only envelope {np.nanmin([o['ratio_lqr'] for o in sel]):.3f}-"
                      f"{np.nanmax([o['ratio_lqr'] for o in sel]):.3f}")


if __name__ == "__main__":
    main()

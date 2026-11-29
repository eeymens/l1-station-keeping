"""Audit Ö2 / Ö11: does LSTM-PPO really reach the classical frontier under SRP?

Phase 9 (scripts/16) found LSTM-PPO undominated in 14 of 20 holding cases with
SRP, against the 345 phase-7 designs on the test seeds (100-119). The audit
re-checked it on fresh seeds against a much denser classical set and found it
held only at k >= 1. This script repeats that check with clean seed hygiene
and bootstrap intervals, at k = 0.5, 1 and 2 (holding):

1. Screening (seeds 310-319, used nowhere else). The five LSTM agents fly the
   screening seeds; their distances set the search region. A dense grid is
   screened there:
       Bias-LQR  r_ref 10-1000 km (11, log) x rho 1e-3-1e4 (41, log)
                 x filter random walk sigma_d in {2e-11, 1e-10, 2e-10, 1e-9, 5e-9}
                 m/s^2 (balanced Riccati solve)
       LQI       r_ref (11) x rho (41) x integral time {15, 60, 240} days
   The designs kept are those within 2 % of the screening envelope (fuel at
   equal distance) whose screening distance lies within a factor 3 of the
   agents' range. Neither the test seeds nor the fresh seeds are looked at.
2. Final (fresh seeds 200-299). The kept designs and the agents fly the fresh
   seeds. They are compared together with the 1,710 Bias-LQR and LQI designs
   of scripts/14 (same seeds, per-seed results from
   experiments/confirmation_perseed.csv.gz).
3. Per agent and k: envelope ratio (agent delta-v / classical envelope at the
   agent's distance, log-log interpolation), dominated or not, a paired
   bootstrap over the 100 seeds (2,000 resamples) of the envelope ratio (95 %
   interval) and the share of resamples in which no design dominates.

Writes experiments/lstm_check_screen.csv, lstm_check_final.csv (designs),
lstm_check_agents.csv (one row per agent and k) and lstm_check_run.json.

Run from the repository root after scripts/14 (~1 h on two cores; screening
~50 min, final ~15 min):
    python scripts/24_lstm_frontier_check.py
    python scripts/24_lstm_frontier_check.py --reuse-screen   # keep the saved screening
"""

import argparse
import csv
import gzip
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from cr3bp.control import BiasLQRController, LQIController
from cr3bp.evaluation import SCENARIOS, evaluate
from cr3bp.training import load_policy

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
KS = (0.5, 1.0, 2.0)
SCREEN, FRESH = range(310, 320), range(200, 300)
HOLD = {"holding": SCENARIOS["holding"]}
AGENTS = [f"ppo_lstm_s{s}" for s in range(5)]
R_REFS = np.logspace(1, 3, 11)
RHOS = np.logspace(-3, 4, 41)
BIAS_WALKS = (2e-11, 1e-10, 2e-10, 1e-9, 5e-9)
T_INTS = (15.0, 60.0, 240.0)
MARGIN = 0.02
REGION = 3.0
N_BOOT = 2000


def designs():
    # unused parameters are None, not NaN: the tuples are dict keys across processes
    out = [("Bias-LQR", float(r), float(p), b, None)
           for r in R_REFS for p in RHOS for b in BIAS_WALKS]
    out += [("LQI", float(r), float(p), None, t)
            for r in R_REFS for p in RHOS for t in T_INTS]
    return out


def build(d):
    fam, r, p, b, t = d
    if fam == "Bias-LQR":
        return BiasLQRController(rho=p, r_ref_km=r, bias_walk_mps2=b, riccati="balanced")
    return LQIController(rho=p, r_ref_km=r, t_int_days=t)


def per_seed(rows):
    return np.array([[r["survived"], r["dv_mps"], r["mean_dist_km"]] for r in rows], float)


def fly_design(job):
    k, d, seeds = job
    return (k, d), per_seed(evaluate(build(d), scenarios=HOLD, seeds=seeds, perturbation_k=k))


def fly_agent(job):
    k, name, seeds = job
    return (k, name), per_seed(evaluate(load_policy(ROOT / "models", name)[1], scenarios=HOLD,
                                        seeds=seeds, perturbation_k=k))


def envelope_at(dist, dvs, d):
    """Pareto envelope of (dist, dv), log-log interpolated at d (NaN outside)."""
    order = np.lexsort((dvs, dist))
    x, y, best = [], [], np.inf
    for i in order:
        if dvs[i] < best:
            x.append(dist[i])
            y.append(dvs[i])
            best = dvs[i]
    lx, x, y = np.log10(d), np.log10(x), np.log10(y)
    if lx < x[0] or lx > x[-1]:
        return np.nan
    return 10 ** np.interp(lx, x, y)


def load_confirmation():
    """Per-seed results of the scripts/14 designs: {k: (DV, DI, OK)} arrays (designs, seeds)."""
    out = {}
    with gzip.open(EXP / "confirmation_perseed.csv.gz", "rt", newline="") as fh:
        rows = list(csv.DictReader(fh))
    for k in KS:
        by = {}
        for r in rows:
            if float(r["k"]) == k:
                by.setdefault((r["family"], r["r_ref_km"], r["rho"]), {})[int(r["seed"])] = r
        keys = sorted(by)
        DV = np.array([[float(by[j][s]["dv_mps"]) for s in FRESH] for j in keys])
        DI = np.array([[float(by[j][s]["mean_dist_km"]) for s in FRESH] for j in keys])
        OK = np.array([[int(by[j][s]["survived"]) for s in FRESH] for j in keys], bool)
        out[k] = (DV, DI, OK)
    return out


def screen(grid):
    print(f"Screening {len(grid)} designs x {len(KS)} k on seeds "
          f"{SCREEN.start}-{SCREEN.stop - 1}", flush=True)
    with Pool(2) as pool:
        ag_s = dict(pool.map(fly_agent, [(k, a, SCREEN) for k in KS for a in AGENTS]))
        scr = dict(pool.map(fly_design, [(k, d, SCREEN) for k in KS for d in grid],
                            chunksize=16))
    keep, screen_rows = {}, []
    for k in KS:
        keys = [d for d in grid if scr[(k, d)][:, 0].all()]
        dv = np.array([scr[(k, d)][:, 1].mean() for d in keys])
        di = np.array([scr[(k, d)][:, 2].mean() for d in keys])
        adi = [ag_s[(k, a)][:, 2].mean() for a in AGENTS]
        lo, hi = min(adi) / REGION, max(adi) * REGION
        keep[k] = []
        for d, v, x in zip(keys, dv, di):
            ratio = v / envelope_at(di, dv, x)
            kept = bool(lo <= x <= hi and ratio <= 1 + MARGIN)
            screen_rows.append({"k": k, "family": d[0], "r_ref_km": d[1], "rho": d[2],
                                "bias_walk_mps2": "" if d[3] is None else d[3],
                                "t_int_days": "" if d[4] is None else d[4], "dv_mps": v,
                                "mean_dist_km": x, "screen_ratio": ratio, "kept": int(kept)})
            if kept:
                keep[k].append(d)
        print(f"k = {k:g}: agents at {min(adi):.2f}-{max(adi):.2f} km on the screening seeds; "
              f"{len(keep[k])} of {len(keys)} designs kept", flush=True)
    with open(EXP / "lstm_check_screen.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=screen_rows[0].keys())
        w.writeheader()
        w.writerows(screen_rows)
    return keep


def read_screen():
    """The kept designs of a saved screening (experiments/lstm_check_screen.csv)."""
    keep = {k: [] for k in KS}
    with open(EXP / "lstm_check_screen.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            if int(r["kept"]):
                keep[float(r["k"])].append(design_from_row(r))
    return keep


def design_from_row(r):
    b, t = r["bias_walk_mps2"], r["t_int_days"]
    return (r["family"], float(r["r_ref_km"]), float(r["rho"]),
            float(b) if b else None, float(t) if t else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse-screen", action="store_true",
                    help="take the kept designs from experiments/lstm_check_screen.csv")
    args = ap.parse_args()
    t0 = time.time()
    grid = designs()
    keep = read_screen() if args.reuse_screen else screen(grid)
    t_screen = time.time() - t0

    t1 = time.time()
    with Pool(2) as pool:
        fin = dict(pool.map(fly_design, [(k, d, FRESH) for k in KS for d in keep[k]],
                            chunksize=4))
        ag = dict(pool.map(fly_agent, [(k, a, FRESH) for k in KS for a in AGENTS]))
    t_final = time.time() - t1
    with open(EXP / "lstm_check_final.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["k", "family", "r_ref_km", "rho", "bias_walk_mps2", "t_int_days",
                    "survival", "dv_mps", "mean_dist_km"])
        for (k, d), per in fin.items():
            w.writerow([k, *["" if v is None else v for v in d],
                        per[:, 0].mean(), per[:, 1].mean(), per[:, 2].mean()])

    conf = load_confirmation()
    rng = np.random.default_rng(24)
    out = []
    for k in KS:
        DV0, DI0, OK0 = conf[k]
        dense = [fin[(k, d)] for d in keep[k]]
        DV = np.vstack([DV0] + [p[None, :, 1] for p in dense])
        DI = np.vstack([DI0] + [p[None, :, 2] for p in dense])
        OK = np.r_[OK0.all(1), [p[:, 0].all() for p in dense]]
        DV, DI = DV[OK], DI[OK]
        boots = rng.integers(0, len(FRESH), (N_BOOT, len(FRESH)))
        for s, name in enumerate(AGENTS):
            a = ag[(k, name)]
            adv, adi = a[:, 1], a[:, 2]
            cdv, cdi = DV.mean(1), DI.mean(1)
            ratio = adv.mean() / envelope_at(cdi, cdv, adi.mean())
            dom = bool(np.any((cdi <= adi.mean()) & (cdv <= adv.mean())))
            br, bnd = [], []
            for b in boots:
                bdv, bdi = DV[:, b].mean(1), DI[:, b].mean(1)
                m_dv, m_di = adv[b].mean(), adi[b].mean()
                br.append(m_dv / envelope_at(bdi, bdv, m_di))
                bnd.append(not np.any((bdi <= m_di) & (bdv <= m_dv)))
            br = np.array(br)
            br = br[np.isfinite(br)]
            lo, hi = np.percentile(br, [2.5, 97.5])
            out.append({"k": k, "model": name, "train_seed": s,
                        "survival": a[:, 0].mean(), "dv_mps": adv.mean(),
                        "mean_dist_km": adi.mean(), "envelope_ratio": ratio,
                        "ci_low": lo, "ci_high": hi, "p_not_dominated": float(np.mean(bnd)),
                        "dominated": float(dom), "n_designs": int(len(cdv)),
                        "n_dense": len(keep[k])})
            print(f"k = {k:g} {name}: {adv.mean():.3f} m/s at {adi.mean():.2f} km, x envelope "
                  f"{ratio:.4f} [{lo:.4f}, {hi:.4f}], dominated {dom}, "
                  f"P(not dominated) {np.mean(bnd):.2f}", flush=True)
    with open(EXP / "lstm_check_agents.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=out[0].keys())
        w.writeheader()
        w.writerows(out)
    (EXP / "lstm_check_run.json").write_text(json.dumps({
        "screen_seeds": [SCREEN.start, SCREEN.stop - 1],
        "fresh_seeds": [FRESH.start, FRESH.stop - 1], "ks": KS,
        "n_grid_per_k": len(grid), "kept_per_k": {str(k): len(keep[k]) for k in KS},
        "n_confirmation_designs_per_k": int(conf[KS[0]][0].shape[0]),
        "margin": MARGIN, "region_factor": REGION, "n_boot": N_BOOT,
        "bias_walks_mps2": BIAS_WALKS, "t_int_days": T_INTS,
        "screen_minutes": t_screen / 60,
        "screen_reused": args.reuse_screen, "final_minutes": t_final / 60}, indent=1) + "\n")
    print("Saved experiments/lstm_check_*.csv, experiments/lstm_check_run.json")


if __name__ == "__main__":
    main()

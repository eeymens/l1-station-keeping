"""Phase 10: rare expensive episodes of the Earth-Moon EKF agents on fresh seeds.

On the fresh seeds 200-299 (holding) one Earth-Moon L2 agent's mean delta-v
was several times its test-seed value although it never lost the spacecraft.
This script flies every Earth-Moon agent (raw and EKF) there again and writes
the per-agent median, mean, number of episodes above ten times the median,
and the largest episode, so the tail is reported and not hidden in a mean.

Writes experiments/phase10_tails.csv (~15 min on two cores).

    --extended   (audit O5) the same statistics on the same fresh seeds for the
                 halo agents (k = 0 and 1) and for every near-envelope classical
                 design of scripts/29 (all three tasks), read from the fresh-seed
                 cache of scripts/29 (run its --fresh-same-info first)
                 -> experiments/phase10_tails_extended.csv
"""

import argparse
import csv
import importlib.util
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from cr3bp.evaluation3 import FRESH_SEEDS, evaluate3

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("c29", ROOT / "scripts" / "29_phase10_compare.py")
c29 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(c29)
AGENTS = [f"ppo_{f}_s{s}" for f in ("em1", "em1ekf", "em2", "em2ekf") for s in range(5)]


def fly(name):
    env, ctrl = c29.load_agent(name)
    rows = evaluate3(env.task, ctrl, seeds=FRESH_SEEDS, scen=("holding",))
    dv = np.array([r["dv_mps"] for r in rows])
    med = float(np.median(dv))
    worst = int(np.argmax(dv))
    return {"model": name, "median_dv_mps": med, "mean_dv_mps": float(dv.mean()),
            "n_above_10x_median": int((dv > 10.0 * med).sum()), "max_dv_mps": float(dv.max()),
            "max_over_median": float(dv.max() / med),
            "worst_episode_max_dist_km": float(rows[worst]["max_dist_km"]),
            "max_dist_km": float(max(r["max_dist_km"] for r in rows)), "n": len(rows)}


def tail_stats(per_seed):
    seeds = sorted(per_seed)
    dv = np.array([per_seed[s][1] for s in seeds])
    med = float(np.median(dv))
    worst = int(np.argmax(dv))
    return {"median_dv_mps": med, "mean_dv_mps": float(dv.mean()),
            "n_above_10x_median": int((dv > 10.0 * med).sum()), "max_dv_mps": float(dv.max()),
            "max_over_median": float(dv.max() / med),
            "worst_episode_max_dist_km": float(per_seed[seeds[worst]][3]),
            "max_dist_km": float(max(per_seed[s][3] for s in seeds)),
            "survival": float(np.mean([per_seed[s][0] for s in seeds])), "n": len(seeds)}


def extended():
    cache = c29.load_cache()
    near = {}
    out = []
    for (kind, task, k, sc, name), per_seed in sorted(cache.items()):
        if sc != "holding" or len(per_seed) < len(FRESH_SEEDS):
            continue
        if kind == "agent" and not (name.startswith("ppo_halo") and not name.endswith("_final")):
            continue
        if kind == "design":
            if (task, k) not in near:
                near[(task, k)] = set(c29.near_envelope(c29.read_perseed(task)[(k, "holding")]))
            if tuple(name.split("|")) not in near[(task, k)]:
                continue
        out.append({"kind": kind, "task": task, "k_srp": k, "name": name,
                    **tail_stats(per_seed)})
    with open(ROOT / "experiments" / "phase10_tails_extended.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=out[0].keys())
        w.writeheader()
        w.writerows(out)
    for kind in ("agent", "design"):
        sel = [r for r in out if r["kind"] == kind]
        print(kind, len(sel), "max/median up to", max(r["max_over_median"] for r in sel),
              "with >10x median:", sum(r["n_above_10x_median"] > 0 for r in sel), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extended", action="store_true")
    if ap.parse_args().extended:
        return extended()
    with Pool(2, initializer=c29._one_thread) as pool:
        out = pool.map(fly, AGENTS)
    with open(ROOT / "experiments" / "phase10_tails.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=out[0].keys())
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(r, flush=True)


if __name__ == "__main__":
    main()

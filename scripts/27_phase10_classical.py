"""Phase 10: classical design sweeps on the spatial tasks (halo, Earth-Moon L1/L2).

Families (all in `cr3bp.control.periodic`), each over a grid of its knobs:
    LQR          periodic LQR on the raw navigation data (rho x r_ref)
    LQG          EKF (q_scale) + periodic LQR (rho x r_ref)
    Bias-LQG     EKF with constant-force states (bias walk) + LQR + cancel the
                 estimated force (halo only: SRP is the only constant force);
                 rho x r_ref (10, 100, 1000 km, as LQR) x bias walk
    Floquet      cancel the unstable Floquet mode only (gamma x dead band)
    Floquet-EKF  the same on the EKF estimate

Every design flies holding + acquisition on the test seeds 100-119, at each
SRP level of the task (halo: k_srp = 0, 1; Earth-Moon: none). Per-seed results
go to experiments/phase10_classical_<task>_perseed.csv.gz, means to
experiments/phase10_classical_<task>.csv (one pair per task). ~45 min on two cores.

    python scripts/27_phase10_classical.py                 # all tasks
    python scripts/27_phase10_classical.py --task halo-se-l1
"""

import argparse
import csv
import gzip
import io
import itertools
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from cr3bp.control.periodic import (ExtendedKalmanFilter, Filtered, FloquetController,
                                    PeriodicLQR, halo_model, point_model)
from cr3bp.evaluation3 import TEST_SEEDS, evaluate3, factory
from cr3bp.tasks import TASKS, make_task

ROOT = Path(__file__).resolve().parents[1]
RHOS = np.logspace(-2, 6, 9)
#: Bias-LQG (audit of PR 4, K-A): the same r_ref values as LQR and one more decade
#: of rho, because its most accurate design sat at the edge of the first grid
#: (r_ref = 1000 km only, rho >= 0.01)
BIAS_RHOS = np.logspace(-3, 6, 10)
BIAS_R_REFS = (10.0, 100.0, 1000.0)
GAMMAS = (0.0, 0.5, 0.8, 0.95)
K_SRP = {"halo-se-l1": (0.0, 1.0), "point-em-l1": (0.0,), "point-em-l2": (0.0,)}


def designs(task_name):
    out = [("LQR", {"rho": r, "r_ref_km": rr}) for rr in (10.0, 100.0, 1000.0) for r in RHOS]
    out += [("LQG", {"rho": r, "r_ref_km": rr, "q_scale": q})
            for q in (1.0, 10.0) for rr in (100.0, 1000.0) for r in RHOS]
    if task_name == "halo-se-l1":
        out += [("Bias-LQG", {"rho": r, "r_ref_km": rr, "bias_walk_mps2": w})
                for w in (1e-11, 1e-10) for rr in BIAS_R_REFS for r in BIAS_RHOS]
    out += [("Floquet", {"gamma": g, "deadband_km": db})
            for g in GAMMAS for db in (0.0, 1.0, 3.0, 10.0, 30.0)]
    out += [("Floquet-EKF", {"gamma": g, "deadband_km": db})
            for g in GAMMAS for db in (0.0, 1.0, 3.0, 10.0)]
    return out


_MODELS = {}


def model_of(task):
    if task.name not in _MODELS:
        _MODELS[task.name] = (halo_model(task.reference) if task.periodic else
                              point_model(task.system, task.reference.name,
                                          task.dt_days / task.system.time_days))
    return _MODELS[task.name]


def build(task, fam, kw):
    """A factory: noise model -> controller (the EKF is told the navigation accuracy)."""
    m, S, ref = model_of(task), task.system, task.reference
    kw = dict(kw)

    @factory
    def make(noise):
        if fam == "LQR":
            return PeriodicLQR(m, S, rho=kw["rho"], r_ref_km=kw["r_ref_km"])
        if fam == "LQG":
            return Filtered(PeriodicLQR(m, S, rho=kw["rho"], r_ref_km=kw["r_ref_km"]),
                            ExtendedKalmanFilter(m, S, ref, noise, q_scale=kw["q_scale"],
                                                 substep=task.substep))
        if fam == "Bias-LQG":
            return Filtered(PeriodicLQR(m, S, rho=kw["rho"], r_ref_km=kw["r_ref_km"]),
                            ExtendedKalmanFilter(m, S, ref, noise,
                                                 bias_walk_mps2=kw["bias_walk_mps2"],
                                                 substep=task.substep), cancel_bias=True)
        if fam == "Floquet":
            return FloquetController(m, S, kw["gamma"], kw["deadband_km"])
        if fam == "Floquet-EKF":
            return Filtered(FloquetController(m, S, kw["gamma"], kw["deadband_km"]),
                            ExtendedKalmanFilter(m, S, ref, noise, substep=task.substep))
        raise ValueError(fam)
    return make


def run(job):
    task_name, k, fam, kw, seeds, nav = job
    task = make_task(task_name)
    rows = evaluate3(task, build(task, fam, kw), seeds=seeds, k_srp=k, nav=nav)
    return job, rows


def key(kw):
    return ";".join(f"{a}={b:g}" for a, b in sorted(kw.items()))


def write(results, path_mean, path_seed):
    with open(path_mean, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["task", "k_srp", "nav", "family", "params", "scenario", "survival", "dv_mps",
                    "mean_dist_km", "rms_dist_km", "max_dist_km"])
        for (tn, k, fam, kw, seeds, nav), rows in results:
            for sc in ("holding", "acquisition"):
                sel = [r for r in rows if r["scenario"] == sc]
                if not sel:
                    continue
                col = lambda c: np.mean([r[c] for r in sel])  # noqa: E731
                w.writerow([tn, k, nav, fam, key(kw), sc, col("survived"), col("dv_mps"),
                            col("mean_dist_km"), col("rms_dist_km"), col("max_dist_km")])
    with io.TextIOWrapper(gzip.GzipFile(path_seed, "wb", mtime=0), newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["task", "k_srp", "nav", "family", "params", "scenario", "seed", "survived",
                    "dv_mps", "mean_dist_km"])
        for (tn, k, fam, kw, seeds, nav), rows in results:
            for r in rows:
                w.writerow([tn, k, nav, fam, key(kw), r["scenario"], r["seed"],
                            int(r["survived"]), repr(float(r["dv_mps"])),
                            repr(float(r["mean_dist_km"]))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="phase10_classical")
    args = ap.parse_args()
    tasks = [args.task] if args.task else list(TASKS)
    jobs = [(tn, k, fam, kw, tuple(TEST_SEEDS), 1.0)
            for tn in tasks for k in K_SRP[tn] for fam, kw in designs(tn)]
    # long Earth-Moon jobs first, so the pool stays busy
    jobs.sort(key=lambda j: (not j[0].startswith("point-em"), "EKF" not in j[2]
                             and j[2] not in ("LQG", "Bias-LQG")))
    print(f"{len(jobs)} design jobs x {len(TEST_SEEDS)} seeds x 2 scenarios", flush=True)
    t0 = time.time()
    results = []
    with Pool(args.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(run, jobs)):
            results.append(res)
            if (i + 1) % 25 == 0:
                print(f"  {i + 1}/{len(jobs)}  {(time.time() - t0) / 60:.1f} min", flush=True)
    results.sort(key=lambda r: (r[0][0], r[0][1], r[0][2], key(r[0][3])))
    for tn in tasks:               # one file per task: scripts/29 reads them by task
        write([r for r in results if r[0][0] == tn],
              ROOT / "experiments" / f"{args.out}_{tn}.csv",
              ROOT / "experiments" / f"{args.out}_{tn}_perseed.csv.gz")
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()

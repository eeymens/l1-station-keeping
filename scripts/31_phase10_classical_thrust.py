"""Phase 10 (audit, small item): how much thrust do the classical envelope designs use?

The classical controllers have no thrust limit; the agents do (halo 1e-6 m/s^2,
Earth-Moon 3e-5 m/s^2). Every design on the classical envelope (Pareto front of
the test-seed means, scripts/27) flies the test seeds again with its thrust
logged: the largest commanded acceleration and the fraction of control
intervals above the agents' limit.

Writes experiments/phase10_classical_thrust.csv (~5 min on two cores).
    python scripts/31_phase10_classical_thrust.py
"""

import csv
import importlib.util
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from cr3bp.evaluation3 import TEST_SEEDS, evaluate3
from cr3bp.tasks import make_task

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("c29", ROOT / "scripts" / "29_phase10_compare.py")
c29 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(c29)
c27 = c29.c27


class Logged:
    """Wrap a controller and record the norm of every commanded acceleration."""

    def __init__(self, inner, mps2):
        self.inner, self.mps2, self.u = inner, mps2, []

    def reset(self):
        if hasattr(self.inner, "reset"):
            self.inner.reset()

    def __call__(self, obs, phase):
        u = np.asarray(self.inner(obs, phase), float)
        self.u.append(float(np.linalg.norm(u)) / self.mps2)
        return u


def envelope_designs(des):
    """The Pareto-optimal designs (mean over the test seeds, every seed survived)."""
    keys = [d for d, v in des.items() if all(x[0] for x in v.values())]
    dv = {d: np.mean([x[1] for x in des[d].values()]) for d in keys}
    di = {d: np.mean([x[2] for x in des[d].values()]) for d in keys}
    out, best = [], np.inf
    for d in sorted(keys, key=lambda d: (di[d], dv[d])):
        if dv[d] < best:
            out.append(d)
            best = dv[d]
    return out


def fly(job):
    task_name, k, sc, fam, params = job
    task = make_task(task_name)
    kw = dict((a, float(b)) for a, b in (p.split("=") for p in params.split(";")))
    make = c27.build(task, fam, kw)
    logs = []

    def factory(noise):
        logs.append(Logged(make(noise), task.system.MPS2))
        return logs[-1]
    factory.is_factory = True
    rows = evaluate3(task, factory, seeds=TEST_SEEDS, scen=(sc,), k_srp=k)
    u = np.concatenate([np.array(lg.u) for lg in logs])
    lim = task.u_max_mps2
    return {"task": task_name, "k_srp": k, "scenario": sc, "family": fam, "params": params,
            "survival": float(np.mean([r["survived"] for r in rows])),
            "dv_mps": float(np.mean([r["dv_mps"] for r in rows])),
            "agent_limit_mps2": lim, "max_u_mps2": float(u.max()),
            "frac_above_limit": float(np.mean(u > lim)), "n_steps": int(u.size)}


def main():
    jobs = []
    for task in ("halo-se-l1", "point-em-l1", "point-em-l2"):
        cl = c29.read_perseed(task)
        for k in c27.K_SRP[task]:
            for sc in ("holding", "acquisition"):
                jobs += [(task, k, sc, f, p) for f, p in envelope_designs(cl[(k, sc)])]
    print(f"{len(jobs)} envelope designs", flush=True)
    with Pool(2, initializer=c29._one_thread) as pool:
        out = pool.map(fly, jobs)
    with open(ROOT / "experiments" / "phase10_classical_thrust.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=out[0].keys())
        w.writeheader()
        w.writerows(out)
    for task in ("halo-se-l1", "point-em-l1", "point-em-l2"):
        for sc in ("holding", "acquisition"):
            sel = [r for r in out if r["task"] == task and r["scenario"] == sc]
            print(task, sc, f"max {max(r['max_u_mps2'] for r in sel):.3g} m/s^2, "
                  f"above limit {max(r['frac_above_limit'] for r in sel):.4f}", flush=True)


if __name__ == "__main__":
    main()

"""Phase 10: evaluation protocol for the spatial tasks (same rules as phases 3-9).

Every controller flies the same scenarios with the same seeds, so its
navigation errors, thrust errors, start phase on the halo and SRP draws are
identical draw for draw. Seeds: model selection 0-4, tables 100-119 (test),
frontier claims re-checked on fresh seeds 200-299 that no decision used.

Scenarios
    holding      start on the reference
    acquisition  start `task.acquisition_km` off the reference (along +x)
"""

import numpy as np

from .perturbations import Perturbation
from .spatial import NoiseModel3D, SpatialSim, run_episode3

TEST_SEEDS = range(100, 120)
SELECT_SEEDS = range(5)
FRESH_SEEDS = range(200, 300)


def scenarios(task):
    return {"holding": (0.0, 0.0, 0.0), "acquisition": (task.acquisition_km, 0.0, 0.0)}


def start_phase(task, seed):
    if not task.periodic:
        return 0.0
    return float(np.random.default_rng(seed + 31).uniform(0.0, task.reference.period))


def srp_perturbation(k_srp):
    """SRP only (k x the default area-to-mass ratio), no eccentricity."""
    if not k_srp:
        return None
    p = Perturbation.from_k(k_srp)
    p.e = 0.0
    return p


def fly(task, controller, seed, scenario="holding", k_srp=0.0, nav=1.0, days=365):
    """One episode; ``controller`` may be a factory (called with the noise model)."""
    noise = NoiseModel3D().nav_scaled(nav)
    if callable(controller) and getattr(controller, "is_factory", False):
        controller = controller(noise)
    elif hasattr(controller, "noise"):           # policies retune their EKF per episode
        controller.noise = noise
    sim = SpatialSim(task.system, task.reference, task.dt_days, task.substep, noise, seed=seed,
                     perturbation=srp_perturbation(k_srp))
    r = run_episode3(sim, controller, days=days, offset_km=scenarios(task)[scenario],
                     phase=start_phase(task, seed))
    r.update({"scenario": scenario, "seed": seed, "k_srp": k_srp, "nav": nav})
    return r


def factory(fn):
    """Mark ``fn(noise) -> controller`` so `fly` builds a controller per noise level."""
    fn.is_factory = True
    return fn


def evaluate3(task, controller, seeds=TEST_SEEDS, scen=("holding", "acquisition"), k_srp=0.0,
              nav=1.0, days=365):
    return [fly(task, controller, s, sc, k_srp, nav, days) for sc in scen for s in seeds]


def summarize3(rows):
    out = {}
    for name in dict.fromkeys(r["scenario"] for r in rows):
        sel = [r for r in rows if r["scenario"] == name]
        col = lambda k: np.array([r[k] for r in sel], dtype=float)  # noqa: E731
        out[name] = {"survival": float(col("survived").mean()),
                     "days": float(col("days_survived").mean()),
                     "dv_mps": float(col("dv_mps").mean()),
                     "mean_dist_km": float(col("mean_dist_km").mean())}
    return out


def score3(summary):
    """Model selection score (phase 4-9 `training.score`)."""
    s = 0.0
    for m in summary.values():
        s += 100.0 * m["days"] / 365.0 - 10.0 * m["dv_mps"] - np.log10(1.0 + m["mean_dist_km"])
    return s / len(summary)


def envelope_at(dist, dvs, d, flag=False):
    """Pareto envelope of classical (dist, dv) points, log-log interpolated at d,
    as in scripts/14 and 24. Beyond the cheapest Pareto design (the least
    accurate point of the envelope) it is that design's delta-v: the cheapest
    design at all, which is more accurate than d (the staircase rule of
    scripts/12); NaN when d is more accurate than every classical design.

    With ``flag=True`` returns ``(value, staircase)``: ``staircase`` is True when
    d is less accurate than the cheapest Pareto design. A ratio there is to a
    more accurate design, so it is a lower bound: below 1 it means "not
    dominated", above 1 "dominated" (the agent is then at least that many times
    as expensive as a design that is also more accurate)."""
    order = np.lexsort((dvs, dist))
    x, y, best = [], [], np.inf
    for i in order:
        if dvs[i] < best:
            x.append(dist[i])
            y.append(dvs[i])
            best = dvs[i]
    lx = np.log10(d)
    x, y = np.log10(x), np.log10(y)
    if lx < x[0]:
        v = np.nan
    elif lx >= x[-1]:
        v = 10 ** y[-1]
    else:
        v = 10 ** np.interp(lx, x, y)
    return (v, bool(lx > x[-1])) if flag else v

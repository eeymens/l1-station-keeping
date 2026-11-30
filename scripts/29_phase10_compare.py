"""Phase 10: RL agents vs the classical frontier on the spatial tasks.

1. Test seeds 100-119: every agent (5 training seeds per family) flies
   holding + acquisition at each SRP level of its task. Compared with the
   classical sweep of scripts/27 (same seeds): delta-v / envelope at the
   agent's accuracy (log-log interpolation, as in scripts/14 and 24), paired
   bootstrap 95 % interval over seeds, and "dominated" (a classical design
   that is both cheaper and at least as accurate). Also against the classical
   families that see the same information (raw agents: LQR, Floquet; EKF
   agents: LQG, Bias-LQG, Floquet-EKF).
2. Fresh seeds 200-299, holding only: the classical designs within 25 % of
   the test-seed envelope (chosen on the test seeds, so the fresh seeds take
   part in no decision) and every agent fly again; same comparison.
3. Halo only, the eccentricity of Earth's orbit (no SRP): the best classical
   designs and the agents, to measure the cost of following the CR3BP halo
   rigidly in the eccentric problem.

Writes experiments/phase10_agents.csv (per agent and level), phase10.csv
(comparison), phase10_fresh.csv and phase10_eccentricity.csv.
    python scripts/29_phase10_compare.py
"""

import argparse
import csv
import gzip
import importlib.util
import io
import json
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from cr3bp.envs.spatial_env import SpatialPolicyController, SpatialStationKeepingEnv
from cr3bp.evaluation import perturbation_for
from cr3bp.evaluation3 import FRESH_SEEDS, TEST_SEEDS, envelope_at, evaluate3
from cr3bp.spatial import NoiseModel3D, SpatialSim, run_episode3
from cr3bp.tasks import make_task

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("c27", ROOT / "scripts" / "27_phase10_classical.py")
c27 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(c27)

FAMILIES = {   # agent family -> (task, model name pattern)
    "PPO halo": ("halo-se-l1", "ppo_halo_s{}"),
    "PPO-EKF halo": ("halo-se-l1", "ppo_haloekf_s{}"),
    "PPO EM-L1": ("point-em-l1", "ppo_em1_s{}"),
    "PPO-EKF EM-L1": ("point-em-l1", "ppo_em1ekf_s{}"),
    "PPO EM-L2": ("point-em-l2", "ppo_em2_s{}"),
    "PPO-EKF EM-L2": ("point-em-l2", "ppo_em2ekf_s{}"),
}
N_BOOT = 2000
NEAR = 1.25
#: classical families that see the same information as the agent: the raw
#: navigation data, or the EKF estimate
SAME_INFO = {"raw": ("LQR", "Floquet"), "ekf": ("LQG", "Bias-LQG", "Floquet-EKF")}


def load_agent(name):
    from stable_baselines3 import PPO
    cfg = json.loads((ROOT / "models" / f"{name}.json").read_text())
    env = SpatialStationKeepingEnv(**cfg["env"])
    model = PPO.load(ROOT / "models" / f"{name}.zip", device="cpu")
    return env, SpatialPolicyController(env, lambda f: model.predict(f, deterministic=True)[0])


def _one_thread():
    import torch
    torch.set_num_threads(1)          # two workers on two cores: no oversubscription


def fly_agent(job):
    name, task_name, k, seeds, scen = job
    env, ctrl = load_agent(name)
    return job, evaluate3(env.task, ctrl, seeds=seeds, scen=scen, k_srp=k)


def fly_design(job):
    task_name, k, fam, params, seeds, scen = job
    task = make_task(task_name)
    kw = dict((a, float(b)) for a, b in (p.split("=") for p in params.split(";")))
    return job, evaluate3(task, c27.build(task, fam, kw), seeds=seeds, scen=scen, k_srp=k)


def read_perseed(task_name):
    path = ROOT / "experiments" / f"phase10_classical_{task_name}_perseed.csv.gz"
    with io.TextIOWrapper(gzip.GzipFile(path, "rb"), newline="") as fh:
        rows = list(csv.DictReader(fh))
    out = defaultdict(dict)        # (k, scenario) -> (family, params) -> {seed: (ok, dv, d)}
    for r in rows:
        out[(float(r["k_srp"]), r["scenario"])].setdefault((r["family"], r["params"]), {})[
            int(r["seed"])] = (int(r["survived"]), float(r["dv_mps"]), float(r["mean_dist_km"]))
    return out


def compare(agent_rows, designs, seeds, rng):
    """Ratio to the classical envelope with a paired bootstrap over seeds."""
    seeds = list(seeds)
    keys = [k for k, v in designs.items() if all(v[s][0] for s in seeds)]
    DV = np.array([[designs[k][s][1] for s in seeds] for k in keys])
    DI = np.array([[designs[k][s][2] for s in seeds] for k in keys])
    by_seed = {r["seed"]: r for r in agent_rows}
    adv = np.array([by_seed[s]["dv_mps"] for s in seeds])
    adi = np.array([by_seed[s]["mean_dist_km"] for s in seeds])
    aok = np.array([by_seed[s]["survived"] for s in seeds], dtype=bool)
    cdv, cdi = DV.mean(1), DI.mean(1)
    m_dv, m_di = adv.mean(), adi.mean()
    out = {"survival": aok.mean(), "dv_mps": m_dv, "mean_dist_km": m_di,
           "envelope_ratio": m_dv / envelope_at(cdi, cdv, m_di) if aok.all() else np.nan,
           "dominated": float((not aok.all()) or bool(np.any((cdi <= m_di) & (cdv <= m_dv))))}
    boots = rng.integers(0, len(seeds), (N_BOOT, len(seeds)))
    br = np.array([adv[b].mean() / envelope_at(DI[:, b].mean(1), DV[:, b].mean(1),
                                               adi[b].mean()) for b in boots])
    br = br[np.isfinite(br)]
    if aok.all() and br.size > 100:
        out["ci_low"], out["ci_high"] = np.percentile(br, [2.5, 97.5])
        out["p_below_1"] = float(np.mean(br < 1.0))
    else:
        out["ci_low"] = out["ci_high"] = out["p_below_1"] = np.nan
    # the best family of the dominating / nearest envelope design
    best = None
    for k, dv, di in zip(keys, cdv, cdi):
        if di <= m_di and (best is None or dv < best[1]):
            best = (k, dv)
    out["best_design"] = "" if best is None else f"{best[0][0]} {best[0][1]}"
    return out


def write(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--skip-fresh", action="store_true")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    agents = [(fam, task, pat.format(s)) for fam, (task, pat) in FAMILIES.items()
              for s in range(5) if (ROOT / "models" / f"{pat.format(s)}.zip").exists()]
    print(f"{len(agents)} agents", flush=True)

    # ---- 1. test seeds
    jobs = [(name, task, k, tuple(TEST_SEEDS), ("holding", "acquisition"))
            for fam, task, name in agents for k in c27.K_SRP[task]]
    with Pool(args.workers, initializer=_one_thread) as pool:
        flown = dict(pool.imap_unordered(fly_agent, jobs))
    classical = {t: read_perseed(t) for t in {a[1] for a in agents}}
    out, per_agent = [], []
    for fam, task, name in agents:
        for k in c27.K_SRP[task]:
            rows = flown[(name, task, k, tuple(TEST_SEEDS), ("holding", "acquisition"))]
            same = SAME_INFO["ekf" if "EKF" in fam else "raw"]
            for sc in ("holding", "acquisition"):
                sel = [r for r in rows if r["scenario"] == sc]
                des = classical[task][(k, sc)]
                c = compare(sel, des, TEST_SEEDS, rng)
                c2 = compare(sel, {d: v for d, v in des.items() if d[0] in same}, TEST_SEEDS,
                             rng)
                c.update({"same_info_ratio": c2["envelope_ratio"],
                          "same_info_ci_low": c2["ci_low"], "same_info_ci_high": c2["ci_high"],
                          "same_info_dominated": c2["dominated"]})
                out.append({"family": fam, "task": task, "model": name, "k_srp": k,
                            "scenario": sc, **c})
                print(f"{name:16s} k={k:g} {sc:11s} {c['dv_mps']:.3f} m/s {c['mean_dist_km']:8.2f}"
                      f" km  x env {c['envelope_ratio']:.3f} [{c['ci_low']:.3f}, "
                      f"{c['ci_high']:.3f}] dom {c['dominated']:.0f}  {c['best_design']}",
                      flush=True)
    write(ROOT / "experiments" / "phase10.csv", out)

    if args.skip_fresh:
        return
    # ---- 2. fresh seeds, holding: near-envelope designs + agents
    djobs = []
    for task in classical:
        for k in c27.K_SRP[task]:
            des = classical[task][(k, "holding")]
            keys = [d for d, v in des.items() if all(x[0] for x in v.values())]
            dv = np.array([np.mean([x[1] for x in des[d].values()]) for d in keys])
            di = np.array([np.mean([x[2] for x in des[d].values()]) for d in keys])
            for d, a, b in zip(keys, dv, di):
                env = envelope_at(di, dv, b)
                if np.isfinite(env) and a <= NEAR * env:
                    djobs.append((task, k, d[0], d[1], tuple(FRESH_SEEDS), ("holding",)))
    print(f"fresh seeds: {len(djobs)} near-envelope designs", flush=True)
    ajobs = [(name, task, k, tuple(FRESH_SEEDS), ("holding",))
             for fam, task, name in agents for k in c27.K_SRP[task]]
    with Pool(args.workers, initializer=_one_thread) as pool:
        dres = dict(pool.imap_unordered(fly_design, djobs))
        print("fresh seeds: designs flown", flush=True)
        ares = dict(pool.imap_unordered(fly_agent, ajobs))
    fresh_cls = defaultdict(dict)
    for (task, k, fam, params, seeds, sc), rows in dres.items():
        fresh_cls[(task, k)][(fam, params)] = {r["seed"]: (int(r["survived"]), r["dv_mps"],
                                                          r["mean_dist_km"]) for r in rows}
    fout = []
    for fam, task, name in agents:
        for k in c27.K_SRP[task]:
            rows = ares[(name, task, k, tuple(FRESH_SEEDS), ("holding",))]
            c = compare(rows, fresh_cls[(task, k)], FRESH_SEEDS, rng)
            fout.append({"family": fam, "task": task, "model": name, "k_srp": k, **c,
                         "n_designs": len(fresh_cls[(task, k)])})
            print(f"fresh {name:16s} k={k:g} x env {c['envelope_ratio']:.3f} "
                  f"[{c['ci_low']:.3f}, {c['ci_high']:.3f}] dom {c['dominated']:.0f}", flush=True)
    write(ROOT / "experiments" / "phase10_fresh.csv", fout)

    # ---- 3. halo + eccentricity only (k = 1)
    task = make_task("halo-se-l1")
    picks = {"LQG": "q_scale=1;r_ref_km=1000;rho=1", "Bias-LQG":
             "bias_walk_mps2=1e-11;r_ref_km=1000;rho=0.1", "Floquet": "deadband_km=1;gamma=0",
             "Floquet-EKF": "deadband_km=1;gamma=0.5"}
    eout = []
    for fam, params in picks.items():
        kw = dict((a, float(b)) for a, b in (p.split("=") for p in params.split(";")))
        rows = []
        for s in TEST_SEEDS:
            ctrl = c27.build(task, fam, kw)(NoiseModel3D())
            sim = SpatialSim(task.system, task.reference, task.dt_days, task.substep,
                             NoiseModel3D(), seed=s,
                             perturbation=perturbation_for(1.0, s, parts=("e",)))
            ph = float(np.random.default_rng(s + 31).uniform(0.0, task.reference.period))
            rows.append(run_episode3(sim, ctrl, phase=ph))
        eout.append({"controller": f"{fam} {params}",
                     "survival": np.mean([r["survived"] for r in rows]),
                     "dv_mps": np.mean([r["dv_mps"] for r in rows]),
                     "mean_dist_km": np.mean([r["mean_dist_km"] for r in rows])})
        print("eccentricity", eout[-1], flush=True)
    write(ROOT / "experiments" / "phase10_eccentricity.csv", eout)


if __name__ == "__main__":
    main()

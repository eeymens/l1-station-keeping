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

Added after the phase 10 audit (each writes its own file; the files above are
unchanged by them):
    --families "PPO-BEKF halo"   fly only these families and merge their rows
                                 into phase10.csv / phase10_fresh.csv (the
                                 other rows are kept; new families have their
                                 own bootstrap stream, so a full run gives the
                                 same rows)
    --fresh-same-info  (audit O3) fresh seeds, holding: every agent against the
                       designs within 25 % of the envelope of the classical
                       families that see the same data (unfiltered: LQR,
                       Floquet; filtered: LQG, Bias-LQG, Floquet-EKF), chosen
                       on the test seeds -> phase10_fresh_same.csv
    --final            (audit O8) the last checkpoints models/*_final.zip of the
                       halo agents, test and fresh seeds, holding and
                       acquisition -> phase10_final.csv
    --per-family       no flying: every agent row of phase10.csv / phase10_fresh.csv
                       against all designs, the same-information families and
                       each family alone, with the staircase flag (agent less
                       accurate than the cheapest Pareto design: the ratio is to
                       that more accurate design, a lower bound)
                       -> phase10_per_family.csv
Every fresh-seed episode is cached in phase10_fresh_perseed.csv.gz (designs
and agents; also read by scripts/30), so each is flown once.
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
    "PPO-BEKF halo": ("halo-se-l1", "ppo_halobekf_s{}"),       # audit O1 (CI run 46414036973)
}
#: the families of the original phase 10 run; the others draw their bootstrap
#: samples from a separate stream so that adding them changes no existing row
LEGACY = ("PPO halo", "PPO-EKF halo", "PPO EM-L1", "PPO-EKF EM-L1", "PPO EM-L2",
          "PPO-EKF EM-L2")
FINAL_FAMILIES = ("PPO halo", "PPO-EKF halo", "PPO-BEKF halo")
FRESH_CACHE = "phase10_fresh_perseed.csv.gz"
N_BOOT = 2000
NEAR = 1.25
#: classical families that see the same information as the agent: the raw
#: navigation data, or the EKF estimate
SAME_INFO = {"raw": ("LQR", "Floquet"), "ekf": ("LQG", "Bias-LQG", "Floquet-EKF")}


def same_info(fam):
    return SAME_INFO["ekf" if "EKF" in fam else "raw"]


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


# ---------------------------------------------------------------- fresh-seed cache
CACHE_COLS = ("kind", "task", "k_srp", "scenario", "name", "seed", "survived", "dv_mps",
              "mean_dist_km", "max_dist_km")


def _ckey(kind, task, k, sc, name):
    return (kind, task, float(k), sc, name)


def load_cache():
    """(kind, task, k, scenario, name) -> {seed: (survived, dv, mean dist, max dist)};
    kind "design" (name "family|params") or "agent" (name = model)."""
    path = ROOT / "experiments" / FRESH_CACHE
    out = defaultdict(dict)
    if path.exists():
        with io.TextIOWrapper(gzip.GzipFile(path, "rb"), newline="") as fh:
            for r in csv.DictReader(fh):
                out[_ckey(r["kind"], r["task"], r["k_srp"], r["scenario"], r["name"])][
                    int(r["seed"])] = (int(r["survived"]), float(r["dv_mps"]),
                                       float(r["mean_dist_km"]), float(r["max_dist_km"]))
    return out


def save_cache(cache):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(CACHE_COLS)
    for key in sorted(cache):
        kind, task, k, sc, name = key
        for seed in sorted(cache[key]):
            ok, dv, di, mx = cache[key][seed]
            w.writerow([kind, task, repr(k), sc, name, seed, ok, repr(dv), repr(di), repr(mx)])
    with open(ROOT / "experiments" / FRESH_CACHE, "wb") as fh:     # byte-stable gzip
        with gzip.GzipFile(fileobj=fh, mode="wb", mtime=0, filename="") as gz:
            gz.write(buf.getvalue().encode())


def fly_fresh(cache, designs, agents, workers):
    """Fly (once) on the fresh seeds: designs (task, k, family, params, scenario) and
    agents (model, task, k, scenario); results go into ``cache``."""
    seeds = tuple(FRESH_SEEDS)
    djobs = [(t, k, f, p, seeds, (sc,)) for t, k, f, p, sc in dict.fromkeys(designs)
             if len(cache.get(_ckey("design", t, k, sc, f"{f}|{p}"), {})) < len(seeds)]
    ajobs = [(n, t, k, seeds, (sc,)) for n, t, k, sc in dict.fromkeys(agents)
             if len(cache.get(_ckey("agent", t, k, sc, n), {})) < len(seeds)]
    print(f"fresh seeds: {len(djobs)} designs and {len(ajobs)} agents to fly", flush=True)

    def put(kind, t, k, sc, name, rows):
        cache[_ckey(kind, t, k, sc, name)] = {
            r["seed"]: (int(r["survived"]), r["dv_mps"], r["mean_dist_km"], r["max_dist_km"])
            for r in rows}

    if djobs or ajobs:
        with Pool(workers, initializer=_one_thread) as pool:
            for i, ((t, k, f, p, _, (sc,)), rows) in enumerate(
                    pool.imap_unordered(fly_design, djobs)):
                put("design", t, k, sc, f"{f}|{p}", rows)
                if i % 20 == 19:
                    save_cache(cache)
            save_cache(cache)
            for (n, t, k, _, (sc,)), rows in pool.imap_unordered(fly_agent, ajobs):
                put("agent", t, k, sc, n, rows)
                save_cache(cache)
    return cache


def cached_designs(cache, task, k, sc, designs):
    """{(family, params): {seed: (ok, dv, dist)}} in the form `compare` takes."""
    for f, p in designs:
        if len(cache.get(_ckey("design", task, k, sc, f"{f}|{p}"), {})) < len(FRESH_SEEDS):
            raise KeyError((task, k, sc, f, p))
    return {(f, p): {s: v[:3] for s, v in cache[_ckey("design", task, k, sc, f"{f}|{p}")].items()}
            for f, p in designs}


def cached_agent(cache, name, task, k, sc):
    return [{"seed": s, "survived": v[0], "dv_mps": v[1], "mean_dist_km": v[2]}
            for s, v in sorted(cache[_ckey("agent", task, k, sc, name)].items())]


def near_envelope(des, families=None):
    """Designs (surviving every seed) within NEAR x the envelope of ``families`` (all
    if None), from their mean over the seeds of ``des``."""
    keys = [d for d, v in des.items() if all(x[0] for x in v.values())
            and (families is None or d[0] in families)]
    dv = np.array([np.mean([x[1] for x in des[d].values()]) for d in keys])
    di = np.array([np.mean([x[2] for x in des[d].values()]) for d in keys])
    out = []
    for d, a, b in zip(keys, dv, di):
        env = envelope_at(di, dv, b)
        if np.isfinite(env) and a <= NEAR * env:
            out.append(d)
    return out


def staircase(agent_dist, designs, seeds):
    """True when the agent is less accurate than the cheapest Pareto design of the
    surviving designs (the staircase rule of `envelope_at`): the ratio is then to
    that more accurate design, a lower bound."""
    keys = [k for k, v in designs.items() if all(v[s][0] for s in seeds)]
    if not keys:
        return False
    DV = np.array([np.mean([designs[k][s][1] for s in seeds]) for k in keys])
    DI = np.array([np.mean([designs[k][s][2] for s in seeds]) for k in keys])
    return envelope_at(DI, DV, agent_dist, flag=True)[1]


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


def read_rows(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def merge(path, rows, families):
    """Keep the rows of the other families, replace those of ``families`` (in FAMILIES order)."""
    old = [r for r in read_rows(path) if r["family"] not in families] if path.exists() else []
    order = {f: i for i, f in enumerate(FAMILIES)}
    write(path, old + sorted(rows, key=lambda r: order[r["family"]]))


def available_agents(suffix=""):
    return [(fam, task, pat.format(s) + suffix) for fam, (task, pat) in FAMILIES.items()
            for s in range(5) if (ROOT / "models" / f"{pat.format(s)}{suffix}.zip").exists()]


def fresh_same_info(args):
    """Audit O3: the unfiltered / filtered comparison on the fresh seeds (holding)."""
    rng = np.random.default_rng(1)
    agents = available_agents()
    classical = {t: read_perseed(t) for t in {a[1] for a in agents}}
    near = {}                      # (task, k, which) -> designs, chosen on the test seeds
    for task in classical:
        for k in c27.K_SRP[task]:
            des = classical[task][(k, "holding")]
            near[(task, k, "all")] = near_envelope(des)
            for tag, fams in SAME_INFO.items():
                near[(task, k, tag)] = near_envelope(des, fams)
    designs = [(t, k, f, p, "holding") for (t, k, _), ds in near.items() for f, p in ds]
    cache = fly_fresh(load_cache(), designs, [(n, t, k, "holding") for _, t, n in agents
                                              for k in c27.K_SRP[t]], args.workers)
    out = []
    for fam, task, name in agents:
        for k in c27.K_SRP[task]:
            tag = "ekf" if "EKF" in fam else "raw"
            des = cached_designs(cache, task, k, "holding", near[(task, k, tag)])
            rows = cached_agent(cache, name, task, k, "holding")
            c = compare(rows, des, FRESH_SEEDS, rng)
            out.append({"family": fam, "task": task, "model": name, "k_srp": k,
                        "families": "+".join(SAME_INFO[tag]), "dv_mps": c["dv_mps"],
                        "mean_dist_km": c["mean_dist_km"], "survival": c["survival"],
                        "same_info_ratio": c["envelope_ratio"], "ci_low": c["ci_low"],
                        "ci_high": c["ci_high"], "dominated": c["dominated"],
                        "staircase": float(staircase(c["mean_dist_km"], des, FRESH_SEEDS)),
                        "best_design": c["best_design"], "n_designs": len(des)})
            print(f"fresh/same {name:16s} k={k:g} x {c['envelope_ratio']:.3f} "
                  f"dom {c['dominated']:.0f} ({len(des)} designs)", flush=True)
    write(ROOT / "experiments" / "phase10_fresh_same.csv", out)


def final_checkpoints(args):
    """Audit O8: the last checkpoints of the halo agents, test and fresh seeds."""
    rng = np.random.default_rng(2)
    agents = [a for a in available_agents("_final") if a[0] in FINAL_FAMILIES]
    print(f"{len(agents)} final checkpoints", flush=True)
    task = "halo-se-l1"
    classical = read_perseed(task)
    scen = ("holding", "acquisition")
    jobs = [(name, task, k, tuple(TEST_SEEDS), scen) for _, _, name in agents
            for k in c27.K_SRP[task]]
    with Pool(args.workers, initializer=_one_thread) as pool:
        flown = dict(pool.imap_unordered(fly_agent, jobs))
    near = {(k, sc): near_envelope(classical[(k, sc)]) for k in c27.K_SRP[task] for sc in scen}
    near_same = {(k, fams): near_envelope(classical[(k, "holding")], fams)
                 for k in c27.K_SRP[task] for fams in SAME_INFO.values()}
    cache = fly_fresh(load_cache(), [(task, k, f, p, sc) for (k, sc), ds in near.items()
                                     for f, p in ds] +
                      [(task, k, f, p, "holding") for (k, _), ds in near_same.items()
                       for f, p in ds],
                      [(n, task, k, sc) for _, _, n in agents for k in c27.K_SRP[task]
                       for sc in scen], args.workers)
    out = []
    for fam, _, name in agents:
        same = same_info(fam)
        for k in c27.K_SRP[task]:
            rows = flown[(name, task, k, tuple(TEST_SEEDS), scen)]
            for sc in scen:
                sel = [r for r in rows if r["scenario"] == sc]
                des = classical[(k, sc)]
                sdes = {d: v for d, v in des.items() if d[0] in same}
                c = compare(sel, des, TEST_SEEDS, rng)
                c2 = compare(sel, sdes, TEST_SEEDS, rng)
                out.append({"family": fam, "model": name, "seeds": "test", "k_srp": k,
                            "scenario": sc, **c,
                            "staircase": float(staircase(c["mean_dist_km"], des, TEST_SEEDS)),
                            "same_info_ratio": c2["envelope_ratio"],
                            "same_info_dominated": c2["dominated"],
                            "same_info_staircase": float(staircase(c["mean_dist_km"], sdes,
                                                                   TEST_SEEDS))})
                fdes = cached_designs(cache, task, k, sc, near[(k, sc)])
                arows = cached_agent(cache, name, task, k, sc)
                c = compare(arows, fdes, FRESH_SEEDS, rng)
                extra = {}
                if sc == "holding":         # the unfiltered / filtered comparison (as O3)
                    sdes = cached_designs(cache, task, k, sc, near_same[(k, same)])
                    c2 = compare(arows, sdes, FRESH_SEEDS, rng)
                    extra = {"same_info_ratio": c2["envelope_ratio"],
                             "same_info_dominated": c2["dominated"],
                             "same_info_staircase": float(staircase(c["mean_dist_km"], sdes,
                                                                    FRESH_SEEDS))}
                out.append({"family": fam, "model": name, "seeds": "fresh", "k_srp": k,
                            "scenario": sc, **c,
                            "staircase": float(staircase(c["mean_dist_km"], fdes, FRESH_SEEDS)),
                            **extra, "n_designs": len(fdes)})
                print(f"final {name:22s} k={k:g} {sc:11s} test/fresh x env "
                      f"{out[-2]['envelope_ratio']:.3f}/{c['envelope_ratio']:.3f}", flush=True)
    write(ROOT / "experiments" / "phase10_final.csv", out)


PER_FAMILY = ("LQR", "Floquet", "LQG", "Bias-LQG", "Floquet-EKF")


def _ratio(d, dv, designs, seeds):
    """Point ratio to the envelope of ``designs`` (no bootstrap), dominated, staircase."""
    keys = [k for k, v in designs.items() if all(v[s][0] for s in seeds)]
    if not keys:
        return np.nan, np.nan, np.nan
    DV = np.array([np.mean([designs[k][s][1] for s in seeds]) for k in keys])
    DI = np.array([np.mean([designs[k][s][2] for s in seeds]) for k in keys])
    env, stair = envelope_at(DI, DV, d, flag=True)
    return dv / env, float(bool(np.any((DI <= d) & (DV <= dv)))), float(stair)


def per_family():
    """For every agent row of phase10.csv (and phase10_fresh.csv): the ratio and
    dominance against the envelope of all designs, of the same-information
    families and of each family alone, with the staircase flag (the agent is
    less accurate than the cheapest Pareto design of that envelope, so the ratio
    is to a more accurate design, a lower bound). No flying -> phase10_per_family.csv."""
    cache = load_cache()
    classical, out = {}, []

    def emit(r, seeds_tag, des, seeds):
        d, dv = float(r["mean_dist_km"]), float(r["dv_mps"])
        ok = float(r["survival"]) == 1.0
        groups = [("all", None), ("same", same_info(r["family"]))] + \
            [(f, (f,)) for f in PER_FAMILY]
        for tag, fams in groups:
            sub = {x: v for x, v in des.items() if fams is None or x[0] in fams}
            ratio, dom, stair = _ratio(d, dv, sub, seeds)
            if not np.isfinite(dom):
                continue
            out.append({"family": r["family"], "task": r["task"], "model": r["model"],
                        "k_srp": float(r["k_srp"]), "scenario": r.get("scenario", "holding"),
                        "seeds": seeds_tag, "against": tag,
                        "ratio": ratio if ok else np.nan, "dominated": dom if ok else 1.0,
                        "staircase": stair})

    for r in read_rows(ROOT / "experiments" / "phase10.csv"):
        t = r["task"]
        if t not in classical:
            classical[t] = read_perseed(t)
        emit(r, "test", classical[t][(float(r["k_srp"]), r["scenario"])], TEST_SEEDS)
    for r in read_rows(ROOT / "experiments" / "phase10_fresh.csv"):
        t, k = r["task"], float(r["k_srp"])
        try:
            des = cached_designs(cache, t, k, "holding",
                                 near_envelope(classical[t][(k, "holding")]))
        except KeyError:
            print("fresh-seed designs not cached yet: run --fresh-same-info", flush=True)
            break
        emit(r, "fresh", des, FRESH_SEEDS)
    write(ROOT / "experiments" / "phase10_per_family.csv", out)
    print(f"{len(out)} rows, {sum(o['staircase'] == 1.0 for o in out)} staircase", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--skip-fresh", action="store_true")
    ap.add_argument("--families", default="", help="comma-separated; merge into the CSVs")
    ap.add_argument("--fresh-same-info", action="store_true")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--per-family", action="store_true")
    args = ap.parse_args()
    if args.fresh_same_info or args.final or args.per_family:
        if args.fresh_same_info:
            fresh_same_info(args)
        if args.final:
            final_checkpoints(args)
        if args.per_family:
            per_family()
        return
    only = [f for f in args.families.split(",") if f]
    rng = np.random.default_rng(0)
    rng_new = np.random.default_rng(10)
    rng_of = lambda fam: rng if fam in LEGACY else rng_new  # noqa: E731
    agents = [(fam, task, pat.format(s)) for fam, (task, pat) in FAMILIES.items()
              for s in range(5) if (ROOT / "models" / f"{pat.format(s)}.zip").exists()
              and (not only or fam in only)]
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
            same = same_info(fam)
            for sc in ("holding", "acquisition"):
                sel = [r for r in rows if r["scenario"] == sc]
                des = classical[task][(k, sc)]
                c = compare(sel, des, TEST_SEEDS, rng_of(fam))
                c2 = compare(sel, {d: v for d, v in des.items() if d[0] in same}, TEST_SEEDS,
                             rng_of(fam))
                c.update({"same_info_ratio": c2["envelope_ratio"],
                          "same_info_ci_low": c2["ci_low"], "same_info_ci_high": c2["ci_high"],
                          "same_info_dominated": c2["dominated"]})
                out.append({"family": fam, "task": task, "model": name, "k_srp": k,
                            "scenario": sc, **c})
                print(f"{name:16s} k={k:g} {sc:11s} {c['dv_mps']:.3f} m/s {c['mean_dist_km']:8.2f}"
                      f" km  x env {c['envelope_ratio']:.3f} [{c['ci_low']:.3f}, "
                      f"{c['ci_high']:.3f}] dom {c['dominated']:.0f}  {c['best_design']}",
                      flush=True)
    if only:
        merge(ROOT / "experiments" / "phase10.csv", out, only)
    else:
        write(ROOT / "experiments" / "phase10.csv", out)

    if args.skip_fresh:
        return
    # ---- 2. fresh seeds, holding: near-envelope designs + agents
    designs = {}
    for task in classical:
        for k in c27.K_SRP[task]:
            designs[(task, k)] = near_envelope(classical[task][(k, "holding")])
    print(f"fresh seeds: {sum(map(len, designs.values()))} near-envelope designs", flush=True)
    cache = fly_fresh(load_cache(),
                      [(t, k, f, p, "holding") for (t, k), ds in designs.items() for f, p in ds],
                      [(name, task, k, "holding") for fam, task, name in agents
                       for k in c27.K_SRP[task]], args.workers)
    fout = []
    for fam, task, name in agents:
        for k in c27.K_SRP[task]:
            rows = cached_agent(cache, name, task, k, "holding")
            fresh_cls = cached_designs(cache, task, k, "holding", designs[(task, k)])
            c = compare(rows, fresh_cls, FRESH_SEEDS, rng_of(fam))
            fout.append({"family": fam, "task": task, "model": name, "k_srp": k, **c,
                         "n_designs": len(fresh_cls)})
            print(f"fresh {name:16s} k={k:g} x env {c['envelope_ratio']:.3f} "
                  f"[{c['ci_low']:.3f}, {c['ci_high']:.3f}] dom {c['dominated']:.0f}", flush=True)
    if only:
        merge(ROOT / "experiments" / "phase10_fresh.csv", fout, only)
        return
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

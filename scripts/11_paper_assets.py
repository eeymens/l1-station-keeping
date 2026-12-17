"""Phase 6: every number and table in the paper, generated from the results.

Every result quoted in paper/main.tex comes from here (paper/README.md lists the
few inputs and settings that are typed by hand): this script reads the raw
results in experiments/ (written by scripts 02-05, 07, 09, 10, 12-24), recomputes the few
quantities that need a simulation (thrust statistics, the unstable mode's pull,
the Lagrange-point table), and writes

    paper/generated/numbers.tex     \\newcommand macros used in the text
    paper/generated/tab_*.tex       the tables

Re-run it after any experiment changes and rebuild the PDF; a stale number in
the paper is then impossible.

Run from the repository root (~1 min, needs the ``rl`` extra):
    python scripts/11_paper_assets.py
"""

import csv
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

os.environ.setdefault("SOURCE_DATE_EPOCH", "0")      # byte-stable figure PDFs

from cr3bp import MU_SUN_EARTH, lagrange_points, stability
from cr3bp.constants import AU_KM, TIME_UNIT_DAYS
from cr3bp.control import LQRController, StationKeepingSim, run_episode
from cr3bp.control.station_keeping import MPS2
from cr3bp.evaluation import TEST_SEEDS
from cr3bp.training import load_policy

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
OUT = ROOT / "paper" / "generated"

CUBIC = ("ppo_l1", "ppo_l1_s1", "ppo_l1_s2")
LINEAR = ("ppo_l1_linear", "ppo_l1_linear_s1", "ppo_l1_linear_s2")


# ---------------------------------------------------------------- helpers
def load(name):
    with open(EXP / name) as fh:
        return list(csv.DictReader(fh))


def num(v, nd=2):
    """Fixed-point number for LaTeX (unicode minus not needed inside math)."""
    return f"{v:.{nd}f}"


def sig(v, n=2):
    """n significant figures, no scientific notation for moderate values."""
    if v == 0 or not math.isfinite(v):
        return "0" if v == 0 else "--"
    d = max(0, n - 1 - int(math.floor(math.log10(abs(v)))))
    return f"{round(v, d):.{d}f}"


def sci(v, n=2):
    """a \\times 10^{b} for LaTeX math mode."""
    e = int(math.floor(math.log10(abs(v))))
    m = v / 10**e
    if round(m, n - 1) >= 10:
        m, e = m / 10, e + 1
    return rf"{m:.{n - 1}f}\times10^{{{e}}}"


def pm(mean, sd, nd):
    return rf"${mean:.{nd}f} \pm {sd:.{nd}f}$"


def mean_of(rows, key, kept_only=True):
    v = [float(r[key]) for r in rows if not kept_only or r["survived"] == "True"]
    return float(np.mean(v)) if v else float("nan")


macros = {}
values = {}          # unrounded numbers shared between the sections below


def macro(name, value):
    if not name.isalpha():
        raise ValueError(f"LaTeX macro names must be letters only: {name}")
    if name in macros:
        raise ValueError(f"duplicate macro {name}")
    macros[name] = value


def write_table(name, body):
    (OUT / name).write_text(body.strip() + "\n")


# ---------------------------------------------------------------- 1. dynamics
def dynamics():
    mu = MU_SUN_EARTH
    pts = lagrange_points(mu)
    earth_x = 1.0 - mu
    macro("muSE", sci(mu, 5))
    macro("tuDays", num(TIME_UNIT_DAYS, 2))
    rows = []
    for name in ("L1", "L2", "L3", "L4"):
        st = stability(pts[name], mu)
        dist = abs(pts[name][0] - earth_x) * AU_KM if name != "L4" else None
        rows.append((name, dist, st["growth_rate"], st["efold_days"]))
    l1 = rows[0]
    macro("lOneDistKm", f"{l1[1]:,.0f}".replace(",", "{,}"))
    macro("lambdaU", num(l1[2], 3))
    macro("efoldDays", num(l1[3], 1))

    lines = []
    for name, dist, lam, ef in rows:
        if name == "L4":
            lines.append(r"L4, L5 & 1 AU (60\textdegree{} ahead/behind) & 0 & "
                         r"stable (Routh: $\mu < 0.0385$) \\")
            continue
        efs = f"{ef / 365.25:.0f} years" if ef > 1000 else f"{ef:.1f} days"
        lines.append(rf"{name} & {dist:,.0f}~km & {lam:.{3 if lam > 0.01 else 4}f} & "
                     rf"{efs} \\".replace(",", "{,}"))
    write_table("tab_lagrange.tex", r"""
\begin{tabular}{llll}
\toprule
Point & Distance from Earth & Unstable eigenvalue $\lambda$ & $e$-folding time \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}""")

    # Audit Ö4: mu uses the Earth's mass alone; the Earth-Moon barycentre value
    from cr3bp.constants import MU_SUN_EARTH_MOON
    from cr3bp.perturbations import Q_MOON
    pe = lagrange_points(MU_SUN_EARTH_MOON)["L1"]
    st_e = stability(pe, MU_SUN_EARTH_MOON)
    macro("muSEM", sci(MU_SUN_EARTH_MOON, 5))
    macro("lOneShiftEmbKm", f"{(1 - MU_SUN_EARTH_MOON - pe[0]) * AU_KM - l1[1]:,.0f}"
          .replace(",", "{,}"))
    macro("lambdaEmbRel", sci(abs(st_e["growth_rate"] / l1[2] - 1), 1))
    macro("qMoon", num(Q_MOON, 4))
    macro("qMoonPct", num(100 * Q_MOON, 1))
    from cr3bp.perturbations import EARTH_MOON_KM, SYNODIC_MONTH_DAYS
    macro("earthMoonKm", f"{EARTH_MOON_KM:,.0f}".replace(",", r"\,"))
    macro("synodicDays", num(SYNODIC_MONTH_DAYS, 2))

    # integrator validation and the escape example (scripts/02, 03)
    jv = json.loads((EXP / "jacobi_validation.json").read_text())
    macro("jacobiDrift", sci(jv["dop853_max_rel_jacobi_drift_10y"], 1))
    macro("rkOrder", num(jv["rk4_order"], 2))
    esc = json.loads((EXP / "l1_escape.json").read_text())
    macro("escapeOffsetM", f"{esc['offset_m']:.0f}")

    # Audit Ö5: the Moon's tidal pull at L1 over one synodic month
    from cr3bp.constants import ACCEL_UNIT_MPS2
    from cr3bp.perturbations import Perturbation, moon_tidal_accel
    th = np.linspace(0.0, 2 * np.pi, 20000, endpoint=False)
    acc = np.array([moon_tidal_accel(pts["L1"][0] - earth_x, 0.0, mu, t)
                    for t in th]) * ACCEL_UNIT_MPS2
    mag = np.hypot(*acc.T)
    dc = float(np.hypot(*acc.mean(0)))
    macro("moonDc", sci(dc, 3))
    macro("moonDcSrp", num(dc / Perturbation.from_k(1.0).srp_mps2, 1))
    macro("moonMagMean", sci(mag.mean(), 2))
    macro("moonPeak", sci(mag.max(), 2))

    # Kalman-filter Riccati solve of Bias-LQR / Harmonic-LQR (rho = 1, default sigma_d)
    from cr3bp.control import BiasLQRController, HarmonicLQRController
    macro("ricBalRes", sci(max(c(rho=1.0, riccati="balanced").riccati_info["residual"]
                               for c in (BiasLQRController, HarmonicLQRController)), 1))
    macro("ricLegBias", sci(BiasLQRController(rho=1.0, riccati="legacy")
                            .riccati_info["residual"], 1))
    macro("ricLegHarm", sci(HarmonicLQRController(rho=1.0, riccati="legacy")
                            .riccati_info["residual"], 1))

    # Pull of the unstable mode at a given offset: ~ lambda^2 r (dimensional).
    lam_s = l1[2] / (TIME_UNIT_DAYS * 86_400.0)               # 1/s
    for key, r_km in (("Three", 3000.0), ("Five", 5000.0)):
        macro(f"pull{key}", sci(lam_s**2 * r_km * 1e3, 2))


# ---------------------------------------------------------------- 2. LQR sweep (phase 3)
def lqr_phase3():
    rows = load("lqr_pareto.csv")
    by = defaultdict(list)
    for r in rows:
        by[(r["scenario"], float(r["rho"]))].append(r)
    summ = {k: (np.mean([float(r["dv_mps"]) for r in v]),
                np.mean([float(r["mean_dist_km"]) for r in v])) for k, v in by.items()}
    hold = [v for (s, _), v in summ.items() if s == "holding"]
    macro("holdDvMin", num(min(d for d, _ in hold), 2))
    macro("holdDvMax", num(max(d for d, _ in hold), 2))
    macro("holdDistMin", num(min(x for _, x in hold), 1))
    macro("holdDistMax", num(max(x for _, x in hold), 1))
    acq = {rho: v for (s, rho), v in summ.items() if s == "acquisition"}
    rho_best = min(acq, key=lambda r: acq[r][0])
    macro("acqBestRho", sig(rho_best, 2))
    macro("acqBestDv", num(acq[rho_best][0], 2))
    rhos = sorted({rho for _, rho in summ})
    macro("rhoDecades", f"{math.log10(rhos[-1] / rhos[0]):.0f}")
    macro("rhoCount", str(len(rhos)))


# ---------------------------------------------------------------- 3. main comparison
def comparison():
    rows = load("comparison_phase5.csv")
    agg ={(r["config"], r["train_seed"], r["scenario"]): r
           for r in load("seed_study.csv") if not r["model"]}

    def ctrl(name, scen):
        out = [r for r in rows if r["controller"] == name and r["scenario"] == scen]
        if not out:
            raise RuntimeError(f"no rows for {name} / {scen} in comparison_phase5.csv")
        return out

    coast_h, coast_a = ctrl("coast", "holding"), ctrl("coast", "acquisition")
    days_h = [float(r["days_survived"]) for r in coast_h]
    macro("coastHoldDaysMin", f"{min(days_h):.0f}")
    macro("coastHoldDaysMax", f"{max(days_h):.0f}")
    macro("coastHoldDaysMean", f"{np.mean(days_h):.0f}")
    macro("coastAcqDays", f"{np.mean([float(r['days_survived']) for r in coast_a]):.0f}")

    def single(name):
        h, a = ctrl(name, "holding"), ctrl(name, "acquisition")
        kept = np.mean([r["survived"] == "True" for r in h + a])
        return (mean_of(h, "dv_mps"), mean_of(h, "mean_dist_km"), mean_of(h, "rms_dist_km"),
                mean_of(a, "dv_mps"), mean_of(a, "mean_dist_km"), kept)

    lqr = single("LQR rho=3")
    dqn = single("DQN (dqn_l1_run2)")
    macro("lqrHoldDv", num(lqr[0], 3))
    values["lqr_hold_dv"] = lqr[0]
    macro("lqrHoldDist", num(lqr[1], 2))
    macro("lqrAcqDv", num(lqr[3], 2))
    macro("lqrAcqDist", f"{lqr[4]:.0f}")
    macro("dqnHoldDv", num(dqn[0], 2))
    macro("dqnAcqDv", num(dqn[3], 2))
    macro("dqnHoldDist", num(dqn[1], 1))

    c1 = load("comparison_dqn_l1.csv")             # DQN run 1 was only compared in phase 4
    d1 = [r for r in c1 if r["controller"].startswith("DQN")]
    dqn1 = (mean_of([r for r in d1 if r["scenario"] == "holding"], "dv_mps"),
            mean_of([r for r in d1 if r["scenario"] == "holding"], "mean_dist_km"),
            mean_of([r for r in d1 if r["scenario"] == "acquisition"], "dv_mps"),
            mean_of([r for r in d1 if r["scenario"] == "acquisition"], "mean_dist_km"))
    ratios = [dqn1[0] / lqr[0], dqn1[2] / lqr[3], dqn[0] / lqr[0], dqn[3] / lqr[3]]
    macro("dqnRatioMin", f"{min(ratios):.0f}")
    macro("dqnRatioMax", f"{max(ratios):.0f}")

    def cfg(config):
        m = lambda k, s: float(agg[(config, "mean", s)][k])   # noqa: E731
        sd = lambda k, s: float(agg[(config, "std", s)][k])   # noqa: E731
        return m, sd

    for config, key in (("cubic", "cub"), ("linear", "lin")):
        m, sd = cfg(config)
        macro(f"{key}HoldDv", pm(m("dv_mps", "holding"), sd("dv_mps", "holding"), 3))
        macro(f"{key}HoldDist", pm(m("mean_dist_km", "holding"), sd("mean_dist_km", "holding"), 2))
        macro(f"{key}AcqDv", pm(m("dv_mps", "acquisition"), sd("dv_mps", "acquisition"), 2))
        macro(f"{key}HoldRatio", pm(m("lqr_ratio", "holding"), sd("lqr_ratio", "holding"), 2))

    # linear / cubic fuel, per training seed (seed k vs seed k)
    hold ={r["model"]: float(r["dv_mps"]) for r in load("seed_study.csv")
            if r["model"] and r["scenario"] == "holding"}
    acq = {r["model"]: float(r["dv_mps"]) for r in load("seed_study.csv")
           if r["model"] and r["scenario"] == "acquisition"}
    rh = [hold[l_] / hold[c] for l_, c in zip(LINEAR, CUBIC)]
    ra = [acq[l_] / acq[c] for l_, c in zip(LINEAR, CUBIC)]
    macro("linCubHoldMin", num(min(rh), 1))
    macro("linCubHoldMax", num(max(rh), 1))
    macro("linCubAcqMin", num(min(ra), 1))
    macro("linCubAcqMax", num(max(ra), 1))
    # no overlap between configurations in either scenario
    for s, d in (("holding", hold), ("acquisition", acq)):
        if max(d[c] for c in CUBIC) >= min(d[l_] for l_ in LINEAR):
            print(f"WARNING: cubic and linear overlap in {s}; text claims they do not")

    def row(label, v, kept):
        return (rf"{label} & {v[0]} & {v[1]} & {v[2]} & {v[3]} & {kept} \\")

    def fmt_single(t):
        return (num(t[0], 3), f"{num(t[1], 2)} / {num(t[2], 2)}", num(t[3], 2), f"{t[4]:.0f}")

    lines = [
        rf"No control & 0 & lost after {np.mean(days_h):.0f} d & 0 & lost after "
        rf"{np.mean([float(r['days_survived']) for r in coast_a]):.0f} d & 0\,\% \\",
        row(r"LQR, $\rho = 3$", fmt_single(lqr), f"{lqr[5]:.0%}".replace("%", r"\,\%")),
        row(r"DQN (run 2, seed 0)", fmt_single(dqn), f"{dqn[5]:.0%}".replace("%", r"\,\%")),
    ]
    for config, label in (("linear", r"PPO, linear map ($p=1$)"),
                          ("cubic", r"PPO, cubic map ($p=3$)")):
        m, sd = cfg(config)
        kept = min(m("survival", s) for s in ("holding", "acquisition"))
        cells = (pm(m("dv_mps", "holding"), sd("dv_mps", "holding"), 3),
                 pm(m("mean_dist_km", "holding"), sd("mean_dist_km", "holding"), 2) + " / " +
                 pm(m("rms_dist_km", "holding"), sd("rms_dist_km", "holding"), 2),
                 pm(m("dv_mps", "acquisition"), sd("dv_mps", "acquisition"), 2),
                 pm(m("mean_dist_km", "acquisition"), sd("mean_dist_km", "acquisition"), 0))
        lines.append(row(label, cells, f"{kept:.0%}".replace("%", r"\,\%")))
    write_table("tab_main.tex", r"""
\begin{tabular}{lccccc}
\toprule
& \multicolumn{2}{c}{Holding (start at L1)} & \multicolumn{2}{c}{Recovery (start 1000 km)} & \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Controller & $\Delta v$ [m/s] & mean / RMS dist.\ [km] & $\Delta v$ [m/s] & mean dist.\ [km] & Kept \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}""")


# ---------------------------------------------------------------- 4. same-accuracy ratios
def ratios():
    rows = load("seed_study.csv")
    lqr = load("seed_study_lqr.csv")
    macro("sweepRhoCount", str(len({r["rho"] for r in lqr})))
    acq = [r for r in lqr if r["scenario"] == "acquisition" and r["left_branch"] == "True"]
    cheapest = min(acq, key=lambda r: float(r["dv_mps"]))
    macro("cheapRho", sig(float(cheapest["rho"]), 2))
    macro("cheapDv", num(float(cheapest["dv_mps"]), 2))
    macro("cheapDist", f"{float(cheapest['mean_dist_km']):.0f}")

    per = {(r["model"], r["scenario"]): r for r in rows if r["model"]}
    lines = []
    for config, models in (("cubic", CUBIC), ("linear", LINEAR)):
        for k, name in enumerate(models):
            cells = []
            for scen in ("holding", "acquisition"):
                r = per[(name, scen)]
                if r["vs_lqr_branch"] == "inside":
                    cells.append(num(float(r["lqr_ratio"]), 2))
                else:
                    cells.append(rf"dominated ($\geq {float(r['lqr_ratio_vs_cheapest']):.2f}$)")
            step = int(float(per[(name, "holding")]["best_ckpt_step"]))
            steps = f"{step / 1e6:.2f}M" if step >= 1e6 else f"{step // 1000}k"
            lines.append(rf"{config} & {k} & {cells[0]} & {cells[1]} & {steps} \\")
        lines.append(r"\addlinespace")
    agg = {(r["config"], r["train_seed"]): r for r in rows
           if not r["model"] and r["scenario"] == "holding"}
    for config in ("cubic", "linear"):
        m, s = float(agg[(config, "mean")]["lqr_ratio"]), float(agg[(config, "std")]["lqr_ratio"])
        lines.append(rf"{config} & mean $\pm$ std & ${m:.2f} \pm {s:.2f}$ & -- & \\")
    hold = [float(per[(n, "holding")]["lqr_ratio"]) for n in CUBIC]
    macro("cubRatioMin", num(min(hold), 1))
    macro("cubSeedZeroHoldRatio", num(next(float(r["lqr_ratio"]) for r in load("seed_study.csv")
                                           if r["model"] == "ppo_l1"
                                           and r["scenario"] == "holding"), 2))
    macro("cubRatioMax", num(max(hold), 1))
    acqr = [float(per[(n, "acquisition")]["lqr_ratio"]) for n in CUBIC
            if per[(n, "acquisition")]["vs_lqr_branch"] == "inside"]
    macro("cubAcqRatioMin", num(min(acqr), 1))
    macro("cubAcqRatioMax", num(max(acqr), 1))
    steps = [int(float(per[(n, "holding")]["best_ckpt_step"])) for n in CUBIC]
    macro("cubBestMin", f"{min(steps) // 1000}k")
    macro("cubBestMax", f"{max(steps) // 1000}k")
    steps = [int(float(per[(n, "holding")]["best_ckpt_step"])) for n in LINEAR]
    macro("linBestMin", f"{min(steps) / 1e6:.1f}M")
    macro("linBestMax", f"{max(steps) / 1e6:.2f}M")
    write_table("tab_ratio.tex", r"""
\begin{tabular}{llccc}
\toprule
Thrust map & Training seed & Holding & Recovery & Best checkpoint \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}""")


# ---------------------------------------------------------------- 5. robustness
def robustness():
    rs = load("robustness_seeds.csv")
    r0 = load("robustness.csv")                  # has DQN (training seed 0 run only)

    def sel(rows, sweep, level, scen, ctrl):
        out = [r for r in rows if r["sweep"] == sweep and float(r["level"]) == level
               and r["scenario"] == scen and r["controller"] == ctrl]
        if not out:
            raise RuntimeError(f"no rows for {ctrl} in {sweep} {level} {scen}")
        return out

    def cell(rows, sweep, level, scen, ctrl):
        s = sel(rows, sweep, level, scen, ctrl)
        return mean_of(s, "dv_mps"), mean_of(s, "rms_late_km")

    def rng(vals, nd):
        lo, hi = min(vals), max(vals)
        return f"{lo:.{nd}f}" if f"{lo:.{nd}f}" == f"{hi:.{nd}f}" else f"{lo:.{nd}f}--{hi:.{nd}f}"

    def kept(rows, level, ctrl):
        s = sel(rows, "offset", level, "acquisition", ctrl)
        return np.mean([r["survived"] == "True" for r in s])

    def pct(v):
        return f"{100 * v:.0f}" + r"\,\%"

    lines = []
    for label, sweep, level in ((r"All errors $\times 0$", "noise", 0.0),
                                (r"All errors $\times 1$", "noise", 1.0),
                                (r"All errors $\times 8$", "noise", 8.0),
                                (r"Unmodelled force $\times 100$", "disturbance", 100.0)):
        lq = cell(rs, sweep, level, "holding", "LQR")
        pp = [cell(rs, sweep, level, "holding", m) for m in CUBIC]
        dq = cell(r0, sweep, level, "holding", "dqn_l1_run2")
        lines.append(
            rf"{label} & {lq[0]:.2f} / {lq[1]:.1f} & "
            rf"{rng([p[0] for p in pp], 2)} / {rng([p[1] for p in pp], 1)} & "
            rf"{dq[0]:.2f} / {dq[1]:.1f} \\")
    lines.append(r"\midrule")
    for level in (2000.0, 3000.0, 5000.0):
        km = f"{level:,.0f}".replace(",", "{,}")
        lines.append(
            rf"Start {km} km: kept & {pct(kept(rs, level, 'LQR'))} "
            rf"(sat.\ {pct(kept(rs, level, 'LQR (sat.)'))}) & "
            + " / ".join(f"{100 * kept(rs, level, m):.0f}" for m in CUBIC) + r"\,\%"
            + rf" & {pct(kept(r0, level, 'dqn_l1_run2'))} \\")
    write_table("tab_robust.tex", r"""
\begin{tabular}{lccc}
\toprule
Sweep & LQR & PPO cubic (seeds 0 / 1 / 2) & DQN \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}""")

    # numbers used in the text
    nom = [cell(rs, "noise", 1.0, "holding", m)[0] / cell(rs, "noise", 1.0, "holding", "LQR")[0]
           for m in CUBIC]
    hi = [cell(rs, "noise", 8.0, "holding", m)[0] / cell(rs, "noise", 8.0, "holding", "LQR")[0]
          for m in CUBIC]
    macro("noiseOverNomMin", num(min(nom), 1))
    macro("noiseOverNomMax", num(max(nom), 1))
    macro("noiseOverHiMin", num(min(hi), 1))
    macro("noiseOverHiMax", num(max(hi), 1))
    lost = sum(r["survived"] != "True" for r in rs
               if r["sweep"] in ("noise", "disturbance"))
    macro("noiseLost", str(lost))

    # which runs are lost at 3000 km, by direction (angle = seed index mod 4)
    angles = (0, 90, 180, 270)
    seeds = list(TEST_SEEDS)
    lost_dirs = {}
    for ctrl in ("LQR (sat.)", *CUBIC):
        s = sel(rs, "offset", 3000.0, "acquisition", ctrl)
        lost_dirs[ctrl] = sorted({angles[seeds.index(int(r["seed"])) % 4]
                                  for r in s if r["survived"] != "True"})
        nlost = sum(r["survived"] != "True" for r in s)
        print(f"  3000 km, {ctrl}: lost {nlost} runs, directions {lost_dirs[ctrl]}")
    macro("satLostThree", str(sum(r["survived"] != "True"
                                  for r in sel(rs, "offset", 3000.0, "acquisition", "LQR (sat.)"))))
    s0 = [r for r in sel(rs, "offset", 3000.0, "acquisition", "ppo_l1")
          if angles[seeds.index(int(r["seed"])) % 4] in (0, 180)]
    macro("ppoThreeDv", f"{np.mean([float(r['dv_mps']) for r in s0]):.0f}")
    fin = [float(r["rms_late_km"]) for r in s0]
    macro("ppoThreeLateMin", f"{min(fin):.0f}")
    macro("ppoThreeLateMax", f"{max(fin):.0f}")

    # unlimited LQR: largest commanded thrust over the 5000 km runs
    lqr = LQRController(rho=3.0)
    peak = 0.0
    for i, seed in enumerate(seeds):
        a = math.radians(angles[i % 4])
        sim = StationKeepingSim(seed=seed)
        log = []
        run_episode(sim, lambda o: log.append(lqr(o)) or log[-1],
                    offset_km=(5000 * math.cos(a), 5000 * math.sin(a)))
        peak = max(peak, max(float(np.hypot(*u)) for u in log) / MPS2)
    macro("lqrPeakFive", sci(peak, 2))


# ---------------------------------------------------------------- 6. thrust logs
def thrust_logs():
    """Commanded thrust per day, holding scenario, test seed 100."""
    def log_of(ctrl):
        sim = StationKeepingSim(seed=TEST_SEEDS.start)
        log = []
        run_episode(sim, lambda o: log.append(np.asarray(ctrl(o), float)) or log[-1],
                    offset_km=(0.0, 0.0))
        return np.array([np.hypot(*u) for u in log]) / MPS2          # m/s^2

    lqr = log_of(LQRController(rho=3.0))
    ppo = log_of(load_policy(ROOT / "models", "ppo_l1")[1])
    lin = log_of(load_policy(ROOT / "models", "ppo_l1_linear")[1])
    macro("thrLqrMedian", sci(np.median(lqr), 3))
    macro("thrPpoMedian", sci(np.median(ppo), 3))
    macro("thrLinMedian", sci(np.median(lin), 2))
    macro("thrLqrBig", str(int((lqr > 1e-8).sum())))
    macro("thrPpoBig", str(int((ppo > 1e-8).sum())))
    macro("thrLinBig", str(int((lin > 1e-8).sum())))
    macro("thrDays", str(len(lqr)))

    for name, key in (("dqn_l1", "One"), ("dqn_l1_run2", "Two")):
        t = log_of(load_policy(ROOT / "models", name)[1])
        levels = {"Coast": t < 1e-12,
                  "Small": np.isclose(t, 1e-8, rtol=1e-6, atol=0.0),
                  "Mid": np.isclose(t, 1e-7, rtol=1e-6, atol=0.0),
                  "Big": np.isclose(t, 1e-6, rtol=1e-6, atol=0.0)}
        for lv, mask in levels.items():
            macro(f"dqn{key}{lv}", str(int(mask.sum())))
        if sum(int(m.sum()) for m in levels.values()) != len(t):
            raise RuntimeError(f"{name}: commanded thrust outside the discrete levels")
    cubic_a = (np.median(lqr) / 1e-6) ** (1 / 3)
    macro("cubicActionForHold", num(cubic_a, 2))
    macro("linearActionForHold", sci(np.median(lqr) / 1e-6, 1))


# ---------------------------------------------------------------- 7. hyperparameters
def hyperparameters():
    dqn = json.loads((ROOT / "models" / "dqn_l1_run2.json").read_text())
    ppo = json.loads((ROOT / "models" / "ppo_l1.json").read_text())
    for name in (*CUBIC, *LINEAR):
        cfg = json.loads((ROOT / "models" / f"{name}.json").read_text())["train"]
        for k in ("steps", "n_envs", "n_steps", "lr", "gamma", "log_std_init", "w_pos", "w_fuel"):
            if cfg[k] != ppo["train"][k]:
                raise RuntimeError(f"{name}: {k} differs from ppo_l1; table would be wrong")
    macro("ppoSteps", f"{ppo['train']['steps'] / 1e6:.0f}M")
    macro("dqnSteps", f"{dqn['train']['steps'] / 1e6:.0f}M")
    macro("ppoEnvs", str(ppo["train"]["n_envs"]))
    macro("wPos", str(ppo["train"]["w_pos"]))
    macro("dqnTwoWPos", str(dqn["train"]["w_pos"]))
    macro("dqnOneWPos", str(json.loads((ROOT / "models" / "dqn_l1.json").read_text())
                            ["train"]["w_pos"]))
    macro("wFuel", f"{ppo['train']['w_fuel']:g}")


# ---------------------------------------------------------------- 8. paper figures
COL = {"LQR": "#2471a3", "cubic": "#d68910", "linear": "#7d3c98", "DQN": "#c0392b"}
SEED_MARKERS = ("o", "s", "^")


# ---------------------------------------------------------------- 7. model mismatch
def mismatch():
    """Phase 7 (scripts/12_model_mismatch.py): ER3BP + SRP unknown to the controllers."""
    from scipy.optimize import brentq

    from cr3bp.evaluation import perturbation_for
    from cr3bp.perturbations import (AREA_TO_MASS_DEFAULT, CR_DEFAULT, E_EARTH, P_SUN_NPM2,
                                     SRP_DEFAULT_MPS2, Perturbation)

    mu = MU_SUN_EARTH
    l1x = lagrange_points(mu)["L1"][0]
    a0 = Perturbation(srp_mps2=SRP_DEFAULT_MPS2).a0
    dodx = lambda x: (x - (1 - mu - a0) * (x + mu) / abs(x + mu) ** 3  # noqa: E731
                      - mu * (x - 1 + mu) / abs(x - 1 + mu) ** 3)
    shift_km = (brentq(dodx, l1x - 1e-3, l1x + 1e-4, xtol=1e-16) - l1x) * AU_KM
    macro("eEarth", f"{E_EARTH:.4f}")
    macro("srpP", sci(P_SUN_NPM2, 3))
    macro("srpCr", f"{CR_DEFAULT:.1f}")
    macro("srpAm", f"{AREA_TO_MASS_DEFAULT:g}")
    macro("srpAccel", sci(SRP_DEFAULT_MPS2, 2))
    macro("srpPctLimit", f"{100 * SRP_DEFAULT_MPS2 / 1e-6:.0f}")
    macro("srpDvYear", num(SRP_DEFAULT_MPS2 * 365.25 * 86400, 1))
    macro("srpOverLqrHold", f"{SRP_DEFAULT_MPS2 * 365.25 * 86400 / values['lqr_hold_dv']:.0f}")
    macro("srpShiftKm", f"{abs(shift_km):.0f}")

    rows = load("model_mismatch.csv")
    cls = load("model_mismatch_classical.csv")
    parts = load("model_mismatch_parts.csv")
    f = lambda r, k: float(r[k])  # noqa: E731

    def one(fam, k, scen, seed):
        return next(r for r in rows if r["family"] == fam and float(r["k"]) == k
                    and r["scenario"] == scen and r["train_seed"] == seed)

    def seeds(fam, k, scen):
        return [r for r in rows if r["family"] == fam and float(r["k"]) == k
                and r["scenario"] == scen and r["train_seed"] not in ("mean", "std")]

    macro("mmDesigns", str(len({(r["family"], r["r_ref_km"], r["rho"]) for r in cls})))
    lqr1 = one("LQR", 1.0, "holding", "-1")
    macro("mmLqrHoldDvKone", num(f(lqr1, "dv_mps"), 2))
    macro("mmLqrHoldDistKone", f"{f(lqr1, 'mean_dist_km'):.0f}")
    macro("mmLqrRatioKone", num(f(lqr1, "best_classical_ratio"), 2))
    lqr0 = one("LQR", 0.0, "holding", "-1")
    macro("mmDvGrowthKone", f"{f(lqr1, 'dv_mps') / f(lqr0, 'dv_mps'):.0f}")
    # cheapest classical design at k = 1 (parks near the shifted equilibrium)
    c1 = [r for r in cls if float(r["k"]) == 1.0 and r["scenario"] == "holding"
          and float(r["survival"]) == 1.0]
    cheap = min(c1, key=lambda r: f(r, "dv_mps"))
    macro("mmCheapFamKone", cheap["family"])
    macro("mmCheapDvKone", num(f(cheap, "dv_mps"), 2))
    macro("mmCheapDistKone", f"{f(cheap, 'mean_dist_km'):.0f}")
    # tightest LQR (any rho / r_ref) vs tightest of all at k = 4, holding
    c4 = [r for r in cls if float(r["k"]) == 4.0 and r["scenario"] == "holding"
          and float(r["survival"]) == 1.0]
    lq4 = [r for r in c4 if r["family"] == "LQR" and float(r["r_ref_km"]) == 1000.0]
    macro("mmLqrTightKfour", f"{min(f(r, 'mean_dist_km') for r in lq4):.0f}")

    # PPO / DR-PPO ratios to the best classical design
    def rng_ratio(fam, scen, ks, key="best_classical_ratio"):
        v = [f(r, key) for k in ks for r in seeds(fam, k, scen)]
        return min(v), max(v)

    pert = (0.5, 1.0, 2.0, 4.0)
    lo, hi = rng_ratio("PPO", "holding", pert)
    macro("mmPpoHoldMin", num(lo, 2))
    macro("mmPpoHoldMax", num(hi, 2))
    lo, hi = rng_ratio("PPO", "acquisition", pert)
    macro("mmPpoAcqMin", num(lo, 2))
    macro("mmPpoAcqMax", num(hi, 2))
    lo, hi = rng_ratio("DR-PPO", "holding", pert)
    macro("mmDrHoldMin", num(lo, 2))
    macro("mmDrHoldMax", num(hi, 2))
    lo, hi = rng_ratio("DR-PPO", "acquisition", pert)
    macro("mmDrAcqMin", num(lo, 2))
    macro("mmDrAcqMax", num(hi, 2))
    lo, hi = rng_ratio("DR-PPO", "holding", pert, "excess_dv_mps")
    macro("mmDrExcessMin", num(lo, 2))
    macro("mmDrExcessMax", num(hi, 2))
    dr1 = one("DR-PPO", 1.0, "holding", "mean")
    macro("mmDrDistKone", num(f(dr1, "mean_dist_km"), 1))
    macro("mmDrDvKone", num(f(dr1, "dv_mps"), 2))
    d = [f(r, "mean_dist_km") for k in pert for r in seeds("DR-PPO", k, "holding")]
    macro("mmDrDistMin", num(min(d), 1))
    macro("mmDrDistMax", num(max(d), 1))
    dr0 = one("DR-PPO", 0.0, "holding", "mean")
    macro("mmDrDistKzero", num(f(dr0, "mean_dist_km"), 1))
    macro("mmDrRatioKzero", num(f(dr0, "best_classical_ratio"), 1))
    rl = [r for r in rows if r["family"] in ("PPO", "DR-PPO")
          and r["train_seed"] not in ("mean", "std")]
    macro("mmRlRuns", str(len(rl)))
    macro("mmRlDominated", str(sum(f(r, "dominated") == 1.0 for r in rl)))
    best_fam = []
    for r in rl:
        pts = [c for c in cls if float(c["k"]) == float(r["k"]) and c["scenario"] == r["scenario"]
               and float(c["survival"]) == 1.0
               and f(c, "mean_dist_km") <= f(r, "mean_dist_km")]
        best_fam.append(min(pts, key=lambda c: f(c, "dv_mps"))["family"])
    macro("mmBiasBest", str(best_fam.count("Bias-LQR")))
    macro("mmRlKept", f"{100 * np.mean([f(r, 'survival') for r in rl]):.0f}")

    # eccentricity alone: LQR rho = 1, holding, k = 4, vs nominal
    e4 = [r for r in parts if float(r["k"]) == 4.0 and r["effect"] == "eccentricity only"
          and r["family"] == "LQR" and r["scenario"] == "holding"][0]
    macro("mmEccDvKfour", num(f(e4, "dv_mps"), 3))
    macro("mmNomDvLqr", num(f(lqr0, "dv_mps"), 3))
    macro("mmEccKfour", f"{4 * E_EARTH:.3f}")

    # DR-PPO's sunward bias at k = 0 (days 100-365, holding, test seeds)
    _, dr_ctrl = load_policy(ROOT / "models", "ppo_dr_s0")
    xs = []
    for seed in TEST_SEEDS:
        sim = StationKeepingSim(seed=seed, perturbation=perturbation_for(0.0, seed))
        xs.append(run_episode(sim, dr_ctrl, offset_km=(0.0, 0.0))["pos_km"][100:, 0].mean())
    macro("mmDrSunwardKzero", num(-float(np.mean(xs)), 1))

    # table
    lines = []
    for scen, title in (("holding", "Holding"), ("acquisition", "Recovery")):
        lines.append(rf"\multicolumn{{8}}{{l}}{{\emph{{{title}}}}} \\")
        for k in (0.0, 0.5, 1.0, 2.0, 4.0):
            def cell(r):
                dist = f(r, "mean_dist_km")
                return rf"{f(r, 'dv_mps'):.2f} ({dist:.0f})" if dist >= 10 else \
                    rf"{f(r, 'dv_mps'):.2f} ({dist:.1f})"
            cells = [cell(one("LQR", k, scen, "-1")), cell(one("Bias-LQR", k, scen, "-1")),
                     cell(one("PPO", k, scen, "mean")), cell(one("DR-PPO", k, scen, "mean"))]
            for fam in ("PPO", "DR-PPO"):
                m, sd = one(fam, k, scen, "mean"), one(fam, k, scen, "std")
                cells.append(rf"${f(m, 'best_classical_ratio'):.2f} \pm "
                             rf"{f(sd, 'best_classical_ratio'):.2f}$")
            lines.append(rf"{k:g} & " + " & ".join(cells) + r" \\")
        if scen == "holding":
            lines.append(r"\addlinespace")
    write_table("tab_mismatch.tex", r"""
\begin{tabular}{lcccccc}
\toprule
 & \multicolumn{4}{c}{$\dv$ [m/s] (mean distance [km])} & \multicolumn{2}{c}{$\times$ best classical} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-7}
$k$ & LQR & Bias-LQR & PPO & DR-PPO & PPO & DR-PPO \\
\midrule
""" + "\n".join(lines).replace(r"\multicolumn{8}", r"\multicolumn{7}") + r"""
\bottomrule
\end{tabular}""")



def _savefig(fig, name):
    """Byte-stable PDFs: no creation date or producer in the metadata (with
    SOURCE_DATE_EPOCH set at import, see the top of this file)."""
    fig.savefig(ROOT / "figures" / name, metadata={"CreationDate": None, "ModDate": None,
                                                  "Producer": None, "Creator": None})


def _style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
        "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "lines.linewidth": 1.4, "pdf.fonttype": 42,
        "font.family": "serif", "mathtext.fontset": "cm",
    })
    return plt


def _plain_log(ax, axis="both"):
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    fmt = FuncFormatter(lambda v, _: f"{v:g}")
    axes = {"x": [ax.xaxis], "y": [ax.yaxis], "both": [ax.xaxis, ax.yaxis]}[axis]
    for a in axes:
        # label 1-2-5 per decade only on short axes: on wide ones the labels
        # collide ("50100", audit), so thin them to 1-3 or 1 per decade
        lo, hi = (ax.get_xlim() if a is ax.xaxis else ax.get_ylim())
        span = np.log10(hi / lo) if lo > 0 and hi > lo else 1.0
        subs = (1.0, 2.0, 5.0) if span <= 1.7 else (1.0, 3.0) if span <= 2.6 else (1.0,)
        a.set_major_locator(LogLocator(base=10, subs=subs))
        a.set_major_formatter(fmt)
        a.set_minor_formatter(NullFormatter())


def figures():
    """Compact, print-sized versions of the seed-study and robustness figures,
    drawn from the CSVs (no simulation), saved as vector PDF in figures/."""
    plt = _style()
    lqr = load("seed_study_lqr.csv")
    per = [r for r in load("seed_study.csv") if r["model"]]

    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.9))
    titles = {"holding": "(a) Holding at $L_1$", "acquisition": "(b) Recovery from 1000 km"}
    for ax, scen in zip(axes, ("holding", "acquisition")):
        pts = [r for r in lqr if r["scenario"] == scen]
        x = np.array([float(r["mean_dist_km"]) for r in pts])
        y = np.array([float(r["dv_mps"]) for r in pts])
        left = np.array([r["left_branch"] == "True" for r in pts])
        k = int(np.flatnonzero(left).max())
        ax.plot(x[:k + 1], y[:k + 1], "-", color=COL["LQR"], zorder=1)
        ax.plot(x[k:], y[k:], ":", color=COL["LQR"], lw=1.1, zorder=1)
        for r in per:
            if r["scenario"] != scen:
                continue
            ax.plot(float(r["mean_dist_km"]), float(r["dv_mps"]),
                    SEED_MARKERS[int(r["train_seed"])], color=COL[r["config"]], ms=6,
                    mec="white", mew=0.8, zorder=3)
        ax.set_xscale("log")
        ax.set_yscale("log")
        _plain_log(ax)
        ax.set_xlabel("mean distance from $L_1$ [km]")
        ax.set_title(titles[scen], loc="left")
        ax.grid(True, which="major", color="#e6e6e6", lw=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel(r"$\Delta v$ over one year [m/s]")
    axes[0].set_xlim(0.33, 2.6)
    axes[0].text(1.6, 0.034, "LQR", color=COL["LQR"], fontsize=7.5, va="bottom")
    axes[1].text(320, 1.33, "LQR,\nlazier gains", color=COL["LQR"], fontsize=7, ha="center",
                 va="top")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=COL["LQR"], label="LQR, $\\rho$ up to the $\\Delta v$ minimum"),
               Line2D([], [], ls="", marker="o", color=COL["cubic"], label="PPO, cubic map"),
               Line2D([], [], ls="", marker="o", color=COL["linear"], label="PPO, linear map")]
    handles += [Line2D([], [], ls="", marker=m, color="#555555", mfc="none",
                       label=f"training seed {i}") for i, m in enumerate(SEED_MARKERS)]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.01), handletextpad=0.3, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    _savefig(fig, "paper_seed_study.pdf")
    plt.close(fig)

    # robustness: fuel vs noise, kept vs offset, accuracy vs unmodelled force
    rs = load("robustness_seeds.csv")

    def agg(sweep, scen, ctrl, key):
        out = []
        levels = sorted({float(r["level"]) for r in rs if r["sweep"] == sweep})
        for lv in levels:
            s = [r for r in rs if r["sweep"] == sweep and float(r["level"]) == lv
                 and r["scenario"] == scen and r["controller"] == ctrl]
            if key == "kept":
                out.append(100 * np.mean([r["survived"] == "True" for r in s]))
            else:
                out.append(mean_of(s, key))
        return np.array(levels), np.array(out)

    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.35))
    lines = [("LQR", "LQR", "-", COL["LQR"], None),
             ("LQR (sat.)", "LQR, saturated", "--", "#85c1e9", None)]
    lines += [(m, f"PPO cubic, seed {i}", "-", COL["cubic"], SEED_MARKERS[i])
              for i, m in enumerate(CUBIC)]
    panels = (("noise", "holding", "dv_mps", "(a) All errors $\\times k$ (holding)",
               r"$\Delta v$ [m/s]", "error scale $k$"),
              ("disturbance", "holding", "rms_late_km", "(b) Unmodelled force $\\times k$",
               "RMS distance, days 183–365 [km]", "force scale $k$"),
              ("offset", "acquisition", "kept", "(c) Large start offsets",
               "runs kept 1 year [%]", "start offset [km]"))
    for ax, (sweep, scen, key, title, ylabel, xlabel) in zip(axes, panels):
        for ctrl, label, ls, c, mk in lines:
            if sweep != "offset" and ctrl == "LQR (sat.)":
                continue                         # never saturates at these levels
            x, y = agg(sweep, scen, ctrl, key)
            keep = x > 0
            ax.plot(x[keep], y[keep], ls, color=c, marker=mk or "", ms=3.5, lw=1.2,
                    label=label, zorder=4 if "sat" in ctrl else 2)
        ax.set_xscale("log")
        _plain_log(ax, "x")
        if key != "kept":
            ax.set_yscale("log")
            _plain_log(ax, "y")
        else:
            ax.set_ylim(-5, 105)
        ax.set_title(title, loc="left")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(True, which="major", color="#e6e6e6", lw=0.5)
        ax.set_axisbelow(True)
    h, lab = axes[2].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.02),
               handletextpad=0.4, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=1.2)
    _savefig(fig, "paper_robustness.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- 8. memory and residual RL
def phase8():
    """Phase 8 (scripts/13 and 14): RL with memory and residual RL on Bias-LQR."""
    rows = load("phase8.csv")
    conf = load("confirmation.csv")
    f = lambda r, k: float(r[k])  # noqa: E731
    seeds = lambda fam, k, scen: [r for r in rows if r["family"] == fam  # noqa: E731
                                  and float(r["k"]) == k and r["scenario"] == scen
                                  and r["train_seed"] not in ("mean", "std", "-1")]
    one = lambda fam, k, scen, st: next(r for r in rows if r["family"] == fam  # noqa: E731
                                        and float(r["k"]) == k and r["scenario"] == scen
                                        and r["train_seed"] == st)
    pert = (0.5, 1.0, 2.0, 4.0)
    # memory
    mem_vs_dr = [f(one("MEM-PPO", k, s, "mean"), "best_classical_ratio")
                 / f(one("DR-PPO", k, s, "mean"), "best_classical_ratio")
                 for k in (0.0, *pert) for s in ("holding", "acquisition")]
    macro("peMemWorseCases", str(sum(v > 1 for v in mem_vs_dr)))
    macro("peMemCases", str(len(mem_vs_dr)))
    m0 = one("MEM-PPO", 0.0, "holding", "mean")
    macro("peMemHoldDvKzero", num(f(m0, "dv_mps"), 2))
    macro("peMemHoldRatioKzero", num(f(m0, "best_classical_ratio"), 1))
    d = [f(r, "mean_dist_km") for k in pert for r in seeds("MEM-PPO", k, "holding")]
    macro("peMemDistMin", num(min(d), 1))
    macro("peMemDistMax", f"{max(d):.0f}")
    # residual
    nd = [r for k in (0.5, 1.0, 2.0) for r in seeds("RES-PPO", k, "holding")]
    macro("peResNondomCases", str(sum(f(r, "dominated") == 0 for r in nd)))
    macro("peResNondomOf", str(len(nd)))
    env = [f(one("RES-PPO", k, "holding", "mean"), "envelope_ratio") for k in (0.5, 1.0, 2.0)]
    macro("peResEnvMin", f"{min(env):.3f}")
    macro("peResEnvMax", f"{max(env):.3f}")
    acq = [f(r, "envelope_ratio") for k in (0.0, *pert) for r in seeds("RES-PPO", k, "acquisition")]
    macro("peResAcqMin", num(min(acq), 2))
    macro("peResAcqMax", num(max(acq), 2))
    macro("peResAcqDom", str(sum(f(r, "dominated") == 1 for k in (0.0, *pert)
                                 for r in seeds("RES-PPO", k, "acquisition"))))
    macro("peResAcqOf", str(len(acq)))
    b1, r1 = one("RES base", 1.0, "holding", "-1"), one("RES-PPO", 1.0, "holding", "mean")
    macro("peBaseDistKone", f"{f(b1, 'mean_dist_km'):.0f}")
    macro("peBaseDvKone", num(f(b1, "dv_mps"), 2))
    macro("peResDistKone", num(f(r1, "mean_dist_km"), 1))
    macro("peResDvKone", num(f(r1, "dv_mps"), 2))
    # confirmation (seeds 200-299)
    macro("peConfEnvMin", f"{min(f(r, 'envelope_ratio') for r in conf):.3f}")
    macro("peConfEnvMax", f"{max(f(r, 'envelope_ratio') for r in conf):.3f}")
    macro("peConfLoMin", f"{min(f(r, 'ci_low') for r in conf):.3f}")
    macro("peConfHiMax", f"{max(f(r, 'ci_high') for r in conf):.3f}")
    macro("peConfDominated", str(sum(f(r, "dominated") == 1 for r in conf)))
    macro("peConfCases", str(len(conf)))
    macro("peConfBelow", str(sum(f(r, "ci_high") < 1.0 for r in conf)))
    macro("peConfAbove", str(sum(f(r, "ci_low") > 1.0 for r in conf)))
    fs = load("frontier_search.csv")
    macro("peFsDesigns", str(int(float(fs[0]["n_designs"]))))
    macro("peFsCases", str(len(fs)))
    macro("peFsDominated", str(sum(f(r, "dominated") == 1 for r in fs)))
    macro("peFsBelow", str(sum(f(r, "envelope_ratio") < 1 for r in fs)))
    macro("peFsEnvMin", f"{min(f(r, 'envelope_ratio') for r in fs):.4f}")
    macro("peFsEnvMax", f"{max(f(r, 'envelope_ratio') for r in fs):.4f}")
    macro("peFsMarginMax", f"{100 * (1 - min(f(r, 'envelope_ratio') for r in fs)):.1f}")
    macro("peFsSaveMax", f"{max((1 - f(r, 'envelope_ratio')) * f(r, 'dv_mps') for r in fs):.3f}")

    lines = []
    for scen, title in (("holding", "Holding"), ("acquisition", "Recovery")):
        lines.append(rf"\multicolumn{{5}}{{l}}{{\emph{{{title}}}}} \\")
        for k in (0.0, *pert):
            cells = []
            for fam in ("DR-PPO", "MEM-PPO", "RES-PPO"):
                m, sd = one(fam, k, scen, "mean"), one(fam, k, scen, "std")
                cells.append(rf"${f(m, 'best_classical_ratio'):.3f} \pm "
                             rf"{f(sd, 'best_classical_ratio'):.3f}$")
            dom = sum(f(r, "dominated") == 0 for r in seeds("RES-PPO", k, scen))
            lines.append(rf"{k:g} & " + " & ".join(cells) + rf" & {dom}/5 \\")
        if scen == "holding":
            lines.append(r"\addlinespace")
    write_table("tab_phase8.tex", r"""
\begin{tabular}{lcccc}
\toprule
 & \multicolumn{3}{c}{$\dv$ $\times$ best classical at same accuracy} & RES-PPO seeds \\
\cmidrule(lr){2-4}
$k$ & DR-PPO & MEM-PPO & RES-PPO & not dominated \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}""")


def mismatch_figure():
    """Compact fuel/accuracy plane at k = 0, 1, 4 for the paper (from the CSVs)."""
    plt = _style()
    cls = load("model_mismatch_classical.csv")
    rows = [r for r in load("model_mismatch.csv")
            if r["family"] in ("PPO", "DR-PPO") and r["train_seed"] not in ("mean", "std")]
    col = {"LQR": "#2471a3", "LQI": "#1e8449", "Bias-LQR": "#5d6d7e",
           "PPO": "#d68910", "DR-PPO": "#c0392b"}
    fig, axes = plt.subplots(2, 3, figsize=(6.3, 4.3))
    for i, scen in enumerate(("holding", "acquisition")):
        for j, k in enumerate((0.0, 1.0, 4.0)):
            ax = axes[i, j]
            for fam in ("LQR", "LQI", "Bias-LQR"):
                pts = sorted(((float(c["mean_dist_km"]), float(c["dv_mps"])) for c in cls
                              if float(c["k"]) == k and c["scenario"] == scen
                              and c["family"] == fam and float(c["survival"]) == 1.0))
                env, best = [], float("inf")
                for d, v in pts:
                    if v < best:
                        env.append((d, v))
                        best = v
                ax.plot(*zip(*env), "-", color=col[fam], lw=1.2, label=fam)
            for fam, mk in (("PPO", "o"), ("DR-PPO", "^")):
                sel = [r for r in rows if r["family"] == fam and float(r["k"]) == k
                       and r["scenario"] == scen]
                ax.plot([float(r["mean_dist_km"]) for r in sel], [float(r["dv_mps"]) for r in sel],
                        mk, color=col[fam], ms=3.5, mec="white", mew=0.4, label=fam)
            ax.set_xscale("log")
            ax.set_yscale("log")
            _plain_log(ax)
            ax.set_title(f"({'abc'[j] if i == 0 else 'def'[j]}) "
                         f"{'Holding' if scen == 'holding' else 'Recovery'}, $k = {k:g}$",
                         loc="left")
            ax.grid(True, which="major", color="#e6e6e6", lw=0.5)
            ax.set_axisbelow(True)
            if j == 0:
                ax.set_ylabel(r"$\Delta v$ per year [m/s]")
            if i == 1:
                ax.set_xlabel("mean distance [km]")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=0.8, h_pad=0.8)
    _savefig(fig, "paper_mismatch.pdf")
    plt.close(fig)


def phase8_figure():
    """Paper figure for phase 8: envelopes, RES base, DR/MEM/RES agents (from the CSVs)."""
    plt = _style()
    cls = load("model_mismatch_classical.csv")
    rows = load("phase8.csv")
    col = {"LQR": "#2471a3", "LQI": "#1e8449", "Bias-LQR": "#5d6d7e", "DR-PPO": "#c0392b",
           "MEM-PPO": "#8e44ad", "RES-PPO": "#16a085"}
    fig, axes = plt.subplots(2, 3, figsize=(6.3, 4.3))
    for i, scen in enumerate(("holding", "acquisition")):
        for j, k in enumerate((0.0, 1.0, 4.0)):
            ax = axes[i, j]
            for fam in ("LQR", "LQI", "Bias-LQR"):
                pts = sorted(((float(c["mean_dist_km"]), float(c["dv_mps"])) for c in cls
                              if float(c["k"]) == k and c["scenario"] == scen
                              and c["family"] == fam and float(c["survival"]) == 1.0))
                env, best = [], float("inf")
                for d, v in pts:
                    if v < best:
                        env.append((d, v))
                        best = v
                ax.plot(*zip(*env), "-", color=col[fam], lw=1.1, label=fam)
            b = next(r for r in rows if r["family"] == "RES base" and float(r["k"]) == k
                     and r["scenario"] == scen)
            ax.plot(float(b["mean_dist_km"]), float(b["dv_mps"]), "x", color="black", ms=5,
                    mew=1.2, label="RES base")
            for fam, mk in (("DR-PPO", "^"), ("MEM-PPO", "s"), ("RES-PPO", "o")):
                sel = [r for r in rows if r["family"] == fam and float(r["k"]) == k
                       and r["scenario"] == scen and r["train_seed"] not in ("mean", "std")]
                ax.plot([float(r["mean_dist_km"]) for r in sel],
                        [float(r["dv_mps"]) for r in sel], mk, color=col[fam], ms=3.2,
                        mec="white", mew=0.3, label=fam)
            ax.set_xscale("log")
            ax.set_yscale("log")
            _plain_log(ax)
            ax.set_title(f"({'abc'[j] if i == 0 else 'def'[j]}) "
                         f"{'Holding' if scen == 'holding' else 'Recovery'}, $k = {k:g}$",
                         loc="left")
            ax.grid(True, which="major", color="#e6e6e6", lw=0.5)
            ax.set_axisbelow(True)
            if j == 0:
                ax.set_ylabel(r"$\Delta v$ per year [m/s]")
            if i == 1:
                ax.set_xlabel("mean distance [km]")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=7, frameon=False, bbox_to_anchor=(0.5, -0.01),
               columnspacing=0.9, handletextpad=0.3)
    fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=0.8, h_pad=0.8)
    _savefig(fig, "paper_phase8.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- 9. recurrent PPO
def lstm():
    """Phase 9 (scripts/16): recurrent (LSTM) PPO against DR-PPO and MEM-PPO."""
    p8, rows = load("phase8.csv"), load("phase9.csv")
    f = lambda r, k: float(r[k])  # noqa: E731
    one = lambda rs, fam, k, scen, st: next(r for r in rs if r["family"] == fam  # noqa: E731
                                            and float(r["k"]) == k and r["scenario"] == scen
                                            and r["train_seed"] == st)
    seeds = lambda k, scen: [r for r in rows if r["family"] == "LSTM-PPO"  # noqa: E731
                             and float(r["k"]) == k and r["scenario"] == scen
                             and r["train_seed"] not in ("mean", "std", "-1")]
    ks, pert = (0.0, 0.5, 1.0, 2.0, 4.0), (0.5, 1.0, 2.0, 4.0)
    allr = [r for k in ks for s in ("holding", "acquisition") for r in seeds(k, s)]
    macro("lsCases", str(len(allr)))
    macro("lsWinCases", str(sum(f(r, "vs_dr_ppo") < 1 for r in allr)))
    pr = [r for k in pert for s in ("holding", "acquisition") for r in seeds(k, s)]
    macro("lsPertCases", str(len(pr)))
    macro("lsPertWin", str(sum(f(r, "vs_dr_ppo") < 1 for r in pr)))
    hold = [f(one(rows, "LSTM-PPO", k, "holding", "mean"), "vs_dr_ppo") for k in pert]
    macro("lsHoldSaveMin", f"{100 * (1 - max(hold)):.0f}")
    macro("lsHoldSaveMax", f"{100 * (1 - min(hold)):.0f}")
    case = [f(r, "vs_dr_ppo") for k in pert for r in seeds(k, "holding")]   # audit Ö8
    macro("lsHoldSaveCaseMin", f"{100 * (1 - max(case)):.1f}")
    macro("lsHoldSaveCaseMax", f"{100 * (1 - min(case)):.0f}")
    macro("lsKzeroVsDr", num(f(one(rows, "LSTM-PPO", 0.0, "holding", "mean"), "vs_dr_ppo"), 1))
    macro("lsKzeroDv", num(f(one(rows, "LSTM-PPO", 0.0, "holding", "mean"), "dv_mps"), 2))
    hp = [r for k in pert for r in seeds(k, "holding")]
    macro("lsNondom", str(sum(f(r, "dominated") == 0 for r in hp)))
    macro("lsNondomOf", str(len(hp)))
    hk = [r for k in (1.0, 2.0, 4.0) for r in seeds(k, "holding")]
    macro("lsEnvMin", f"{min(f(r, 'envelope_ratio') for r in hk):.3f}")
    macro("lsEnvMax", f"{max(f(r, 'envelope_ratio') for r in hk):.3f}")
    macro("lsHoldDistMax", num(max(f(r, "mean_dist_km") for r in hk), 1))
    acq = [r for k in ks for r in seeds(k, "acquisition")]
    macro("lsAcqDom", str(sum(f(r, "dominated") == 1 for r in acq)))
    macro("lsAcqOf", str(len(acq)))
    mn = [r for r in load("moon.csv") if r["family"] == "LSTM-PPO" and r["train_seed"] == "mean"
          and r["scenario"] == "holding" and r["condition"] == "Moon"]
    if mn:                                     # scripts/18 run with the LSTM models present
        macro("lsMoonAll", num(float(mn[0]["best_classical_ratio"]), 2))

    lines = []
    for scen, title in (("holding", "Holding"), ("acquisition", "Recovery")):
        lines.append(rf"\multicolumn{{6}}{{l}}{{\emph{{{title}}}}} \\")
        for k in ks:
            cells = []
            for fam, rs in (("DR-PPO", p8), ("MEM-PPO", p8), ("LSTM-PPO", rows)):
                m, sd = one(rs, fam, k, scen, "mean"), one(rs, fam, k, scen, "std")
                cells.append(rf"${f(m, 'best_classical_ratio'):.3f} \pm "
                             rf"{f(sd, 'best_classical_ratio'):.3f}$")
            v = one(rows, "LSTM-PPO", k, scen, "mean")
            nd = sum(f(r, "dominated") == 0 for r in seeds(k, scen))
            lines.append(rf"{k:g} & " + " & ".join(cells)
                         + rf" & {f(v, 'vs_dr_ppo'):.2f} & {nd}/5 \\")
        if scen == "holding":
            lines.append(r"\addlinespace")
    write_table("tab_lstm.tex", r"""
\begin{tabular}{lccccc}
\toprule
 & \multicolumn{3}{c}{$\dv$ $\times$ best classical at same accuracy} & LSTM & LSTM seeds \\
\cmidrule(lr){2-4}
$k$ & DR-PPO & MEM-PPO & LSTM-PPO & / DR-PPO & not dominated \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}""")


def lstm_check():
    """scripts/24 (audit Ö2, Ö11): LSTM-PPO on fresh seeds, dense classical set, bootstrap."""
    if not (EXP / "lstm_check_agents.csv").exists():
        return
    run = json.loads((EXP / "lstm_check_run.json").read_text())
    ag, fin = load("lstm_check_agents.csv"), load("lstm_check_final.csv")
    conf = load("confirmation_classical.csv")
    f = lambda r, k: float(r[k])  # noqa: E731

    def dominated(rows, a):
        return any(f(r, "survival") == 1 and f(r, "mean_dist_km") <= f(a, "mean_dist_km")
                   and f(r, "dv_mps") <= f(a, "dv_mps") for r in rows)

    # dominated by the scripts/14 designs alone (filter random walk at its default)
    for a in ag:
        a["dom_default"] = dominated([r for r in conf if f(r, "k") == f(a, "k")], a)
    macro("lcGrid", f"{run['n_grid_per_k']:,}".replace(",", "{,}"))
    macro("lcKeptMin", str(min(run["kept_per_k"].values())))
    macro("lcKeptMax", str(max(run["kept_per_k"].values())))
    macro("lcConfDesigns", str(run["n_confirmation_designs_per_k"]))
    macro("lcScreenFirst", str(run["screen_seeds"][0]))
    macro("lcScreenLast", str(run["screen_seeds"][1]))
    macro("lcBoot", f"{run['n_boot']:,}".replace(",", "{,}"))
    macro("lcCases", str(len(ag)))
    macro("lcNondom", str(sum(f(a, "dominated") == 0 for a in ag)))
    macro("lcNondomDefault", str(sum(not a["dom_default"] for a in ag)))
    hi = [a for a in ag if f(a, "k") >= 1]
    macro("lcNondomDefaultKone", str(sum(not a["dom_default"] for a in hi)))
    macro("lcCasesKone", str(len(hi)))
    macro("lcNondomDefaultKhalf", str(sum(not a["dom_default"] for a in ag if f(a, "k") < 1)))
    macro("lcEnvMin", f"{min(f(a, 'envelope_ratio') for a in ag):.3f}")
    macro("lcEnvMax", f"{max(f(a, 'envelope_ratio') for a in ag):.3f}")
    macro("lcEnvKoneMax", f"{max(f(a, 'envelope_ratio') for a in hi):.3f}")
    macro("lcCiLoMin", f"{min(f(a, 'ci_low') for a in ag):.3f}")
    macro("lcPNondomMax", num(max(f(a, "p_not_dominated") for a in ag), 2))
    macro("lcSaveMaxPct", num(100 * (max(f(a, "envelope_ratio") for a in ag) - 1), 1))
    macro("lcSaveMinPct", num(100 * (min(f(a, "envelope_ratio") for a in ag) - 1), 1))
    # which filter random walk the dominating designs use most
    walks = {}
    for a in ag:
        for r in fin:
            if (f(r, "k") == f(a, "k") and r["family"] == "Bias-LQR" and f(r, "survival") == 1
                    and f(r, "mean_dist_km") <= f(a, "mean_dist_km")
                    and f(r, "dv_mps") <= f(a, "dv_mps")):
                walks[r["bias_walk_mps2"]] = walks.get(r["bias_walk_mps2"], 0) + 1
    top = sorted(walks, key=walks.get, reverse=True)[:2]
    macro("lcWalkTop", "$" + r"$ and $".join(sci(float(w), 1) for w in sorted(top, key=float))
          + "$")

    lines = []
    for k in sorted({f(a, "k") for a in ag}):
        for a in [a for a in ag if f(a, "k") == k]:
            lines.append(rf"{k:g} & {a['train_seed']} & {f(a, 'dv_mps'):.3f} & "
                         rf"{f(a, 'mean_dist_km'):.2f} & {f(a, 'envelope_ratio'):.3f} & "
                         rf"[{f(a, 'ci_low'):.3f}, {f(a, 'ci_high'):.3f}] & "
                         rf"{'yes' if a['dom_default'] else 'no'} & "
                         rf"{'yes' if f(a, 'dominated') else 'no'} \\")
        lines.append(r"\addlinespace")
    write_table("tab_lstm_check.tex", r"""
\begin{tabular}{llcccccc}
\toprule
 & & $\dv$ & dist. & $\times$ & 95\,\% CI & \multicolumn{2}{c}{dominated by} \\
\cmidrule(lr){7-8}
$k$ & seed & [m/s] & [km] & envelope & (bootstrap) & default filter & tuned filter \\
\midrule
""" + "\n".join(lines[:-1]) + r"""
\bottomrule
\end{tabular}""")


def thrust_limit():
    """scripts/23 (audit Ö7): do the uncapped classical designs exceed the agents' cap?"""
    if not (EXP / "classical_thrust_limit_summary.json").exists():
        return
    t = json.loads((EXP / "classical_thrust_limit_summary.json").read_text())
    pct = lambda v: num(100 * v, 2 if 100 * v < 0.1 else 1 if 100 * v < 10 else 0)  # noqa: E731
    macro("tlHoldN", f"{t['n_holding']:,}".replace(",", "{,}"))
    macro("tlHoldOver", str(t["n_over_limit_holding"]))
    macro("tlHoldPeak", "$" + sci(t["peak_max_holding_mps2"], 2) + "$")
    macro("tlHoldDaysMax", pct(t["share_days_over_max_holding"]))
    macro("tlHoldDvMax", pct(t["dv_change_max_abs_holding"]))
    macro("tlHoldDistMax", pct(t["dist_change_max_abs_holding"]))
    macro("tlAcqN", str(t["n_acquisition"]))
    macro("tlAcqOver", str(t["n_over_limit_acquisition"]))
    macro("tlAcqPeakX", f"{t['peak_max_mps2'] / 1e-6:.0f}")
    macro("tlAcqDvMin", pct(-t["dv_change_min_acquisition"]))
    macro("tlAcqDistMed", pct(t["dist_change_median_acquisition"]))
    macro("tlComparisons", str(t["n_comparisons"]))
    rec = t["recovery_recheck"].values()
    macro("tlRecCases", str(sum(r["n"] for r in rec)))
    macro("tlRecDomFree", str(sum(r["dominated_free"] for r in rec)))
    macro("tlRecDomCapped", str(sum(r["dominated_capped"] for r in rec)))
    macro("tlRecLost", str(sum(len(r["lost"]) for r in rec)))


# ---------------------------------------------------------------- 9. the Moon
MOON_FAMS = ("DR-PPO", "MEM-PPO", "RES-PPO", "LSTM-PPO", "DR-PPO-M", "RES-PPO-M")
AGNOSTIC = ("LQR", "LQI", "Bias-LQR")


def moon():
    """Phase 9 (scripts/18, 19): the Moon as unmodelled physics."""
    rows = load("moon.csv")
    dense = {(r["condition"], r["family"], r["train_seed"]): r
             for r in load("moon_frontier.csv")} if (EXP / "moon_frontier.csv").exists() else {}
    cls = load("moon_classical.csv")
    conds = ("Moon", "k=1 + Moon")
    f = lambda r, k: float(r[k])  # noqa: E731
    seeds = lambda fam, c, scen: [r for r in rows if r["family"] == fam  # noqa: E731
                                  and r["condition"] == c and r["scenario"] == scen
                                  and r["train_seed"] not in ("mean", "std", "-1")]
    fams = [fam for fam in MOON_FAMS if seeds(fam, conds[0], "holding")]
    k3_test = ({(fam, "k=1 + Moon"): [r for r in load("k3_agents.csv")
                                      if r["seed_set"] == "test" and r["family"] == fam]
                for fam in ("DR-PPO-M", "RES-PPO-M")}
               if (EXP / "k3_agents.csv").exists() else {})
    macro("moDesigns", str(len({(r["family"], r["r_ref_km"], r["rho"]) for r in cls})))
    macro("moDenseDesigns", str(len({(r["family"], r["r_ref_km"], r["rho"])
                                     for r in load("moon_frontier_designs.csv")}))
          if dense else "0")

    def best_dv(c, fam_set, dist, scen="holding"):
        ok = [f(p, "dv_mps") for p in cls if p["condition"] == c and p["scenario"] == scen
              and p["family"] in fam_set and f(p, "survival") == 1.0
              and f(p, "mean_dist_km") <= dist]
        return min(ok) if ok else float("nan")

    # classical: Harmonic vs Bias within 10 km
    for c, tag in zip(conds, ("Only", "Kone")):
        macro(f"moHarmTen{tag}", num(best_dv(c, ("Harmonic-LQR",), 10.0), 2))
        macro(f"moBiasTen{tag}", num(best_dv(c, ("Bias-LQR",), 10.0), 2))
    lines = []
    for fam in fams:
        cells = []
        for c in conds:
            sel = seeds(fam, c, "holding")
            allr = [f(r, "best_classical_ratio") for r in sel]
            agn = [f(r, "dv_mps") / best_dv(c, AGNOSTIC, f(r, "mean_dist_km")) for r in sel]
            nd = sum((f(dense[(c, fam, r["train_seed"])], "dominated") if dense
                      else f(r, "dominated")) == 0 for r in sel)
            if (fam, c) in k3_test:              # audit K3: filters tuned as well
                nd = sum(f(r, "dominated") == 0 for r in k3_test[(fam, c)])
            cells += [rf"${np.mean(agn):.2f} \pm {np.std(agn, ddof=1):.2f}$",
                      rf"${np.mean(allr):.2f} \pm {np.std(allr, ddof=1):.2f}$", f"{nd}/5"]
        label = fam.replace("-M", r"-M$^{\dagger}$")
        lines.append(rf"{label} & " + " & ".join(cells) + r" \\")
    write_table("tab_moon.tex", r"""
\begin{tabular}{lcccccc}
\toprule
 & \multicolumn{3}{c}{Moon} & \multicolumn{3}{c}{$k = 1$ + Moon} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
 & $\times$ agnostic & $\times$ all & not dom. & $\times$ agnostic & $\times$ all & not dom. \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}""")
    # text macros
    for fam, tag in (("DR-PPO", "Dr"), ("MEM-PPO", "Mem"), ("RES-PPO", "Res"),
                     ("DR-PPO-M", "Drm"), ("RES-PPO-M", "Resm")):
        if fam not in fams:
            continue
        for c, ct in zip(conds, ("Only", "Kone")):
            sel = seeds(fam, c, "holding")
            macro(f"mo{tag}All{ct}", num(np.mean([f(r, "best_classical_ratio") for r in sel]), 2))
    drm = seeds("DR-PPO-M", "k=1 + Moon", "holding")
    agn = [f(r, "dv_mps") / best_dv("k=1 + Moon", AGNOSTIC, f(r, "mean_dist_km")) for r in drm]
    macro("moDrmAgnMin", num(min(agn), 2))
    macro("moDrmAgnMax", num(max(agn), 2))
    # audit Ö8: in recovery the Moon-trained agent does not beat the agnostic designs
    rec_drm = seeds("DR-PPO-M", "k=1 + Moon", "acquisition")
    ragn = [f(r, "dv_mps") / best_dv("k=1 + Moon", AGNOSTIC, f(r, "mean_dist_km"), "acquisition")
            for r in rec_drm]
    macro("moDrmRecAgnMin", num(min(ragn), 2))
    macro("moDrmRecAgnMax", num(max(ragn), 2))
    n_above = sum(v > 1 for v in ragn)
    macro("moDrmRecAgnAbove", "all" if n_above == len(ragn) else f"{n_above} of {len(ragn)}")
    resm = [r for c in conds for r in seeds("RES-PPO-M", c, "holding")]
    env = [f(dense[(r["condition"], "RES-PPO-M", r["train_seed"])], "envelope_ratio") if dense
           else f(r, "envelope_ratio") for r in resm]
    macro("moResmEnvMin", f"{min(env):.3f}")
    nd = [f(dense[(r["condition"], "RES-PPO-M", r["train_seed"])], "dominated") == 0
          for r in resm] if dense else []
    macro("moResmDenseNd", str(sum(nd)))
    macro("moResmDenseOf", str(len(nd)))
    macro("moResmEnvMax", f"{max(env):.3f}")
    if dense:
        d = [r for r in dense.values() if r["family"] == "DR-PPO-M"]
        macro("moDrmDenseNd", str(sum(f(r, "dominated") == 0 for r in d)))
        macro("moDrmDenseOf", str(len(d)))
        e = [f(r, "envelope_ratio") for r in d if f(r, "dominated") == 0]
        macro("moDrmDenseEnvMin", f"{min(e):.3f}" if e else "--")
        macro("moDrmDenseEnvMax", f"{max(e):.3f}" if e else "--")
        dr = [r for r in dense.values() if r["family"] == "DR-PPO-M"
              and r["condition"] == "k=1 + Moon"]
        macro("moDrmCoarseNd", str(sum(f(r, "dominated_coarse") == 0 for r in dr)))
    if (EXP / "moon_confirmation.csv").exists():                  # scripts/20
        conf = load("moon_confirmation.csv")
        macro("moConfNd", str(sum(f(r, "dominated") == 0 for r in conf)))
        macro("moConfOf", str(len(conf)))
        macro("moConfEnvMin", f"{min(f(r, 'envelope_ratio') for r in conf):.3f}")
        macro("moConfEnvMax", f"{max(f(r, 'envelope_ratio') for r in conf):.3f}")
        macro("moConfDesigns", str(len(load("moon_confirmation_classical.csv"))))
        save = [f(r, "dv_mps") * (1 - f(r, "envelope_ratio")) for r in conf]
        macro("moConfSaveMax", num(max(save), 2))
        dists = sorted(f(r, "mean_dist_km") for r in conf)
        macro("moConfDistMin", f"{dists[0]:.0f}")
        macro("moConfDistMax", f"{dists[-1]:.0f}")
    # recovery
    rec = [r for fam in fams for c in conds for r in seeds(fam, c, "acquisition")]
    macro("moRecNd", str(sum(f(r, "dominated") == 0 for r in rec)))
    macro("moRecOf", str(len(rec)))


# ---------------------------------------------------------------- 9. audit K3: filter tuning
def k3():
    """Audit K3 (scripts/21): the Moon comparison with the classical filters tuned too."""
    if not (EXP / "k3_agents.csv").exists():
        return
    allrows = load("k3_agents.csv")
    rows = [r for r in allrows if r["family"] == "DR-PPO-M"]
    resm = [r for r in allrows if r["family"] == "RES-PPO-M" and r["seed_set"] == "test"]
    macro("kThreeResmEnvMin", f"{min(float(r['envelope_ratio']) for r in resm):.3f}")
    macro("kThreeResmEnvMax", f"{max(float(r['envelope_ratio']) for r in resm):.3f}")
    macro("kThreeResmNd", str(sum(float(r["dominated"]) == 0 for r in resm)))
    run = json.loads((EXP / "k3_run.json").read_text())
    final = load("k3_final.csv")
    f = lambda r, k: float(r[k])  # noqa: E731
    fresh = sorted((r for r in rows if r["seed_set"] == "fresh"), key=lambda r: int(r["train_seed"]))
    test = {r["train_seed"]: r for r in rows if r["seed_set"] == "test"}
    conf = {r["model"]: r for r in load("moon_confirmation.csv")}
    macro("kThreeDesigns", f"{run['screen_designs']:,}".replace(",", "{,}"))
    macro("kThreeFailed", str(run["screen_failed"] + run["final_failed"]))
    macro("kThreeFinal", f"{run['final_designs']:,}".replace(",", "{,}"))
    macro("kThreeHours", num((run["screen_minutes"] + run["final_minutes"]) / 60, 1))
    macro("kThreeBwMin", sci(min(run["bias_walks"]), 1))
    macro("kThreeBwMax", sci(max(run["bias_walks"]), 1))
    macro("kThreeNBw", str(len(run["bias_walks"])))
    macro("kThreeTintMin", f"{min(run['t_ints']):g}")
    macro("kThreeTintMax", f"{max(run['t_ints']):g}")
    macro("kThreeNTint", str(len(run["t_ints"])))
    macro("kThreeNRref", str(run["n_r_ref"]))
    macro("kThreeNRho", str(run["n_rho"]))
    macro("kThreeMargin", f"{100 * run['screen_margin']:g}")
    macro("kThreeNScreen", str(run["n_screen_seeds"]))
    nd = [r for r in fresh if f(r, "dominated") == 0]
    macro("kThreeFreshNd", str(len(nd)))
    macro("kThreeTestNd", str(sum(f(r, "dominated") == 0 for r in test.values())))
    macro("kThreeOf", str(len(fresh)))
    env = [f(r, "envelope_ratio") for r in fresh]
    macro("kThreeEnvMin", f"{min(env):.3f}")
    macro("kThreeEnvMax", f"{max(env):.3f}")
    words = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}
    macro("kThreeFreshNdWord", words[len(nd)])
    macro("kThreeFreshDomWord", words[len(fresh) - len(nd)])
    if nd:
        best = min(nd, key=lambda r: f(r, "envelope_ratio"))
        macro("kThreeBestSeed", best["train_seed"])
        macro("kThreeBestEnv", f"{f(best, 'envelope_ratio'):.3f}")
        macro("kThreeBestLo", f"{f(best, 'ci_lo'):.3f}")
        macro("kThreeBestHi", f"{f(best, 'ci_hi'):.3f}")
        macro("kThreeBestPnd", f"{100 * f(best, 'p_not_dominated'):.0f}")
        macro("kThreeBestSave", num(f(best, "dv_mps") * (1 - f(best, "envelope_ratio")), 2))
        macro("kThreeBestPct", num(100 * (1 - f(best, "envelope_ratio")), 1))
        macro("kThreeBestDist", f"{f(best, 'mean_dist_km'):.0f}")
    # the two seeds the paper used to report, before -> after (fresh seeds)
    for s, tag in (("2", "Two"), ("4", "Four")):
        r = next(r for r in fresh if r["train_seed"] == s)
        macro(f"kThreeBefore{tag}", f"{f(conf[f'ppo_drm_s{s}'], 'envelope_ratio'):.3f}")
        macro(f"kThreeAfter{tag}", f"{f(r, 'envelope_ratio'):.3f}")
    # process noise of the Harmonic-LQR designs that dominate DR-PPO-M on fresh seeds
    bws = sorted({float(r["dominating_design"].split("|")[4]) for r in fresh
                  if r["dominating_design"]})
    macro("kThreeBwBestMin", sci(bws[0], 1))
    macro("kThreeBwBestMax", sci(bws[-1], 1))
    agn = [f(r, "agnostic_ratio") for r in fresh]
    macro("kThreeAgnMin", num(min(agn), 2))
    macro("kThreeAgnMax", num(max(agn), 2))
    macro("kThreeAgnSaveMin", f"{100 * (1 - max(agn)):.0f}")
    macro("kThreeAgnSaveMax", f"{100 * (1 - min(agn)):.0f}")
    # Worked example for the Turkish report: the yearly saving over the Moon-agnostic
    # classical designs, in m/s and in propellant via the rocket equation. The spacecraft
    # mass, specific impulse and mission length are illustrative assumptions.
    m0, isp, years, g0 = 600.0, 220.0, 10, 9.80665
    save = [f(r, "dv_mps") * (1 / f(r, "agnostic_ratio") - 1) for r in fresh]
    kg = lambda dv: m0 * (1 - math.exp(-dv * years / (isp * g0)))  # noqa: E731
    macro("fuelMassKg", f"{m0:.0f}")
    macro("fuelIsp", f"{isp:.0f}")
    macro("fuelYears", str(years))
    macro("fuelSaveMin", num(min(save), 2))
    macro("fuelSaveMax", num(max(save), 2))
    macro("fuelKgMin", num(kg(min(save)), 1))
    macro("fuelKgMax", num(kg(max(save)), 1))
    harm = [f(r, "Harmonic-LQR_ratio") for r in fresh]
    macro("kThreeHarmMin", f"{min(harm):.3f}")
    macro("kThreeHarmMax", f"{max(harm):.3f}")
    # which tuned parameter matters: best Harmonic-LQR design per agent
    fam_n = {fam: sum(r["family"] == fam for r in final)
             for fam in ("Harmonic-LQR", "Bias-LQR", "LQI", "LQR")}
    macro("kThreeFinalHarm", str(fam_n["Harmonic-LQR"]))
    lines = []
    for r in fresh:
        t = test[r["train_seed"]]
        before = (f"{f(conf[r['model']], 'envelope_ratio'):.3f}" if r["model"] in conf
                  else "--")                  # scripts/20 re-tested only seeds 2 and 4
        lines.append(
            rf"{r['train_seed']} & {f(r, 'mean_dist_km'):.0f} & {f(r, 'dv_mps'):.3f} & "
            rf"{before} & {f(r, 'envelope_ratio'):.3f} & "
            rf"[{f(r, 'ci_lo'):.3f}, {f(r, 'ci_hi'):.3f}] & "
            rf"{100 * f(r, 'p_not_dominated'):.0f}\,\% & {'no' if f(r, 'dominated') else 'yes'} & "
            rf"{f(t, 'envelope_ratio_before'):.3f} & {f(t, 'envelope_ratio'):.3f} & "
            rf"{'no' if f(t, 'dominated') else 'yes'} \\")
    write_table("tab_k3.tex", r"""
\begin{tabular}{rrrccccc@{\hspace{1.2em}}ccc}
\toprule
 & & & \multicolumn{5}{c}{fresh seeds 200--299} & \multicolumn{3}{c}{test seeds 100--119} \\
\cmidrule(lr){4-8}\cmidrule(lr){9-11}
seed & km & $\dv$ & before & after & 95\,\% CI & $P$(not dom.) & not dom. & before & after & not dom. \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}""")


# ---------------------------------------------------------------- 9. flown missions
def missions():
    """Phase 9 (scripts/17): yearly delta-v of flown missions vs. this work at k = 1."""
    rows = load("mission_benchmark.csv")
    mine = [r for r in rows if r["source"] == "this work"]
    flown = [r for r in rows if r["source"] == "flown mission"]
    f = lambda r: float(r["dv_per_year_mps"])  # noqa: E731
    macro("msFlownMin", num(min(f(r) for r in flown), 2))
    macro("msFlownMax", num(max(f(r) for r in flown), 2))
    for tag, yrs in (("", "k = 1"), ("Moon", "k = 1 + Moon")):
        loose = next(r for r in mine if r["name"] == "classical, cheapest" and r["years"] == yrs)
        tight = next(r for r in mine if r["name"].startswith("classical, cheapest within")
                     and r["years"] == yrs)
        macro(f"ms{tag}LooseDv", num(f(loose), 2))
        macro(f"ms{tag}LooseDist", f"{float(loose['mean_dist_km']):.0f}")
        macro(f"ms{tag}TightDv", num(f(tight), 2))
        macro(f"ms{tag}TightDist", num(float(tight["mean_dist_km"]), 1))
    cite = {"Dunham & Roberts 2001": r"\cite{dunham2001}", "Roberts 2011": r"\cite{roberts2011}",
            "Dichmann et al. 2014": r"\cite{dichmann2014}"}
    # caption footnote: per-burn averages of the derived rows, JWST's budget
    derived = [r for r in flown if r.get("per_burn_mps")]
    macro("msDerivedNote", ", ".join(
        f"{r['name']} {r['years'].replace('-', '--')}: {float(r['per_burn_mps']):.2f}"
        for r in derived) + "~m/s per burn")
    macro("msLowerBoundDv", num(min(f(r) for r in flown if "just over" in r["how"]), 1))
    lines = []
    for r in flown:
        how = r"$^{*}$" if r.get("per_burn_mps") else (
            r"$^{+}$" if "just over" in r["how"] else (r"$^{\dagger}$" if "budget" in r["how"]
                                                       else ""))
        orbit = r["orbit"].replace("A_y ~", r"$A_y \sim$").replace(",000", r"\,000")
        lines.append(rf"{r['name']}, {r['years'].replace('-', '--')} & {cite[r['reference']]} & "
                     rf"{f(r):.2f}{how} & {orbit} \\")
    lines.append(r"\addlinespace")
    for r in mine:
        moon_tag = " + Moon" if "Moon" in r["years"] else ""
        name = r["name"].replace("classical, cheapest within 10 km", r"classical, $\le$10~km")
        lines.append(rf"{name}{moon_tag} & this work & {f(r):.2f} & "
                     rf"hold $L_1$, mean {float(r['mean_dist_km']):.1f}~km \\")
    write_table("tab_missions.tex", r"""
\begin{tabular}{llll}
\toprule
Mission / controller & Source & $\dv$ per year [m/s] & Orbit / task \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}""")


# ---------------------------------------------------------------- audit Ö1: residual checkpoints
def residual_checkpoints():
    """scripts/22: every residual model is its 50k checkpoint; scores and weights."""
    summ = json.loads((EXP / "residual_checkpoints_summary.json").read_text())
    rows = load("residual_checkpoints.csv")
    for fam, tag in (("RES-PPO", "res"), ("RES-PPO-M", "resm")):
        ms = summ[fam]
        steps = {m["best_step"] for m in ms}
        macro(f"{tag}CkBestStep", f"{max(steps) // 1000}k" if len(steps) == 1 else "--")
        macro(f"{tag}CkFirstMin", num(min(m["score_first"] for m in ms), 1))
        macro(f"{tag}CkFirstMax", num(max(m["score_first"] for m in ms), 1))
        macro(f"{tag}CkLastMin", num(min(m["score_last"] for m in ms), 1))
        macro(f"{tag}CkLastMax", num(max(m["score_last"] for m in ms), 1))
        macro(f"{tag}CkBase", num(np.mean([m["base_score"] for m in ms]), 1))
        macro(f"{tag}CkNckpt", str(ms[0]["n_checkpoints"]))
    macro("resCkTotalSteps", f"{summ['RES-PPO'][0]['total_steps'] / 1e6:.0f}M")
    macro("resCkWeightRatio", f"{round(summ['RES-PPO'][0]['weight_ratio'], -1):.0f}")
    macro("resCkPctTrained", num(100 * summ["RES-PPO"][0]["best_step"]
                                 / summ["RES-PPO"][0]["total_steps"], 1))

    plt = _style()
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.2))
    for ax, (fam, title) in zip(axes, (("RES-PPO", "(a) RES-PPO (base: Bias-LQR)"),
                                       ("RES-PPO-M", "(b) RES-PPO-M (base: Harmonic-LQR)"))):
        sel = [r for r in rows if r["family"] == fam]
        for s in sorted({r["train_seed"] for r in sel}):
            pts = [(int(r["step"]) / 1e6, float(r["score"])) for r in sel if r["train_seed"] == s]
            ax.plot(*zip(*pts), "-", lw=0.9, color="#16a085" if fam == "RES-PPO" else "#1abc9c",
                    alpha=0.85, label="checkpoints (5 seeds)" if s == "0" else None)
            ax.plot(*pts[0], "o", ms=3, color="black", label="kept (50k)" if s == "0" else None)
        ax.axhline(float(sel[0]["base_score"]), color="#17202a", ls="--", lw=0.9,
                   label="base alone (zero residual)")
        ax.set_title(title, loc="left")
        ax.set_xlabel("training steps [millions]")
        ax.grid(True, color="#e6e6e6", lw=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("selection score (seeds 0\u20134)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    _savefig(fig, "paper_res_checkpoints.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- phase 10
P10_FAMS = {"PPO halo": "HaloRaw", "PPO-EKF halo": "HaloEkf", "PPO-BEKF halo": "HaloBekf",
            "PPO EM-L1": "EmOneRaw", "PPO-EKF EM-L1": "EmOneEkf", "PPO EM-L2": "EmTwoRaw",
            "PPO-EKF EM-L2": "EmTwoEkf"}
P10_OBS = {"Raw": "raw", "Ekf": "EKF", "Bekf": "BEKF"}


def _finite(v):
    return [x for x in v if math.isfinite(x)]


def _p10_range(v, flags=(), nd=2):
    """min--max of the finite values; "(n)" when only n are finite (the others more accurate
    than every design of that envelope); a dagger when a value uses the staircase rule."""
    f = _finite(v)
    if not f:
        return "--"
    out = f"{min(f):.{nd}f}--{max(f):.{nd}f}"
    if len(f) < len(v):
        out += f" ({len(f)})"
    if any(flags):
        out += r"$^\dagger$"
    return out
P10_K = {"0.0": "Kzero", "1.0": "Kone"}
P10_SC = {"holding": "Hold", "acquisition": "Acq"}
NAV_TAG = {0.1: "Fpointone", 0.3: "Fpointthree", 1.0: "Fone", 3.0: "Fthree", 10.0: "Ften"}
NAV_FAM = {"DR-PPO": "Dr", "RES-PPO": "Res", "LSTM-PPO": "Lstm", "DRN-PPO": "Drn"}


def _script27():
    import importlib.util
    spec = importlib.util.spec_from_file_location("c27", ROOT / "scripts" / "27_phase10_classical.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _p10_envelope(rows, sc, k=None, fams=None):
    pts = [r for r in rows if r["scenario"] == sc and float(r["survival"]) == 1.0
           and (k is None or r["k_srp"] == k) and (fams is None or r["family"] in fams)]
    pts.sort(key=lambda r: (float(r["mean_dist_km"]), float(r["dv_mps"])))
    env, best = [], float("inf")
    for r in pts:
        if float(r["dv_mps"]) < best:
            env.append(r)
            best = float(r["dv_mps"])
    return env


def phase10():
    """Phase 10 (scripts/26-29): halo orbit, navigation error, Earth-Moon L1/L2."""
    from cr3bp.halo import propagate_stm
    from cr3bp.lagrange import stability as stab
    from cr3bp.spatial import EARTH_MOON
    from cr3bp.tasks import HALO_AZ_KM, make_task
    halo = make_task("halo-se-l1").reference
    S = halo.system
    ext = halo.extent_km()
    lam, efold = halo.floquet()
    macro("hlAz", f"{HALO_AZ_KM:,.0f}".replace(",", "{,}"))
    macro("hlAy", f"{ext['y']:,.0f}".replace(",", "{,}"))
    macro("hlAx", f"{ext['x']:,.0f}".replace(",", "{,}"))
    macro("hlPeriod", num(halo.period * S.time_days, 1))
    macro("hlSteps", str(halo.N))
    macro("hlLambda", f"{abs(lam[0]):.0f}")
    macro("hlEfold", num(efold, 1))
    E = EARTH_MOON
    for tag, pt in (("One", "L1"), ("Two", "L2")):
        x = E.point(pt)[0]
        macro(f"em{tag}Km", f"{abs(x - 1 + E.mu) * E.length_km:,.0f}".replace(",", "{,}"))
        macro(f"em{tag}Efold", num(E.time_days / stab(E.point(pt), E.mu, spatial=True)
                                   ["growth_rate"], 2))
    macro("emMu", num(E.mu, 5))
    macro("emTimeUnit", num(E.time_days, 2))
    # EKF covariance linearisation check (tests/test_phase10.py)
    for tag, name, off in (("Halo", "halo-se-l1", 1000.0), ("Em", "point-em-l1", 100.0)):
        t = make_task(name)
        h = t.dt_days / t.system.time_days
        x0 = t.reference.state(90 * h)
        _, P0, _ = propagate_stm(x0, t.system.mu, h)
        _, P1, _ = propagate_stm(x0 + np.r_[off * t.system.KM, 0, 0, 0, 0, 0], t.system.mu, h)
        macro(f"ekfPhi{tag}", f"${sci(np.abs(P1 - P0).max() / np.abs(P0).max(), 1)}$")

    # classical frontiers
    cls = {}
    for t in ("halo-se-l1", "point-em-l1", "point-em-l2"):
        cls[t] = load(f"phase10_classical_{t}.csv")
    ndes = lambda t: len({(r["family"], r["params"]) for r in cls[t]})  # noqa: E731
    macro("hlDesigns", str(ndes("halo-se-l1")))
    assert ndes("point-em-l1") == ndes("point-em-l2")
    macro("emDesigns", str(ndes("point-em-l1")))
    env0 = _p10_envelope(cls["halo-se-l1"], "holding", "0.0")
    macro("hlZeroEnvDvMin", sig(float(env0[-1]["dv_mps"]), 2))
    macro("hlZeroEnvDvMax", sig(float(env0[0]["dv_mps"]), 2))
    macro("hlZeroEnvDistMin", num(float(env0[0]["mean_dist_km"]), 1))
    macro("hlZeroEnvDistMax", num(float(env0[-1]["mean_dist_km"]), 1))
    env1 = _p10_envelope(cls["halo-se-l1"], "holding", "1.0")
    bias = [r for r in env1 if r["family"] == "Bias-LQG"]
    # with SRP the envelope is Bias-LQG from the most accurate design of all (bias[0])
    # to about 1 km; beyond that only Floquet designs that let SRP push them away
    assert env1[0]["family"] == "Bias-LQG", "text: the most accurate design is a Bias-LQG"
    assert bias == env1[:len(bias)], "text: the accurate end of the envelope is Bias-LQG"
    macro("hlOneBiasDvMax", num(float(bias[0]["dv_mps"]), 2))
    macro("hlOneBiasDistMin", num(float(bias[0]["mean_dist_km"]), 2))
    macro("hlOneBiasDvMin", num(float(bias[-1]["dv_mps"]), 2))
    macro("hlOneBiasDistMax", num(float(bias[-1]["mean_dist_km"]), 2))
    # the most accurate design lies inside the swept grid (audit of PR 4, K-A). The LQR
    # weight depends on rho * r_ref^2 only (r_ref 10 km, rho 100 is the same design as
    # r_ref 100 km, rho 1), so "inside" means: a tighter weight exists in the grid
    c27 = _script27()
    eff = lambda d: float(d["rho"]) * float(d["r_ref_km"]) ** 2  # noqa: E731
    p = dict(x.split("=") for x in bias[0]["params"].split(";"))
    assert eff(p) > min(r * rr ** 2 for r in c27.BIAS_RHOS for rr in c27.BIAS_R_REFS), \
        "the most accurate Bias-LQG design is at the edge of the grid"
    raw0 = _p10_envelope(cls["halo-se-l1"], "holding", "0.0", ("LQR",))
    lqg0 = _p10_envelope(cls["halo-se-l1"], "holding", "0.0", ("LQG",))
    # raw LQR vs LQG at about 0.6 km: the value of the filter on the halo
    macro("hlRawLqrDv", sig(min(float(r["dv_mps"]) for r in raw0
                                if float(r["mean_dist_km"]) <= 0.6), 2))
    macro("hlLqgDv", sig(min(float(r["dv_mps"]) for r in lqg0
                             if float(r["mean_dist_km"]) <= 0.6), 2))
    for tag, t in (("One", "point-em-l1"), ("Two", "point-em-l2")):
        lqg = _p10_envelope(cls[t], "holding", "0.0", ("LQG",))
        raw = _p10_envelope(cls[t], "holding", "0.0", ("LQR",))
        macro(f"em{tag}LqgFloor", num(min(float(r["dv_mps"]) for r in lqg), 2))
        macro(f"em{tag}RawLqrDv", num(min(float(r["dv_mps"]) for r in raw), 1))

    # agents, test seeds (both scenarios) and fresh seeds (holding)
    rows = load("phase10.csv")
    fresh = load("phase10_fresh.csv")
    for fam, ftag in P10_FAMS.items():
        for k in ("0.0", "1.0"):
            for sc, stag in P10_SC.items():
                sel = [r for r in rows if r["family"] == fam and r["k_srp"] == k
                       and r["scenario"] == sc]
                if not sel:
                    continue
                f = lambda c: [float(r[c]) for r in sel]  # noqa: E731
                pre = f"px{ftag}{P10_K[k]}{stag}"
                nd = int(len(sel) - sum(f("dominated")))
                snd = int(len(sel) - sum(f("same_info_dominated")))
                ef = _finite(f("envelope_ratio"))
                macro(pre + "EnvMin", num(min(ef), 2))
                macro(pre + "EnvMax", num(max(ef), 2))
                macro(pre + "EnvN", str(len(ef)))
                macro(pre + "Nondom", str(nd))
                sf = _finite(f("same_info_ratio"))
                macro(pre + "SameMin", num(min(sf), 2))
                macro(pre + "SameMax", num(max(sf), 2))
                macro(pre + "SameN", str(len(sf)))
                macro(pre + "SameNan", str(len(sel) - len(sf)))
                macro(pre + "SameNondom", str(snd))
                macro(pre + "DvMin", num(min(f("dv_mps")), 2))
                macro(pre + "DvMax", num(max(f("dv_mps")), 2))
                macro(pre + "DistMin", num(min(f("mean_dist_km")), 2))
                macro(pre + "DistMax", num(max(f("mean_dist_km")), 2))
                if sc != "holding":
                    continue
                fr = [r for r in fresh if r["family"] == fam and r["k_srp"] == k]
                g = lambda c: [float(r[c]) for r in fr]  # noqa: E731
                fnd = int(len(fr) - sum(g("dominated")))
                fpre = f"pf{ftag}{P10_K[k]}"
                macro(fpre + "EnvMin", num(min(_finite(g("envelope_ratio"))), 2))
                macro(fpre + "EnvMax", num(max(_finite(g("envelope_ratio"))), 2))
                macro(fpre + "Nondom", str(fnd))
    # raw and EKF halo agents together (README)
    for k in ("0.0", "1.0"):
        v = [float(r["envelope_ratio"]) for r in rows if r["scenario"] == "holding"
             and r["k_srp"] == k and r["family"] in ("PPO halo", "PPO-EKF halo")]
        macro(f"pxHaloRawEkf{P10_K[k]}HoldEnvMin", num(min(v), 2))
        macro(f"pxHaloRawEkf{P10_K[k]}HoldEnvMax", num(max(v), 2))
    # halo agents: where the selected checkpoints come from
    steps = []
    for fam in ("halo", "haloekf", "halobekf"):
        for sd in range(5):
            if not (EXP / f"ppo_{fam}_s{sd}_training.csv").exists():
                continue
            tr = load(f"ppo_{fam}_s{sd}_training.csv")
            steps.append(int(max(tr, key=lambda r: float(r["score"]))["step"]))
    macro("hlBestStepMin", f"{min(steps) // 1000}k")
    macro("hlBestStepMax", f"{max(steps) // 1000}k")
    macro("hlBestStepEarly", str(sum(s <= 500_000 for s in steps)))
    macro("hlBestStepLate", str(sum(s > 500_000 for s in steps)))
    macro("hlBestStepOf", str(len(steps)))
    # rare expensive episodes of the Earth-Moon agents on fresh seeds (scripts/30)
    tails = load("phase10_tails.csv")
    for tag, fam in (("Ekf", "ekf"), ("Raw", "")):
        sel = [r for r in tails if (("ekf" in r["model"]) == bool(fam))]
        bad = [r for r in sel if int(r["n_above_10x_median"]) > 0]
        macro(f"emTail{tag}Agents", str(len(bad)))
        macro(f"emTail{tag}Of", str(len(sel)))
        macro(f"emTail{tag}Episodes", str(sum(int(r["n_above_10x_median"]) for r in sel)))
        w = max(sel, key=lambda r: float(r["max_dv_mps"]))
        macro(f"emTail{tag}Worst", f"{float(w['max_dv_mps']):.0f}")
        macro(f"emTail{tag}WorstDist", num(float(w["worst_episode_max_dist_km"]), 1))
        macro(f"emTail{tag}MedianMax", num(max(float(r["median_dv_mps"]) for r in sel), 2))
        good = [float(r["max_over_median"]) for r in sel if int(r["n_above_10x_median"]) == 0]
        macro(f"emTail{tag}OtherRatio", num(max(good), 1))
    macro("emTailSeeds", tails[0]["n"])
    import gzip
    import io
    worst = 0.0
    for t in ("point-em-l1", "point-em-l2"):
        per = defaultdict(list)
        with io.TextIOWrapper(gzip.open(EXP / f"phase10_classical_{t}_perseed.csv.gz")) as fh:
            for r in csv.DictReader(fh):
                if r["scenario"] == "holding" and r["survived"] == "1":
                    per[(r["family"], r["params"])].append(float(r["dv_mps"]))
        worst = max([worst] + [max(v) / float(np.median(v)) for v in per.values()])
    macro("emClassicalTailMax", num(worst, 2))
    # eccentricity on the halo
    ecc = load("phase10_eccentricity.csv")
    alive = [r for r in ecc if float(r["survival"]) == 1.0]
    macro("eccDvMin", num(min(float(r["dv_mps"]) for r in alive), 0))
    macro("eccDvMax", num(max(float(r["dv_mps"]) for r in alive), 0))
    macro("eccDistMin", f"{min(float(r['mean_dist_km']) for r in alive):.0f}")
    macro("eccLost", str(sum(float(r["survival"]) < 1.0 for r in ecc)))
    macro("eccOf", str(len(ecc)))

    # navigation error sweep (planar, k = 1)
    nn = load("nav_noise.csv")
    for f, ftag in NAV_TAG.items():
        for fam, ctag in NAV_FAM.items():
            sel = [r for r in nn if float(r["nav"]) == f and r["family"] == fam
                   and r["scenario"] == "holding"]
            if not sel:
                continue
            g = lambda c: [float(r[c]) for r in sel]  # noqa: E731
            pre = f"nn{ctag}{ftag}"
            macro(pre + "Min", num(np.nanmin(g("ratio_all")), 3))
            macro(pre + "Max", num(np.nanmax(g("ratio_all")), 3))
            macro(pre + "Nondom", str(int(len(sel) - sum(g("dominated_all")))))
            # ratios beyond the cheapest Pareto LQR design (staircase rule) are to a
            # more accurate design, lower bounds, and are left out
            lq = [v for v, st in zip(g("ratio_lqr"), g("staircase_lqr"))
                  if math.isfinite(v) and not st]
            if lq:
                macro(pre + "LqrMin", num(min(lq), 2))
                macro(pre + "LqrMax", num(max(lq), 2))


def _p10_where(fam, k):
    if "halo" in fam:
        return rf"halo, $k={int(float(k))}$"
    return r"E--M $L_1$" if "L1" in fam else r"E--M $L_2$"


def phase10_audit():
    """Phase 10 audit (scripts/29 --per-family/--fresh-same-info/--final, 30 --extended,
    31): per-family envelopes, the unfiltered/filtered comparison on fresh seeds, the
    last checkpoints, symmetric tails, classical thrust; and the phase 10 table."""
    from cr3bp.perturbations import SRP_DEFAULT_MPS2
    from cr3bp.spatial import SUN_EARTH
    pf = load("phase10_per_family.csv")
    rows = load("phase10.csv")
    fresh = load("phase10_fresh.csv")
    fsame = load("phase10_fresh_same.csv")
    final = load("phase10_final.csv")

    def pfsel(fam, k, sc, seeds, against):
        return [r for r in pf if r["family"] == fam and r["k_srp"] == k and r["scenario"] == sc
                and r["seeds"] == seeds and r["against"] == against]

    # each family alone (K1: the raw LQR alone dominates the raw halo agents without SRP)
    for fam, ftag in P10_FAMS.items():
        for k in ("0.0", "1.0"):
            for sc, stag in P10_SC.items():
                sel = pfsel(fam, k, sc, "test", "LQR")
                if not sel:
                    continue
                v = _finite([float(r["ratio"]) for r in sel])
                pre = f"px{ftag}{P10_K[k]}{stag}Lqr"
                if v:
                    macro(pre + "Min", num(min(v), 2))
                    macro(pre + "Max", num(max(v), 2))
                macro(pre + "Nondom", str(int(len(sel) - sum(float(r["dominated"])
                                                               for r in sel))))
    # BEKF agents with SRP (audit of PR 4, K-A): every selected and last checkpoint, on
    # the test and the fresh seeds, is dominated, and on the test seeds by a Bias-LQG
    # design (the classical controller with the same filter)
    bekf = [r for r in rows if r["family"] == "PPO-BEKF halo" and r["k_srp"] == "1.0"
            and r["scenario"] == "holding"]
    bekf_f = [r for r in fresh if r["family"] == "PPO-BEKF halo" and r["k_srp"] == "1.0"]
    bekf_q = [r for r in final if r["family"] == "PPO-BEKF halo" and r["k_srp"] == "1.0"
              and r["scenario"] == "holding"]
    every = bekf + bekf_f + bekf_q
    v = [float(r["envelope_ratio"]) for r in every]
    macro("pbHaloBekfKoneAllMin", num(min(v), 2))
    macro("pbHaloBekfKoneAllMax", num(max(v), 2))
    macro("pbHaloBekfKoneAllN", str(len(every)))
    macro("pbHaloBekfKoneAllNondom", str(int(len(every) - sum(float(r["dominated"])
                                                            for r in every))))
    by_bias = [r for r in every if float(r["dominated"]) == 1.0
               and r["best_design"].startswith("Bias-LQG ")]
    macro("pbHaloBekfKoneBiasDom", str(len(by_bias)))
    assert len(by_bias) == len(every), "text: every BEKF row with SRP is dominated by Bias-LQG"
    # O-A: where the agents are below the envelope of all classical designs (Kalman
    # filtered included). The text names these cases; fail if another one appears.
    below = [(r["family"], r["scenario"]) for r in rows + fresh
             if math.isfinite(float(r["envelope_ratio"])) and float(r["envelope_ratio"]) < 1.0]
    below += [(r["family"], r["scenario"]) for r in final
              if math.isfinite(float(r["envelope_ratio"])) and float(r["envelope_ratio"]) < 1.0]
    nn = load("nav_noise.csv")
    nbelow = [(r["family"], float(r["nav"]), r["scenario"]) for r in nn
              if math.isfinite(float(r["ratio_all"])) and float(r["ratio_all"]) < 1.0]
    assert set(below) <= {("PPO-EKF EM-L2", "acquisition")}, below
    assert all(f == 0.1 for _, f, _ in nbelow), nbelow
    macro("pBelowN", str(len(below) + len(nbelow)))
    lvl = [r for r in nn if float(r["nav"]) == 0.1 and r["scenario"] == "holding"
           and r["family"] in ("DR-PPO", "DRN-PPO", "LSTM-PPO")]
    macro("nnRawFpointoneMin", num(min(float(r["ratio_all"]) for r in lvl), 3))
    macro("nnRawFpointoneMax", num(max(float(r["ratio_all"]) for r in lvl), 3))
    macro("nnRawFpointoneNondom", str(int(len(lvl) - sum(float(r["dominated_all"])
                                                         for r in lvl))))
    macro("nnRawFpointoneOf", str(len(lvl)))
    # O6: the EKF agents at both Earth-Moon points, test and fresh seeds
    em = [float(r["envelope_ratio"]) for r in rows if r["family"] in
          ("PPO-EKF EM-L1", "PPO-EKF EM-L2") and r["scenario"] == "holding"]
    macro("pxEmEkfHoldEnvMin", num(min(em), 2))
    macro("pxEmEkfHoldEnvMax", num(max(em), 2))
    em = [float(r["envelope_ratio"]) for r in fresh if r["family"] in
          ("PPO-EKF EM-L1", "PPO-EKF EM-L2")]
    macro("pfEmEkfEnvMin", num(min(em), 2))
    macro("pfEmEkfEnvMax", num(max(em), 2))
    # O2: cancelling SRP at the halo's mean Sun distance (~L1) for a year
    S = SUN_EARTH
    r_au = abs(S.point("L1")[0] + S.mu)
    macro("srpCancelDv", num(SRP_DEFAULT_MPS2 / r_au ** 2 * 365.25 * 86400, 1))
    # navigation sweep: dominated by the raw LQR alone
    nn = load("nav_noise.csv")
    for f, ftag in NAV_TAG.items():
        for fam, ctag in NAV_FAM.items():
            sel = [r for r in nn if float(r["nav"]) == f and r["family"] == fam
                   and r["scenario"] == "holding"]
            if sel:
                macro(f"nn{ctag}{ftag}LqrDom", str(int(sum(float(r["dominated_lqr"])
                                                         for r in sel))))
    macro("nnDrAcqLqrDomMin", str(int(min(
        sum(float(r["dominated_lqr"]) for r in nn if float(r["nav"]) == f
            and r["family"] == "DR-PPO" and r["scenario"] == "acquisition")
        for f in NAV_TAG))))
    # O3: unfiltered / filtered families on the fresh seeds
    for fam, ftag in P10_FAMS.items():
        for k in ("0.0", "1.0"):
            sel = [r for r in fsame if r["family"] == fam and r["k_srp"] == k]
            if not sel:
                continue
            v = _finite([float(r["same_info_ratio"]) for r in sel])
            pre = f"pg{ftag}{P10_K[k]}Same"
            macro(pre + "Min", num(min(v), 2))
            macro(pre + "Max", num(max(v), 2))
            macro(pre + "N", str(len(v)))
            macro(pre + "Nondom", str(int(len(sel) - sum(float(r["dominated"]) for r in sel))))
    # O8: last checkpoints
    for fam, ftag in P10_FAMS.items():
        for k in ("0.0", "1.0"):
            for seeds, ttag in (("test", "Test"), ("fresh", "Fresh")):
                for sc, stag in P10_SC.items():
                    sel = [r for r in final if r["family"] == fam and r["k_srp"] == k
                           and r["seeds"] == seeds and r["scenario"] == sc]
                    if not sel:
                        continue
                    g = lambda c: [float(r[c]) for r in sel]  # noqa: E731
                    pre = f"pq{ftag}{P10_K[k]}{ttag}{stag}"
                    v = _finite(g("envelope_ratio"))
                    if v:
                        macro(pre + "EnvMin", num(min(v), 2))
                        macro(pre + "EnvMax", num(max(v), 2))
                    macro(pre + "EnvN", str(len(v)))
                    macro(pre + "Nondom", str(int(len(sel) - sum(g("dominated")))))
                    macro(pre + "DvMin", num(min(g("dv_mps")), 2))
                    macro(pre + "DvMax", num(max(g("dv_mps")), 2))
                    macro(pre + "DistMin", num(min(g("mean_dist_km")), 2))
                    macro(pre + "DistMax", num(max(g("mean_dist_km")), 2))
                    if seeds == "test" or sc == "holding":
                        v = _finite(g("same_info_ratio"))
                        if v:
                            macro(pre + "SameMin", num(min(v), 2))
                            macro(pre + "SameMax", num(max(v), 2))
                        macro(pre + "SameNondom",
                              str(int(len(sel) - sum(g("same_info_dominated")))))
    lost = [r for r in final if float(r["survival"]) < 1.0]
    macro("pqLostModels", str(len({r["model"] for r in lost})))
    assert all(r["scenario"] == "acquisition" for r in lost), "text: lost in recovery only"
    # audit of PR 4, O-C: last vs selected checkpoint (test seeds, holding), per agent and
    # SRP level: more accurate and more expensive / the last dominates the selected /
    # the selected dominates the last / cheaper but less accurate
    selected = {(r["model"], r["k_srp"]): r for r in rows if r["task"] == "halo-se-l1"
                and r["scenario"] == "holding"}
    kinds = {"acc": 0, "last": 0, "sel": 0, "cheap": 0}
    for q in final:
        if q["seeds"] != "test" or q["scenario"] != "holding":
            continue
        s = selected[(q["model"].removesuffix("_final"), q["k_srp"])]
        dd = float(q["mean_dist_km"]) - float(s["mean_dist_km"])
        dv = float(q["dv_mps"]) - float(s["dv_mps"])
        kinds["acc" if dd < 0 < dv else "last" if dd <= 0 and dv <= 0
              else "sel" if dd >= 0 and dv >= 0 else "cheap"] += 1
    macro("pqCompareN", str(sum(kinds.values())))
    for k, tag in (("acc", "AccExp"), ("last", "LastDom"), ("sel", "SelDom"),
                   ("cheap", "CheapLess")):
        macro("pq" + tag, str(kinds[k]))
    # which last checkpoints come from a retraining that diverged (CI run 46414036973,
    # experiments/run46414036973/): its log differs from the selected model's from the
    # first evaluation on
    rerun, same = [], []
    for path in sorted((EXP / "run46414036973").glob("*_training.csv")):
        name = path.name.removesuffix("_training.csv")
        new, old = load(f"run46414036973/{path.name}"), load(f"{name}_training.csv")
        (same if all(abs(float(a["score"]) - float(b["score"])) < 0.006
                     for a, b in zip(new, old)) else rerun).append(name)
    macro("pqRerunRun", "46414036973")      # the folder name: the CI run id
    macro("pqRerunN", str(len(rerun)))
    macro("pqRerunOf", str(len(rerun) + len(same)))
    lab = {"halo": "halo", "haloekf": "halo-EKF"}
    groups = defaultdict(list)
    for name in rerun:
        fam, seed = name.removeprefix("ppo_").rsplit("_", 1)
        groups[lab[fam]].append(seed)
    macro("pqRerunList", "; ".join(f"{f} {', '.join(s)}" for f, s in groups.items()))
    # O5: tails on the same fresh seeds
    te = load("phase10_tails_extended.csv")
    des = [r for r in te if r["kind"] == "design"]
    halo = [r for r in te if r["kind"] == "agent"]
    macro("pTailDesigns", str(len({(r["task"], r["k_srp"], r["name"]) for r in des})))
    for tag, task in (("Halo", "halo-se-l1"), ("EmOne", "point-em-l1"), ("EmTwo", "point-em-l2")):
        macro(f"pTailDesigns{tag}", str(len({(r["k_srp"], r["name"]) for r in des
                                             if r["task"] == task})))
    macro("pTailClassicalMax", num(max(float(r["max_over_median"]) for r in des), 1))
    macro("pTailClassicalAbove", str(sum(int(r["n_above_10x_median"]) > 0 for r in des)))
    macro("pTailHaloOf", str(len(halo)))
    macro("pTailHaloAbove", str(sum(int(r["n_above_10x_median"]) > 0 for r in halo)))
    macro("pTailHaloEpisodes", str(sum(int(r["n_above_10x_median"]) for r in halo)))
    w = max(halo, key=lambda r: float(r["max_over_median"]))
    macro("pTailHaloMax", num(float(w["max_over_median"]), 1))
    macro("pTailHaloWorstMedian", num(float(w["median_dv_mps"]), 3))
    macro("pTailHaloWorstDv", num(float(w["max_dv_mps"]), 2))
    macro("pTailHaloRawEkfMax", num(max(float(r["max_over_median"]) for r in halo
                                        if "bekf" not in r["name"]), 1))
    # classical thrust (scripts/31): the envelope designs each agent is compared with
    # (the two envelope designs on either side of its accuracy)
    th = load("phase10_classical_thrust.csv")
    used = set()
    for task in ("halo-se-l1", "point-em-l1", "point-em-l2"):
        cl = load(f"phase10_classical_{task}.csv")
        dist = {(r["family"], r["params"], r["k_srp"], r["scenario"]): float(r["mean_dist_km"])
                for r in cl}
        for a in [r for r in rows if r["task"] == task]:
            env = sorted(((dist[(r["family"], r["params"], r["k_srp"], r["scenario"])], r)
                          for r in th if r["task"] == task and r["k_srp"] == a["k_srp"]
                          and r["scenario"] == a["scenario"]), key=lambda x: x[0])
            d = float(a["mean_dist_km"])
            below = [r for x, r in env if x <= d]
            above = [r for x, r in env if x > d]
            for r in below[-1:] + above[:1]:
                used.add((r["task"], r["k_srp"], r["scenario"], r["family"], r["params"]))
    th = [r for r in th if (r["task"], r["k_srp"], r["scenario"], r["family"], r["params"]) in used]
    for tag, tasks in (("Halo", ("halo-se-l1",)), ("Em", ("point-em-l1", "point-em-l2"))):
        for sc, stag in (("holding", "Hold"), ("acquisition", "Acq")):
            sel = [r for r in th if r["task"] in tasks and r["scenario"] == sc]
            macro(f"thr{tag}{stag}Max", f"${sci(max(float(r['max_u_mps2']) for r in sel), 2)}$")
            macro(f"thr{tag}{stag}Pct", num(100 * max(float(r["frac_above_limit"])
                                                      for r in sel), 1))
        macro(f"thr{tag}Limit", f"${sci(float(sel[0]['agent_limit_mps2']), 1)}$")

    # the table: test (all / own kind), fresh (all / own kind); selected and last checkpoints
    def flags(fam, k, seeds, against):
        return [float(r["staircase"]) == 1.0 for r in pfsel(fam, k, "holding", seeds, against)]

    def line(where, obs, dv, di, e, ef, nd, s, sf, snd, fe, fef, fnd, fs, fsf, fsnd, n):
        return (rf"{where} & {obs} & {_p10_range(dv)} & {_p10_range(di)} & "
                rf"{_p10_range(e, ef)} [{nd}] & {_p10_range(s, sf)} [{snd}] & "
                rf"{_p10_range(fe, fef)} [{fnd}] & {_p10_range(fs, fsf)} [{fsnd}] \\")

    lines = []
    for fam, ftag in P10_FAMS.items():
        for k in ("0.0", "1.0"):
            sel = [r for r in rows if r["family"] == fam and r["k_srp"] == k
                   and r["scenario"] == "holding"]
            if not sel:
                continue
            fr = [r for r in fresh if r["family"] == fam and r["k_srp"] == k]
            fs = [r for r in fsame if r["family"] == fam and r["k_srp"] == k]
            f = lambda c, x=sel: [float(r[c]) for r in x]  # noqa: E731
            lines.append(line(
                _p10_where(fam, k), P10_OBS[ftag[4:] if "Halo" in ftag else ftag[5:]],
                f("dv_mps"), f("mean_dist_km"), f("envelope_ratio"),
                flags(fam, k, "test", "all"), int(len(sel) - sum(f("dominated"))),
                f("same_info_ratio"), flags(fam, k, "test", "same"),
                int(len(sel) - sum(f("same_info_dominated"))),
                f("envelope_ratio", fr), flags(fam, k, "fresh", "all"),
                int(len(fr) - sum(f("dominated", fr))),
                f("same_info_ratio", fs), [float(r["staircase"]) == 1.0 for r in fs],
                int(len(fs) - sum(f("dominated", fs))), len(sel)))
    lines.append(r"\addlinespace")
    for fam, ftag in P10_FAMS.items():
        for k in ("0.0", "1.0"):
            t = [r for r in final if r["family"] == fam and r["k_srp"] == k
                 and r["seeds"] == "test" and r["scenario"] == "holding"]
            fr = [r for r in final if r["family"] == fam and r["k_srp"] == k
                  and r["seeds"] == "fresh" and r["scenario"] == "holding"]
            if not t:
                continue
            f = lambda c, x=t: [float(r[c]) for r in x]  # noqa: E731
            st = lambda c, x=t: [float(r[c]) == 1.0 for r in x]  # noqa: E731
            lines.append(line(
                _p10_where(fam, k), P10_OBS[ftag[4:]] + "$^*$", f("dv_mps"),
                f("mean_dist_km"), f("envelope_ratio"), st("staircase"),
                int(len(t) - sum(f("dominated"))), f("same_info_ratio"),
                st("same_info_staircase"), int(len(t) - sum(f("same_info_dominated"))),
                f("envelope_ratio", fr), st("staircase", fr),
                int(len(fr) - sum(f("dominated", fr))), f("same_info_ratio", fr),
                st("same_info_staircase", fr), int(len(fr) - sum(f("same_info_dominated", fr))),
                len(t)))
    write_table("tab_phase10.tex", r"""
\begin{tabular}{llcccccc}
\toprule
& & & & \multicolumn{2}{c}{test seeds} & \multicolumn{2}{c}{fresh seeds} \\
\cmidrule(lr){5-6}\cmidrule(lr){7-8}
Task & Obs. & $\dv$ [m/s] & dist. [km] & all classical & unfilt./filt. & all classical
& unfilt./filt. \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}""")


def phase10_figure():
    plt = _style()
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.45))
    rows = load("phase10.csv")
    colors = {"LQR": "#2471a3", "LQG": "#1e8449", "Bias-LQG": "#5d6d7e", "Floquet": "#af7ac5",
              "Floquet-EKF": "#7d3c98"}
    for ax, (task, k, title) in zip(axes[:2], (("halo-se-l1", "1.0",
                                                 r"(a) halo, $k_{\mathrm{SRP}}=1$"),
                                                ("point-em-l1", "0.0",
                                                 r"(b) Earth--Moon $L_1$"))):
        cl = load(f"phase10_classical_{task}.csv")
        for fam, c in colors.items():
            pts = [r for r in cl if r["family"] == fam and r["k_srp"] == k
                   and r["scenario"] == "holding" and float(r["survival"]) == 1.0]
            if pts:
                ax.scatter([float(r["mean_dist_km"]) for r in pts],
                           [float(r["dv_mps"]) for r in pts], s=6, color=c, alpha=0.55,
                           lw=0, label=fam)
        env = _p10_envelope(cl, "holding", k)
        ax.plot([float(r["mean_dist_km"]) for r in env], [float(r["dv_mps"]) for r in env],
                color="k", lw=0.8, label="classical envelope")
        agents = ((("PPO halo" if task.startswith("halo") else "PPO EM-L1"), "^", "#d35400"),
                  (("PPO-EKF halo" if task.startswith("halo") else "PPO-EKF EM-L1"), "*",
                   "#c0392b"))
        if task.startswith("halo"):        # audit of PR 4: the BEKF agents too
            agents += (("PPO-BEKF halo", "D", "#f1c40f"),)
        for fam, mk, col in agents:
            a = [r for r in rows if r["family"] == fam and r["k_srp"] == k
                 and r["scenario"] == "holding"]
            ax.scatter([float(r["mean_dist_km"]) for r in a], [float(r["dv_mps"]) for r in a],
                       marker=mk, s=28, color=col, edgecolor="k", lw=0.3, zorder=5,
                       label=fam.replace(" halo", "").replace(" EM-L1", ""))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("mean distance from reference [km]")
        ax.set_title(title)
        _plain_log(ax)
    axes[0].set_ylabel(r"$\Delta v$ per year [m/s]")
    axes[0].legend(frameon=False, fontsize=5.5, loc="upper right", ncol=1)
    ax = axes[2]
    nn = load("nav_noise.csv")
    for fam, col, mk in (("DR-PPO", "#c0392b", "o"), ("DRN-PPO", "#e67e22", "s"),
                         ("LSTM-PPO", "#16a085", "D"), ("RES-PPO", "#2c3e50", "^")):
        fs, lo, hi, md = [], [], [], []
        for f in NAV_TAG:
            v = [float(r["ratio_all"]) for r in nn if r["family"] == fam
                 and float(r["nav"]) == f and r["scenario"] == "holding"]
            v = [x for x in v if math.isfinite(x)]
            if v:
                fs.append(f)
                lo.append(min(v))
                hi.append(max(v))
                md.append(float(np.median(v)))
        ax.fill_between(fs, lo, hi, color=col, alpha=0.18, lw=0)
        ax.plot(fs, md, marker=mk, ms=3, color=col, label=fam)
    ax.axhline(1.0, color="k", lw=0.6, ls=":")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("navigation error / default")
    ax.set_ylabel(r"$\Delta v$ / classical envelope")
    ax.set_title(r"(c) navigation error, $L_1$ point, $k=1$")
    ax.legend(frameon=False, fontsize=6)
    _plain_log(ax)
    fig.tight_layout(w_pad=0.8)
    _savefig(fig, "paper_phase10.pdf")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for step in (dynamics, lqr_phase3, comparison, ratios, robustness, thrust_logs,
                 hyperparameters, mismatch, phase8, lstm, lstm_check, thrust_limit, moon, k3, missions, figures, mismatch_figure, phase8_figure,
                 residual_checkpoints, phase10, phase10_audit, phase10_figure):
        step()
        print(f"{step.__name__} done", flush=True)
    text = "% Generated by scripts/11_paper_assets.py -- do not edit by hand.\n"
    text += "".join(rf"\newcommand{{\{k}}}{{{v}}}" + "\n" for k, v in sorted(macros.items()))
    (OUT / "numbers.tex").write_text(text)
    print(f"Wrote {len(macros)} macros and the tables to {OUT.relative_to(ROOT)}/")
    sync_readme()


def sync_readme():
    """README.md numbers marked <!--m:name-->value<!--/m--> are rewritten from the macros,
    so the README cannot drift from the paper (audit of PR 4)."""
    import re
    path = ROOT / "README.md"
    old = path.read_text()

    def plain(m):
        v = macros[m.group(1)].replace("{,}", ",")
        assert "\\" not in v and "$" not in v, (m.group(1), v)
        return f"<!--m:{m.group(1)}-->{v}<!--/m-->"
    new = re.sub(r"<!--m:([A-Za-z]+)-->.*?<!--/m-->", plain, old)
    if new != old:
        path.write_text(new)
    print(f"README.md: {len(re.findall(r'<!--m:', new))} numbers from the macros")


if __name__ == "__main__":
    main()

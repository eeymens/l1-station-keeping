"""Audit Ö1: which checkpoint did the residual agents keep, and why?

Every RES-PPO (phase 8, residual on Bias-LQR) and RES-PPO-M (phase 9, residual
on Harmonic-LQR) model in models/ is the *first* checkpoint, at 50k of 3M
steps: the model-selection score (scripts/08, cr3bp.training.score, seeds 0-4)
was highest there and fell as training went on. This script makes that
visible and puts a number on the reason.

1. Selection score per checkpoint, read from experiments/ppo_res*_training.csv.
2. The same score for the residual agent's *base* alone (a zero residual,
   i.e. the untrained starting point of the residual), flown exactly as the
   training callback flies a checkpoint (same seeds, k and Moon values).
3. The weights. The training reward per day is
       1 - w_pos log10(1 + d/km) - w_fuel dv/(m/s)
   so over a 365-day episode distance counts 365 w_pos per unit of
   log10(1 + d) against w_fuel per m/s. The selection score counts
   1 per unit of log10(1 + mean d) against 10 per m/s (per scenario). The
   ratio of the two distance-to-fuel exchange rates is
       (365 w_pos / w_fuel) / (1 / 10)
   (~110 for w_pos = 0.3, w_fuel = 10): the reward values tracking ~110x more,
   relative to fuel, than the score used to pick the model. Training
   therefore pushes towards tighter, more expensive tracking, which the
   score penalises; the first checkpoint, still close to its base, wins.

Writes experiments/residual_checkpoints.csv (score per checkpoint, every
model) and experiments/residual_checkpoints_summary.json.

Run from the repository root (~1 min):
    python scripts/22_residual_checkpoints.py
"""

import csv
import json
from pathlib import Path

import numpy as np

from cr3bp.envs.l1_env import L1StationKeepingEnv, PolicyController
from cr3bp.evaluation import evaluate, summarize
from cr3bp.training import score

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
FAMILIES = {"RES-PPO": "ppo_res_s{}", "RES-PPO-M": "ppo_resm_s{}"}
SEEDS = range(5)
EPISODE_DAYS = 365
SCORE_DIST, SCORE_FUEL = 1.0, 10.0          # cr3bp.training.score


def config(name):
    return json.loads((ROOT / "models" / f"{name}.json").read_text())


def base_score(cfg):
    """Selection score of the residual's base alone (zero residual action)."""
    env = L1StationKeepingEnv(**cfg["env"])
    ctrl = PolicyController(env, lambda f: np.zeros(2, dtype=np.float32))
    ks = [float(k) for k in str(cfg["train"].get("eval_ks", "0")).split(",")]
    moons = [float(m) for m in str(cfg["train"].get("eval_moons", "0") or "0").split(",")]
    return float(np.mean([score(summarize(evaluate(ctrl, perturbation_k=k, moon=m)))
                          for m in moons for k in ks]))


def main():
    rows, summary = [], {}
    for fam, pat in FAMILIES.items():
        fam_sum = []
        for s in SEEDS:
            name = pat.format(s)
            cfg = config(name)
            log = list(csv.DictReader(open(EXP / f"{name}_training.csv", newline="")))
            steps = np.array([int(float(r["step"])) for r in log])
            sc = np.array([float(r["score"]) for r in log])
            b = base_score(cfg)
            for st, v in zip(steps, sc):
                rows.append({"family": fam, "model": name, "train_seed": s, "step": int(st),
                             "score": v, "base_score": b})
            env, tr = cfg["env"], cfg["train"]
            ratio = (EPISODE_DAYS * env["w_pos"] / env["w_fuel"]) / (SCORE_DIST / SCORE_FUEL)
            fam_sum.append({"model": name, "best_step": int(steps[sc.argmax()]),
                            "n_checkpoints": len(sc), "total_steps": int(tr["steps"]),
                            "score_first": float(sc[0]), "score_best": float(sc.max()),
                            "score_last": float(sc[-1]), "base_score": b,
                            "first_minus_base": float(sc[0] - b),
                            "weight_ratio": ratio})
            print(f"{name}: best at {steps[sc.argmax()]:,} of {tr['steps']:,} steps, score "
                  f"{sc[0]:.2f} (first) -> {sc[-1]:.2f} (last), base alone {b:.2f}; "
                  f"reward/score distance weight ratio {ratio:.1f}", flush=True)
        summary[fam] = fam_sum
    with open(EXP / "residual_checkpoints.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    (EXP / "residual_checkpoints_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("Saved experiments/residual_checkpoints.csv, experiments/residual_checkpoints_summary.json")


if __name__ == "__main__":
    main()

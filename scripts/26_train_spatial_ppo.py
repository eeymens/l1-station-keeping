"""Phase 10: train a PPO agent on a spatial task (halo orbit, Earth-Moon L1/L2).

Same PPO hyperparameters, network (128-128) and cubic action map as DR-PPO
(phases 5-7); model selection every --eval-every steps on seeds 0-4
(holding + acquisition, mean score over --eval-srp levels), test seeds
100-119 untouched.

    python scripts/26_train_spatial_ppo.py --task halo-se-l1 --dr-srp-max 2 \
        --eval-srp 0,1 --seed 0 --name ppo_halo_s0
    python scripts/26_train_spatial_ppo.py --task point-em-l1 --seed 0 --name ppo_em1_s0
    ... --obs ekf       the agent sees the EKF estimate (ppo_*ekf_s*)
    ... --obs ekf_bias  the Bias-LQG filter's estimate + its bias estimate (ppo_*bekf_s*)

Writes models/<name>.zip (+ .json; the checkpoint with the best selection
score), models/<name>_final.zip (+ .json; the last checkpoint) and
experiments/<name>_training.csv.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.env_util import make_vec_env

from cr3bp.envs.spatial_env import SpatialPolicyController, SpatialStationKeepingEnv
from cr3bp.evaluation3 import SELECT_SEEDS, evaluate3, score3, summarize3

ROOT = Path(__file__).resolve().parents[1]


class Eval(BaseCallback):
    def __init__(self, env_kwargs, every, out_path, srps, navs, days):
        super().__init__()
        self.env = SpatialStationKeepingEnv(**env_kwargs)
        self.every, self.out_path, self.srps, self.navs, self.days = every, out_path, srps, navs, days
        self.best, self.log, self._next = -np.inf, [], every

    def _on_step(self):
        if self.num_timesteps < self._next:
            return True
        self._next += self.every
        ctrl = SpatialPolicyController(self.env,
                                       lambda f: self.model.predict(f, deterministic=True)[0])
        summs = {(k, n): summarize3(evaluate3(self.env.task, ctrl, seeds=SELECT_SEEDS, k_srp=k,
                                              nav=n, days=self.days))
                 for k in self.srps for n in self.navs}
        sc = float(np.mean([score3(s) for s in summs.values()]))
        h, a = summs[(self.srps[0], self.navs[0])].values()
        row = {"step": self.num_timesteps, "score": sc, "holding_dv_mps": h["dv_mps"],
               "holding_dist_km": h["mean_dist_km"], "holding_days": h["days"],
               "acquisition_dv_mps": a["dv_mps"], "acquisition_dist_km": a["mean_dist_km"],
               "acquisition_days": a["days"]}
        self.log.append(row)
        flag = ""
        if sc > self.best:
            self.best = sc
            self.model.save(self.out_path)
            flag = "  <- best"
        print(f"{self.num_timesteps:>8} score {sc:7.2f} | hold {h['days']:5.0f} d "
              f"{h['dv_mps']:.3f} m/s {h['mean_dist_km']:8.2f} km | acq {a['days']:5.0f} d "
              f"{a['dv_mps']:.3f} m/s {a['mean_dist_km']:8.2f} km{flag}", flush=True)
        return True


class WallClockStop(BaseCallback):
    def __init__(self, deadline):
        super().__init__()
        self.deadline = deadline

    def _on_step(self):
        return time.time() < self.deadline


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="halo-se-l1")
    p.add_argument("--steps", type=int, default=3_000_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--n-steps", type=int, default=512)
    p.add_argument("--eval-every", type=int, default=100_000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--log-std-init", type=float, default=-1.0)
    p.add_argument("--w-pos", type=float, default=0.3)
    p.add_argument("--w-fuel", type=float, default=10.0)
    p.add_argument("--episode-days", type=float, default=None,
                   help="training episode length (default 365; 90 for Earth-Moon)")
    p.add_argument("--max-offset-km", type=float, default=None)
    p.add_argument("--obs", choices=("raw", "ekf", "ekf_bias"), default="raw")
    p.add_argument("--dr-srp-max", type=float, default=0.0)
    p.add_argument("--dr-nav", default="", help="lo,hi navigation error factor (log-uniform)")
    p.add_argument("--eval-srp", default="0")
    p.add_argument("--eval-nav", default="1")
    p.add_argument("--eval-days", type=float, default=365)
    p.add_argument("--max-minutes", type=float, default=0.0)
    p.add_argument("--name", required=True)
    args = p.parse_args()
    torch.set_num_threads(1)

    em = args.task.startswith("point-em")
    env_kwargs = {"task": args.task, "w_pos": args.w_pos, "w_fuel": args.w_fuel,
                  "obs_source": args.obs,
                  "episode_days": args.episode_days or (90.0 if em else 365.0),
                  "max_offset_km": args.max_offset_km or (100.0 if em else 1000.0)}
    if args.dr_srp_max > 0:
        env_kwargs["dr_srp_max"] = args.dr_srp_max
    if args.dr_nav:
        env_kwargs["dr_nav"] = [float(v) for v in args.dr_nav.split(",")]
    env = make_vec_env(SpatialStationKeepingEnv, n_envs=args.n_envs, seed=args.seed,
                       env_kwargs=env_kwargs)
    (ROOT / "models").mkdir(exist_ok=True)
    model_path = ROOT / "models" / args.name
    model = PPO("MlpPolicy", env, seed=args.seed, verbose=0, learning_rate=args.lr,
                n_steps=args.n_steps, batch_size=256, n_epochs=10, gamma=args.gamma,
                gae_lambda=0.95, clip_range=0.2, ent_coef=0.0, max_grad_norm=0.5,
                policy_kwargs={"net_arch": {"pi": [128, 128], "vf": [128, 128]},
                               "log_std_init": args.log_std_init})
    cb = Eval(env_kwargs, args.eval_every, model_path,
              tuple(float(v) for v in args.eval_srp.split(",")),
              tuple(float(v) for v in args.eval_nav.split(",")), args.eval_days)
    t0 = time.time()
    cbs = [cb] + ([WallClockStop(t0 + 60 * args.max_minutes)] if args.max_minutes else [])
    model.learn(total_timesteps=args.steps, callback=CallbackList(cbs))
    print(f"Training took {(time.time() - t0) / 60:.1f} min ({model.num_timesteps} steps); "
          f"best score {cb.best:.2f}")
    meta = {"algo": "ppo", "env": env_kwargs, "train": vars(args)}
    Path(model_path).with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    # the last checkpoint too: the selection score weighs distance less than the
    # training reward does, so the best-score checkpoint can be an early one
    final_path = ROOT / "models" / f"{args.name}_final"
    model.save(final_path)
    final_path.with_suffix(".json").write_text(json.dumps(
        {**meta, "checkpoint": "final", "num_timesteps": int(model.num_timesteps)},
        indent=2) + "\n")
    (ROOT / "experiments").mkdir(exist_ok=True)
    with open(ROOT / "experiments" / f"{args.name}_training.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cb.log[0].keys())
        w.writeheader()
        w.writerows(cb.log)


if __name__ == "__main__":
    main()

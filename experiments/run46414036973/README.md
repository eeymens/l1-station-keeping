# Training logs of CI run 46414036973 (halo and halo-EKF agents)

CI run 46414036973 (`.github/workflows/train-phase10.yml`, 30 Nov 2026) trained the
five BEKF agents (`models/ppo_halobekf_s*`, their logs are `experiments/ppo_halobekf_s*_training.csv`)
and retrained the ten halo and halo-EKF agents for 3M steps to obtain their last
checkpoints `models/ppo_halo_s*_final.zip` and `models/ppo_haloekf_s*_final.zip`.
The selected (`models/ppo_halo_s*.zip`, `models/ppo_haloekf_s*.zip`) models and the
training logs `experiments/ppo_halo*_s*_training.csv` are from the earlier run
46368232684 and are unchanged.

The CSVs here are the evaluation lines of the ten retraining jobs, read from the
GitHub Actions job logs (the run's artifact zips were not reachable from the machine
that collected them), at the precision the log prints. Columns as in the other
training logs, with `holding_days` / `acquisition_days` as printed (whole days).

Compared with the logs of run 46368232684 (selection score, to the printed 0.01):

| agent | same as run 46368232684? | `_final.zip` is |
| --- | --- | --- |
| ppo_halo_s0, s1, s4 | yes, every evaluation | the last checkpoint of the same run |
| ppo_haloekf_s0, s3 | yes, every evaluation | the last checkpoint of the same run |
| ppo_halo_s2, s3 | no, from the first evaluation (100k) | the last checkpoint of a new run with the same settings |
| ppo_haloekf_s1, s2, s4 | no, from the first evaluation (100k) | the last checkpoint of a new run with the same settings |

The same code, settings and seed gave identical training in five jobs and not in
the other five; the job logs do not record the runners' CPUs, so the cause (most
likely different runner hardware) is not established.

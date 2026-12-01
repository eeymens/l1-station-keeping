# L1 Station-Keeping: LQR vs Reinforcement Learning

Can a reinforcement learning agent keep a spacecraft at the unstable Sun–Earth L1 point using less fuel (Δv) than a classical LQR controller?

The Sun–Earth L1 point sits about 1.49 million km sunward of Earth. It is an equilibrium of the circular restricted three-body problem (CR3BP), but an unstable one: a spacecraft left there with a 150 m error drifts away by a factor of *e* every 23 days and is more than a million kilometres off within a year. Missions such as SOHO (at L1) and JWST (at L2) fire their thrusters regularly to stay in place. This project builds the dynamics from scratch, verifies them, and compares an LQR controller with DQN and PPO agents on the station-keeping task.

**Short answer: no.** Across three training seeds, PPO with continuous thrust needs 1.3–2.7× LQR's fuel at the same accuracy while holding (DQN: 2–12× against LQR ρ = 3, a single-seed result: both DQN runs used training seed 0) and never beats LQR on fuel. One of the three PPO seeds also handled the thrust limit better than a saturated LQR, but the other two did not.

**Phase 7: what if the real physics differs from the model?** With solar radiation pressure (SRP) and Earth's elliptic orbit added to the simulator only, plain LQR degrades (≈30× the nominal fuel at realistic SRP) and PPO trained with domain randomisation gets within 1.01–1.13× of the best classical fuel while holding L1 to 0.8–3 km. But once the classical side gets its textbook fixes (integral action, a Kalman disturbance estimator), all 80 RL test cases are still dominated. The eccentricity alone has almost no effect; SRP is what matters.

**Phase 8: give RL the missing information.** A memory of the last 10 observations makes PPO *worse*. A residual PPO correction on top of the Kalman bias-estimating LQR is the first learned controller that is **not dominated**: on 100 fresh seeds and after a dense search of 1,011 classical designs per severity, no classical design beats it while holding under SRP. Its edge is at most 0.7 % (≤ 0.01 m/s per year), though, so RL *reaches* the classical frontier rather than moving it.

**Phase 9: the Moon, a reality check and a recurrent policy.** The Moon's pull near L1 *oscillates* (mostly every 14.8 days) on top of a constant part 1.9× SRP, the case where RL was expected to gain. A classical controller that models the Moon's known frequency (Harmonic-LQR, internal model principle) leads the classical side. PPO trained with the Moon spends 0.74–0.98× the fuel of classical controllers that do *not* model it. Against Harmonic-LQR the earlier result (2 of 5 seeds 1.4–1.6 % below its frontier) **did not survive tuning its Kalman filter** (audit K3, `scripts/21`): with the filter's process noise searched too (14,954 designs, seeds kept clean), Harmonic-LQR dominates 4 of 5 training seeds on 100 fresh seeds, and the fifth is 0.998× its frontier (95 % CI 0.995–1.000), i.e. on it. **Once the classical controller models the Moon and is tuned, the gap closes.** Our fuel costs are also in the range of flown L1/L2 missions (SOHO, ACE, WIND, JWST). A recurrent (LSTM) PPO answers phase 8's memory failure: it was the network, not the information. LSTM-PPO uses less fuel than DR-PPO in 33 of 40 cases with SRP and, while holding, comes within 0.3–5.6 % of the classical frontier on 100 fresh seeds, but **it is not on it**: once the Bias-LQR filter's process noise is tuned too (audit Ö2, `scripts/24`, seeds kept clean), a classical design dominates it in all 15 seed/severity cases (14 of 20 were undominated on the test seeds against the untuned phase-7 designs).

📄 **Paper draft:** [`paper/main.pdf`](paper/main.pdf) · **Reproduce everything:** `make reproduce` (see [Reproducing the results](#reproducing-the-results))

![Uncontrolled drift away from L1](figures/l1_escape.png)

*Left: distance from L1 grows exactly at the rate predicted by the unstable eigenvalue (λ = 2.533). Right: the escape trajectory in the rotating frame.*

## Status

| Phase | Content | Status |
| --- | --- | --- |
| 1 | CR3BP simulator, RK4 + DOP853, Jacobi-constant validation | Done |
| 2 | Lagrange points, linear stability, uncontrolled escape from L1 | Done |
| 3 | LQR baseline controller, fuel/accuracy trade-off | Done |
| 4 | Gymnasium environment, DQN agent, comparison with LQR | Done |
| 5 | PPO agent, comparison experiments (Δv, tracking error, robustness), 3 training seeds | Done |
| 6 | Paper draft (numbers generated from the CSVs), one-command reproduction, CI | Done |
| 7 | Model mismatch: elliptic Earth orbit + solar radiation pressure, LQI and Kalman bias-estimating LQR, domain-randomised PPO (5 seeds) | Done |
| 8 | RL with memory and residual RL on Bias-LQR (5 seeds each), confirmation on fresh seeds and a dense classical frontier search | Done |
| 9 | The Moon (Harmonic-LQR, RL trained with the Moon, dense search, fresh-seed confirmation); plausibility check against flown missions; recurrent (LSTM) PPO, 5 seeds | Done |
| 10 | 3-D simulator for any CR3BP system; SOHO-like halo orbit (periodic LQR, Floquet, EKF/LQG); navigation-error sweep (0.1–10×); Earth–Moon L1/L2; 40 PPO agents (raw, EKF or Bias-EKF observations) + last checkpoints, fresh-seed check | Done |

## Results

**Lagrange points (Sun–Earth, μ = 3.0034 × 10⁻⁶)**

| Point | Distance from Earth | Unstable growth rate | e-folding time |
| --- | --- | --- | --- |
| L1 | 1,491,539 km | 2.533 | 23.0 days |
| L2 | 1,501,519 km | 2.484 | 23.4 days |
| L3 | 299,195,479 km | 0.0028 | ~57 years |
| L4, L5 | 1 AU (60° ahead / behind) | 0 (stable, Routh: μ < 0.0385) | — |

![Lagrange points and zero-velocity curves](figures/lagrange_points.png)

**Integrator validation.** Over 10 years, DOP853 keeps the relative Jacobi-constant error below 10⁻¹³; fixed-step RK4 converges with measured order 3.92 (theory: 4).

![Jacobi constant drift and RK4 convergence](figures/jacobi_validation.png)

**LQR station-keeping (phase 3).** A discrete-time LQR updates the thrust once per day from a noisy navigation estimate. Starting 1,000 km from L1, the uncontrolled spacecraft is lost (> 10,000 km) after 61 days; LQR brings it back and holds it for a full year.

![LQR station-keeping](figures/lqr_station_keeping.png)

Sweeping the fuel weight ρ over nine orders of magnitude (5 seeds each) gives the baseline the RL agents must beat:

- **Holding** (start at L1): 0.03–0.95 m/s per year of Δv, for a mean distance of 2.5–0.4 km. Below ~0.4 km, navigation errors set the floor and extra fuel buys almost nothing. Without control, unmodelled forces alone push the spacecraft out within 230–260 days.
- **Acquisition** (start 1,000 km away): the cheapest gain (ρ = 3) needs 1.12 m/s. Lazier gains cost *more*, because the unstable mode keeps growing while the controller waits.

![LQR fuel/accuracy trade-off](figures/lqr_pareto.png)

Error model (1σ, illustrative assumptions): navigation errors of 1 km and 1 mm/s, thrust errors of 2 % in magnitude and 1° in pointing, and a random unmodelled acceleration of 10⁻⁹ m/s² per axis per day (solar radiation pressure changes, the Moon, planets). Raw results: `experiments/lqr_pareto.csv`.

**DQN vs LQR (phase 4).** A DQN agent picks one of 25 actions each day: coast, or thrust in one of 8 directions at 10⁻⁸, 10⁻⁷ or 10⁻⁶ m/s². Two training runs of 1M steps each; the best checkpoint of each run is tested on 20 seeds never used in training or model selection.

| Controller | Holding: Δv / year | Holding: mean distance | Recovery from 1,000 km: Δv | Recovery: mean distance | Runs kept 1 year |
| --- | --- | --- | --- | --- | --- |
| No control | 0 | lost after ~250 days | 0 | lost after 61 days | 0 % |
| LQR (ρ = 3) | 0.062 m/s | 0.5 km | 1.12 m/s | 76 km | 100 % |
| DQN run 1 | 0.42 m/s | 10.9 km | 2.11 m/s | 118 km | 100 % |
| DQN run 2 (lower learning rate, stronger distance penalty) | 0.72 m/s | 1.4 km | 2.17 m/s | 68 km | 100 % |

Both agents learned to keep the spacecraft in every test episode, but LQR uses 2–12× less fuel. Both runs used training seed 0 (they differ in hyperparameters), so this range is a single-seed result, not a seed study like PPO's. The thrust logs show why: while holding, LQR's thrust is about 2 × 10⁻⁹ m/s², five times below the smallest discrete DQN action. Run 1 fires that smallest level on 351 of 365 days; run 2 coasts on 214 days and over-corrects with 10⁻⁷ m/s² on 97. The gap comes from the coarse action set rather than from learning, which is what phase 5 tests with continuous-thrust PPO. Run 1 also collapsed after 700k steps (a known DQN instability); run 2's lower learning rate and slower target updates kept training stable.

![LQR vs DQN](figures/lqr_vs_dqn_l1_run2.png)

**PPO vs LQR (phase 5).** PPO outputs a continuous 2-D thrust vector, capped at the same 10⁻⁶ m/s² as DQN's largest action. The action *a* (|*a*| ≤ 1) is mapped to thrust *u* = *u*ₘₐₓ |*a*|³ *a*/|*a*|: the cubic map makes the ~2 × 10⁻⁹ m/s² holding thrust a moderate action (|*a*| ≈ 0.13) instead of 0.002 of full scale. A second configuration with the plain linear map (|*a*|¹) isolates the effect of this choice. Every run: 3M steps, 8 parallel environments, same reward and model selection as DQN run 2 (~11 min each). Each configuration was trained with three training seeds (0, 1, 2) and otherwise identical hyperparameters, to check that the results are not one lucky run. Test seeds 100–119; the "3 seeds" rows are mean ± standard deviation (n = 3, ddof = 1) across training seeds:

| Controller | Holding: Δv / year | Holding: mean / RMS distance | Recovery: Δv | Recovery: mean distance | Runs kept 1 year |
| --- | --- | --- | --- | --- | --- |
| LQR (ρ = 3) | 0.062 m/s | 0.5 / 0.6 km | 1.12 m/s | 76 km | 100 % |
| DQN run 2 | 0.72 m/s | 1.4 / 1.6 km | 2.17 m/s | 68 km | 100 % |
| PPO, linear thrust map (training seed 0) | 0.41 m/s | 0.4 / 0.5 km | 1.86 m/s | 56 km | 100 % |
| PPO, cubic thrust map (training seed 0) | 0.12 m/s | 0.5 / 0.5 km | 1.60 m/s | 65 km | 100 % |
| PPO, linear thrust map (3 seeds) | 0.39 ± 0.04 m/s | 0.45 ± 0.04 / 0.51 ± 0.04 km | 1.72 ± 0.12 m/s | 72 ± 14 km | 100 % |
| **PPO, cubic thrust map (3 seeds)** | **0.110 ± 0.007 m/s** | **0.57 ± 0.17 / 0.64 ± 0.18 km** | **1.46 ± 0.18 m/s** | **84 ± 30 km** | 100 % |

PPO does not track at exactly the accuracy of LQR ρ = 3, so the fair comparison is against LQR tuned to the *same* accuracy. `scripts/10_seed_study.py` sweeps LQR over 57 values of ρ (10⁻³–10⁴) on the test seeds, keeps the branch from the tightest gain up to the Δv minimum (beyond it, lazier gains cost more fuel again), and interpolates log-log at each model's mean distance:

| PPO model | Holding: × LQR fuel at same accuracy | Recovery: × LQR fuel at same accuracy | Best checkpoint |
| --- | --- | --- | --- |
| cubic, seed 0 | 1.54 | 1.44 | 250k steps |
| cubic, seed 1 | 1.31 | 1.13 | 250k steps |
| cubic, seed 2 | 2.74 | dominated (≥ 1.37) | 200k steps |
| linear, seed 0 | 4.48 | 1.61 | 2.95M steps |
| linear, seed 1 | 5.92 | dominated (≥ 1.48) | 1.2M steps |
| linear, seed 2 | 2.90 | dominated (≥ 1.50) | 2.9M steps |
| **cubic, mean ± std** | **1.87 ± 0.77** | — | |
| linear, mean ± std | 4.43 ± 1.51 | — | |

"Dominated" means the model tracks *less* tightly than the cheapest LQR (ρ ≈ 1.8: 1.11 m/s at 69 km), which is therefore both cheaper and more accurate; the bracket is the ratio to that cheapest LQR, a lower bound. The single-seed figure quoted before ("1.6× / 1.4×", training seed 0, from a coarser interpolation) does not carry over as one number: across three training seeds the cubic agent needs 1.3–2.7× LQR's fuel while holding and 1.1–1.4× (or is dominated) for recovery. What does hold in all three seeds is the conclusion: **every PPO model sits above the LQR curve, so LQR is still Pareto-optimal.**

![PPO training seeds vs the LQR trade-off](figures/seed_study.png)

![LQR vs DQN vs PPO](figures/lqr_vs_phase5.png)

The thrust logs (holding, seed 100) show what changed since phase 4. PPO's median daily thrust is 1.73 × 10⁻⁹ m/s², almost exactly LQR's 1.79 × 10⁻⁹, so the agent did learn the right thrust scale. The extra fuel comes from the tail: PPO thrusts above 10⁻⁸ m/s² on 27 days, LQR on none. With the linear map the median is 1.0 × 10⁻⁸ m/s² (185 days above 10⁻⁸): the network cannot output 0.002 of full scale precisely enough. Across the three training seeds the linear map needs 3.1–4.1× the cubic map's holding fuel (0.39 ± 0.04 vs 0.110 ± 0.007 m/s, while tracking slightly tighter: 0.45 vs 0.57 km) and 1.1–1.3× its recovery fuel, with no overlap between the two configurations in either scenario. **In all 3 training seeds, most of the DQN–LQR gap was the action representation, not learning.** With the cubic map the best checkpoint came early in all 3 training seeds (200k–250k of 3M steps); longer training traded fuel for slightly tighter tracking and never raised the selection score again (`figures/ppo_l1_learning_curve.png`). The linear map is different: its best checkpoints came at 1.2M–2.95M steps.

**Robustness (phase 5).** All controllers were trained or tuned with the nominal error model and start offsets ≤ 1,000 km. `scripts/09_robustness.py` pushes them past that on the test seeds. Because the agents can thrust at most 10⁻⁶ m/s² and plain LQR has no limit, LQR is also flown saturated at 10⁻⁶ m/s² ("sat.").

The PPO column covers the cubic agent's three training seeds (`scripts/09_robustness.py --model ppo_l1 ppo_l1_s1 ppo_l1_s2 --out robustness_seeds`): a range is min–max over the seeds, and kept rates are listed as seed 0 / 1 / 2.

| Sweep (Δv / RMS distance in days 183–365) | LQR | PPO cubic, 3 training seeds | DQN |
| --- | --- | --- | --- |
| All errors ×0 (holding) | 0.00 m/s / 0.0 km | 0.00–0.01 m/s / 0.7–1.5 km | 0.36 m/s / 2.7 km |
| All errors ×1 (holding) | 0.06 m/s / 0.6 km | 0.10–0.12 m/s / 0.5–0.8 km | 0.72 m/s / 1.6 km |
| All errors ×8 (holding) | 0.50 m/s / 4.9 km | 2.02–2.81 m/s / 4.2–4.3 km | 5.49 m/s / 9.6 km |
| Unmodelled force ×100 (holding) | 1.13 m/s / 33 km | 1.87–2.18 m/s / 6.1–9.6 km | 4.10 m/s / 9.6 km |
| Start 2,000 km away: kept | 100 % (sat.: 100 %) | 100 % / 100 % / 100 % | 65 % |
| Start 3,000 km away: kept | 100 % (sat.: 50 %) | 100 % / 50 % / 50 % | 50 % |
| Start 5,000 km away: kept | 100 % (sat.: 50 %) | 50 % / 50 % / 50 % | 25 % |

- **Noise.** No controller lost a single run at up to 8× the nominal errors (all 3 PPO training seeds). PPO's fuel overhead grows with noise, from 1.6–1.9× LQR at nominal to 4.0–5.6× at ×8: it reacts to navigation noise instead of averaging it out, while LQR's gain is linear in the error by construction.
- **Unmodelled forces.** With a 100× stronger unmodelled force, LQR ρ = 3 drifts to 33 km RMS because its gain was tuned for nominal conditions; PPO holds 6–10 km with 1.7–1.9× the fuel. The two are no longer at the same point of the trade-off, so neither "wins" here.
- **Large offsets and the thrust limit.** Apart from DQN at 5,000 km, every lost run started on the Sun–Earth line (0° or 180°), the direction of the unstable mode. A rough estimate of the mode's pull, λ²r, is 0.76 × 10⁻⁶ m/s² at 3,000 km and 1.27 × 10⁻⁶ m/s² at 5,000 km: at 5,000 km it exceeds the 10⁻⁶ m/s² limit, which is why all bounded controllers lose exactly those runs. At 3,000 km recovery is possible but only just: saturated LQR, whose gain ignores the limit, loses all 10 runs on the Sun–Earth line. PPO training seed 0 keeps them, at a cost of ~13 m/s and still 56–215 km off (RMS, second half of the year), **but training seeds 1 and 2 lose exactly the same 10 runs as saturated LQR.** So the earlier claim that PPO handles the thrust limit better than saturated LQR does not hold across training seeds; it was a property of one run. Unlimited LQR keeps everything but needs up to 4.9 × 10⁻⁶ m/s².

![Robustness sweeps](figures/robustness.png)

Raw results: `experiments/comparison_phase5.csv`, `experiments/robustness.csv` (training seed 0 only), `experiments/seed_study.csv` (+ `seed_study_lqr.csv`, the 57-point LQR sweep), `experiments/robustness_seeds.csv`.

**Model mismatch (phase 7).** Everything above uses the circular restricted three-body problem (CR3BP) for both the controllers and the simulator. Phase 7 adds two pieces of physics to the *simulator only* (`src/cr3bp/perturbations.py`), so every controller meets dynamics it was not designed for:

- **Earth's elliptic orbit** (e = 0.0167), in pulsating rotating coordinates (Szebehely 1967): lengths scale with the instantaneous Sun–Earth distance and true anomaly replaces time, so L1 stays at its CR3BP position and e = 0 gives back the CR3BP exactly (tested bit for bit). A brute-force integration in an inertial frame with the Sun and Earth on Kepler ellipses agrees to < 1 m after 30 days.
- **Solar radiation pressure**: 4.56 × 10⁻⁶ N/m² × C_r 1.3 × A/m 0.01 m²/kg ≈ 5.9 × 10⁻⁸ m/s² at 1 AU (C_r and A/m are assumptions). Only 6 % of the thrust limit, but always in the same direction: cancelling it costs ~1.9 m/s per year, and it moves the equilibrium 167 km sunward.

A severity k scales both (e = k × 0.0167, SRP × k; k = 1 realistic, k = 4 four times). New controllers, so the classical side is not left weak against a constant force: **LQI** (LQR + integral action, holds exactly at L1) and **Bias-LQR** (Kalman filter estimating state + constant force, LQR around the cheapest steady state; it parks where gravity balances SRP). **DR-PPO**: 5 PPO agents (training seeds 0–4, unchanged hyperparameters) trained with domain randomisation, k ~ U(0, 4), random season and SRP factor per episode. `scripts/12_model_mismatch.py` flies everything on test seeds 100–119 and compares against **345 classical designs** (3 families × ρ × position scale r_ref = 1000/100/10 km):

| k | Holding: LQR ρ=1 | Bias-LQR ρ=1 | PPO (3 seeds) | DR-PPO (5 seeds) | PPO × best classical | DR-PPO × best classical |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.09 m/s (0.5 km) | 0.04 (0.6) | 0.11 (0.6) | 0.18 (7.9) | 1.99 ± 0.96 | 5.92 ± 1.87 |
| 0.5 | 1.28 (29) | 0.88 (9.2) | 1.12 (11) | 1.04 (2.1) | 1.31 ± 0.02 | 1.10 ± 0.03 |
| 1 | 2.55 (58) | 1.75 (18) | 2.20 (22) | 2.02 (1.4) | 1.26 ± 0.02 | 1.06 ± 0.02 |
| 2 | 5.10 (117) | 3.50 (37) | 4.40 (48) | 3.95 (0.9) | 1.28 ± 0.05 | 1.03 ± 0.01 |
| 4 | 10.26 (234) | 7.00 (74) | 8.99 (118) | 7.80 (1.9) | 1.34 ± 0.07 | 1.02 ± 0.01 |

"× best classical" = model Δv ÷ Δv of the cheapest classical design (any family, ρ, r_ref) that is at least as accurate. Recovery from 1,000 km and every per-seed number: `experiments/model_mismatch.csv`.

- **Eccentricity barely matters, SRP does.** Flown separately, e = 0.067 (k = 4) leaves LQR's holding cost at 0.085 m/s, unchanged from nominal: in pulsating coordinates L1 is still an equilibrium and the eccentricity only scales forces proportional to the distance from it (a few km here; it would matter for 10⁵ km halo orbits). All the change comes from SRP (`experiments/model_mismatch_parts.csv`).
- **The LQR trade-off turns around.** Under SRP, looser LQR gains drift *away* from the Sun, where L1's instability adds to the load, so they are both farther and more expensive. Bias-LQR parks on the sunward side instead (k = 1: 0.40 m/s at 222 km).
- **Nominal PPO** (never trained on SRP) loses no runs but needs 1.23–1.42× the best classical fuel while holding and 1.30–3.92× in recovery.
- **DR-PPO** holds L1 to 0.8–3.0 km at every k > 0, tighter than any ρ = 1 classical design, at 1.01–1.13× the best classical fuel (1.06–1.48× in recovery). But near L1 every controller has to pay the SRP cancellation cost, which pushes all ratios towards 1; in absolute terms DR-PPO still spends 0.06–0.24 m/s per year more. **All 80 RL test cases are dominated** by a classical design that is both cheaper and at least as accurate (73 of them by a Bias-LQR).
- **A near-miss worth reporting.** With only the r_ref = 1000 km designs, DR-PPO at k = 4 looked more accurate than every classical controller. That came from tuning the classical side too narrowly; a tighter position scale removes it.
- **Robustness has a price.** At k = 0, DR-PPO needs 5.9× the best classical fuel and holds 9.7 km sunward of L1. Without memory it cannot tell whether SRP is present, so it thrusts as if an average SRP were acting. Bias-LQR's Kalman filter solves exactly this; an RL agent with memory is the natural next step (phase 8: frame stacking fails; phase 9: an LSTM succeeds).

![Fuel/accuracy under model mismatch](figures/model_mismatch_pareto.png)

![Controllers vs mismatch severity](figures/model_mismatch.png)

Explanatory notes in Turkish (equations, design choices, which line does what): [`docs/faz7_notlar.md`](docs/faz7_notlar.md).

**Memory and residual RL (phase 8).** DR-PPO cannot tell how strong the SRP is; Bias-LQR, which dominates it, estimates exactly that. Two ways to give RL the same information, trained exactly like DR-PPO (same hyperparameters and domain randomisation, 5 training seeds each):

- **MEM-PPO**: the observation holds the last 10 navigation estimates and the last 10 actions (`--history 10`).
- **RES-PPO** (residual RL): thrust = Bias-LQR (ρ = 1) + agent, capped at 10⁻⁶ m/s², and the agent also sees the filter's state and force estimates and the base thrust (`--residual-rho 1`). With a zero action it *is* the Bias-LQR (unit-tested). Writing that test caught a real bug: the filter has to be told the total thrust actually applied, not only its own.

`scripts/13_memory_residual.py` (test seeds 100–119, Δv ÷ cheapest classical design at least as accurate, mean ± std over 5 seeds):

| k | Holding: DR-PPO | MEM-PPO | RES-PPO | RES-PPO seeds not dominated |
| --- | --- | --- | --- | --- |
| 0 | 5.94 ± 1.88 | 12.24 ± 5.11 | 0.992 ± 0.092 | 3/5 |
| 0.5 | 1.095 ± 0.029 | 1.331 ± 0.200 | 0.990 ± 0.005 | 5/5 |
| 1 | 1.057 ± 0.016 | 1.150 ± 0.103 | 0.994 ± 0.001 | 5/5 |
| 2 | 1.026 ± 0.010 | 1.071 ± 0.056 | 0.996 ± 0.003 | 5/5 |
| 4 | 1.016 ± 0.008 | 1.044 ± 0.017 | 0.999 ± 0.003 | 3/5 |

- **Memory did not help.** MEM-PPO is worse than DR-PPO in all 10 k/scenario combinations and much less consistent across seeds. Stacked observations carry the information but also 10× the navigation noise; with the unchanged training budget the network did not learn to use it.
- **Residual RL reaches the frontier.** RES-PPO slides its base *along* the Bias-LQR frontier towards tighter tracking (k = 1: base 18 km / 1.75 m/s → 6.4 km / 1.87 m/s). In recovery it is dominated in all 25 cases (1.03–1.07× the envelope).
- **Confirmation** (`scripts/14_confirmation.py`): 100 fresh seeds (200–299), 570 Bias-LQR and LQI designs per severity (r_ref = 1000/300/100/30/10 km × 57 ρ, at k = 0.5, 1, 2), paired bootstrap. RES-PPO is not dominated in 14 of 15 holding cases, at 0.993–1.001× the envelope.
- **Dense frontier search** (`scripts/15_frontier_search.py`): because the envelope is very flat, Bias-LQR's two tuning parameters were searched on a 21 × 21 grid around the agents (1,011 designs per severity in total). **None dominates any of the 10 agents; 9 of 10 lie below the envelope, by at most 0.7 % (≤ 0.010 m/s per year).**

So residual RL *matches* the best classical controller while holding under SRP, with a margin too small to matter physically. It learned to re-tune its classical base along the frontier, not a better control law. A practical upside: a zero action recovers the trusted classical controller.

![Memory and residual RL vs the classical envelopes](figures/phase8_pareto.png)

Turkish notes: [`docs/faz8_notlar.md`](docs/faz8_notlar.md). Raw results: `experiments/phase8.csv`, `experiments/confirmation*.csv`, `experiments/frontier_search*.csv`.

**Are these fuel costs realistic? (phase 9).** `scripts/17_mission_benchmark.py` sets the yearly Δv at k = 1 beside published station-keeping costs of flown missions. The tasks differ (the missions fly 10⁵ km halo/Lissajous orbits with ~4 burns a year; we hold the point with a daily thrust in a planar model), so only the order of magnitude is comparable, and it agrees:

| | Δv per year [m/s] | |
| --- | --- | --- |
| SOHO 1996–2000 | just over 2 | Dunham & Roberts 2001 |
| SOHO mid-2003–2011 | 0.36* | Roberts 2011 |
| WIND 2004–11 / mid-2008–11 | 1.12* / 0.68* (Roberts: ~1.0 a year for ACE and WIND) | Roberts 2011 |
| ACE 2003–11 | 1.0 | Roberts 2011 |
| JWST (L2) | 2.43† | Dichmann et al. 2014 |
| This work: cheapest classical (drifts ~220 km towards the SRP-shifted equilibrium) | 0.40 | |
| This work: cheapest classical within 10 km | 1.85 | |
| This work: DR-PPO / RES-PPO / LSTM-PPO | 2.02 / 1.87 / 1.90 | |

\* derived from the reported average burn size (SOHO 0.09, WIND 0.28 since 2004 and 0.17 since mid-2008 m/s per burn) × 4 burns a year. † stated directly in the source, but a conservative pre-launch budget (99th-percentile Monte Carlo), not Δv actually spent. Sources re-checked in Nov 2026 (audit Ö6); Roberts (2003)'s "1.2 m/s per revolution" for SOHO could not be verified and was replaced. Holding L1 within 10 km costs more than a halo orbit mainly because the controller has to cancel the SRP push that a halo orbit absorbs into its shape.

![Flown missions vs this work](figures/mission_benchmark.png)

With the Moon included (below), holding within 10 km costs 6.3 m/s per year and the cheapest classical design spends 1.3 m/s while drifting ~720 km: a halo orbit rides the Moon's periodic pull instead of cancelling it.

**A recurrent policy (phase 9).** `scripts/16_lstm.py`: LSTM-PPO is DR-PPO with a 128-unit LSTM (sb3-contrib RecurrentPPO), same budget and seeds, trained on GitHub Actions (`.github/workflows/train-lstm.yml`). Δv ÷ best classical at the same accuracy, test seeds, mean of 5 seeds:

| k | DR-PPO | MEM-PPO | LSTM-PPO | LSTM seeds not dominated |
| --- | --- | --- | --- | --- |
| 0 (holding) | 5.94 | 12.24 | 8.10 | 0/5 |
| 0.5 | 1.095 | 1.331 | 1.007 | 2/5 |
| 1 | 1.057 | 1.150 | 0.996 | 4/5 |
| 2 | 1.026 | 1.071 | 0.998 | 4/5 |
| 4 | 1.016 | 1.044 | 1.000 | 4/5 |

So phase 8's memory failure was the architecture, not missing information. **But it does not reach the frontier** (audit Ö2/Ö11, `scripts/24_lstm_frontier_check.py`): with a dense classical grid screened on seeds 310–319 (incl. the Kalman filter's random walk 2e-11–5e-9 m/s²) and everything flown on fresh seeds 200–299, LSTM-PPO is 1.003–1.056× the classical envelope (95 % bootstrap CIs all above 1) and dominated in 15 of 15 cases (k = 0.5, 1, 2). Against the untuned designs alone, 9 of 15 are undominated. Per-seed results: `experiments/lstm_check_agents.csv`. Other limits: without SRP (k = 0) the LSTM spends 1.5× DR-PPO's fuel, and in recovery all 25 cases are dominated. Full table (incl. recovery) in the paper. Raw results: `experiments/phase9.csv`.

**The Moon (phase 9).** The CR3BP's second body is split into the Earth and the Moon circling their barycentre (same total mass, so L1 stays put; circular coplanar lunar orbit). What is added is the tidal difference: at L1 a constant part of 1.14e-7 m/s² (away from the Sun like SRP, 1.9× as large) plus an oscillation mostly every 14.8 days; its magnitude averages 2.9e-7 m/s² and peaks at 6.4e-7. It is checked against a brute-force inertial integration with two bodies (< 1 m after 30 days). No phase 7–8 controller was built or trained with it. The classical side gets its textbook fix, **Harmonic-LQR** (a Kalman filter with oscillators at 1–3× the synodic rate, internal model principle); since that uses knowledge of the Moon, two RL families are also trained *with* the Moon on CI (DR-PPO-M; RES-PPO-M = residual on Harmonic-LQR).

Holding, test seeds, Δv ÷ cheapest classical design at least as accurate (mean of 5 seeds), and seeds not dominated after a dense search (`scripts/19`, 902 extra designs per condition):

| | Moon: × Moon-agnostic classical | × all classical | not dom. | k = 1 + Moon: × agnostic | × all | not dom. |
| --- | --- | --- | --- | --- | --- | --- |
| DR-PPO | 2.07 | 3.19 | 0/5 | 1.54 | 2.15 | 0/5 |
| MEM-PPO | 1.22 | 1.55 | 0/5 | 1.16 | 1.27 | 0/5 |
| RES-PPO | 1.01 | 1.31 | 0/5 | 1.00 | 1.09 | 0/5 |
| LSTM-PPO | 1.84 | 2.26 | 0/5 | 1.46 | 1.54 | 0/5 |
| DR-PPO-M (trained with the Moon) | 0.89 | 1.36 | 0/5 | 0.82 | 1.03 | 1/5 |
| RES-PPO-M (trained with the Moon) | 0.79 | 0.98 | 1/5 | 0.93 | 0.98 | 0/5 |

"Not dom." for DR-PPO-M and RES-PPO-M at k = 1 + Moon is after the filter-tuning search of `scripts/21` (it was 2/5 and 3/5 before).

- **Memory helps here.** MEM-PPO, worse than DR-PPO under SRP, needs half its fuel under the Moon.
- **RES-PPO-M** sat on the frontier of the phase-9 sweep (0.999–1.005× the dense envelope); against tuned filters it is dominated in every seed (1.015–1.022×, test seeds).
- **DR-PPO-M seeds 2 and 4** were 0.982–0.985× the dense envelope (test and fresh seeds). That sweep left the Kalman filters' process noise `bias_walk_mps2` at 2e-10. **Audit K3 fix** (`scripts/21_k3_tuning_sweep.py`): `bias_walk` 1e-11 – 1e-6 m/s² (11 values) for Bias-LQR and Harmonic-LQR, LQI's integral time 7.5–960 days (8 values), each × 11 r_ref × 41 ρ, plus all earlier designs — 14,954 designs screened on unused seeds 300–309, the 1,992 within 2 % of the screening envelope flown on fresh seeds 200–299 (and test seeds as a check), paired bootstrap over seeds:

| DR-PPO-M seed | km | Δv [m/s] | envelope, before | envelope, after (fresh) | 95 % CI | not dominated |
|---|---|---|---|---|---|---|
| 0 | 16 | 6.335 | – | 1.138 | 1.136–1.140 | no |
| 1 | 14 | 6.459 | – | 1.144 | 1.141–1.147 | no |
| 2 | 170 | 3.864 | 0.985 | 1.027 | 1.021–1.032 | no |
| 3 | 151 | 4.220 | – | 1.062 | 1.059–1.065 | no |
| 4 | 29 | 5.346 | 0.983 | 0.998 | 0.995–1.000 | yes (98 % of resamples) |

  A faster Harmonic-LQR filter (`bias_walk` ≈ 3e-9 – 1e-8) moves its frontier down; the optimum is flat above that. Seed 4's 0.2 % (0.01 m/s per year) is within the frontier's statistical resolution. The earlier "below the classical frontier" claim is withdrawn.
- The filter Riccati equation of Harmonic-LQR could not be solved for `bias_walk ≤ 1e-10` (scipy's Schur method fails on the badly scaled problem). `riccati="balanced"` solves the same equation in scaled coordinates; failures raise `RiccatiError` and are logged by the sweep (0 in practice). The default stays `"legacy"` so every committed result reproduces bit for bit.
- Recovery: all 50 RL cases are dominated.

Reading: RL's advantage under the Moon is the modelling it saves — it beats every classical design that ignores the Moon without anyone writing down its frequency; once the classical side models it and tunes its filter, the gap closes.

![Audit K3: DR-PPO-M vs tuned classical designs](figures/k3_frontier.png)

![The Moon](figures/moon_pareto.png)

Turkish notes: [`docs/faz9_notlar.md`](docs/faz9_notlar.md).

**Current simplifications.** The spacecraft holds the L1 point itself; real missions fly halo or Lissajous orbits around it (to keep the Sun out of the antenna beam). Motion is planar, and thrust is a low, continuous push updated daily rather than impulsive burns weeks apart. These are deliberate, so LQR and RL are compared on identical, controlled conditions.

**Thrust limit (audit Ö7).** The RL agents are capped at 1e-6 m/s², the classical designs are not. `scripts/23_classical_thrust_limit.py` re-flies every classical envelope design capped: while holding only 53 of 2,833 ever exceed the cap (peak 1.7e-6 m/s², all under the Moon) and capping changes Δv by ≤ 0.05 %, so the holding results stand as they are. In recovery 438 of 584 exceed it (up to 355×); capped they come back more slowly. RL is still dominated in 194 of 200 recovery cases against the capped designs (the 6 exceptions are residual agents), but the recovery comparison favours the classical side.

**Phase 10: halo orbit, navigation error, Earth–Moon** (`docs/faz10_notlar.md`, `scripts/26`–`31`)

- **Halo orbit** (Sun–Earth L1, Az = 120,000 km, period 177.9 d, Ay = 665,385 km, SOHO-like; Floquet multiplier 1735, e-fold 23.8 d). In the CR3BP a Kalman filter is what matters, and the Floquet-EKF / LQG frontier is <!--m:pxHaloRawEkfKzeroHoldEnvMin-->7.82<!--/m-->–<!--m:pxHaloRawEkfKzeroHoldEnvMax-->28.85<!--/m-->× cheaper than the raw and EKF PPO agents. With SRP every controller pays ~<!--m:srpCancelDv-->1.9<!--/m--> m/s per year to cancel it (a_SRP × 1 year, a floor that pulls all ratios towards 1); Bias-LQG forms the accurate end of the envelope (<!--m:hlOneBiasDistMax-->0.85<!--/m--> km for <!--m:hlOneBiasDvMin-->1.91<!--/m--> m/s down to <!--m:hlOneBiasDistMin-->0.50<!--/m--> km, the most accurate design, for <!--m:hlOneBiasDvMax-->2.60<!--/m--> m/s); raw and EKF agents are <!--m:pxHaloRawEkfKoneHoldEnvMin-->1.08<!--/m-->–<!--m:pxHaloRawEkfKoneHoldEnvMax-->1.21<!--/m-->× the envelope and dominated. The default EKF has no force state, so under SRP the EKF agents see a biased estimate; agents given the Bias-LQG filter's estimate and force estimate (BEKF) come within <!--m:pbHaloBekfKoneAllMin-->1.01<!--/m-->–<!--m:pbHaloBekfKoneAllMax-->1.04<!--/m-->× (selected and last checkpoints, test and fresh seeds) but **all are dominated, by Bias-LQG**: the classical controller with the same filter. (Audit of PR 4: Bias-LQG was first swept at r_ref = 1000 km only; with r_ref 10–1000 km and ρ down to 1e-3, as for LQR, the earlier "2 of 5 BEKF agents undominated" disappeared.) Without SRP even a raw LQR alone dominates every raw agent (<!--m:pxHaloRawKzeroHoldLqrMin-->3.99<!--/m-->–<!--m:pxHaloRawKzeroHoldLqrMax-->12.19<!--/m-->×). Following the CR3BP halo rigidly with Earth's eccentricity costs <!--m:eccDvMin-->30<!--/m-->–<!--m:eccDvMax-->32<!--/m--> m/s per year, which is why missions design the reference in an ephemeris model (not done here). Halo agents are mostly early checkpoints (<!--m:hlBestStepEarly-->11<!--/m--> of <!--m:hlBestStepOf-->15<!--/m--> selected at ≤ 500k steps): the selection score weighs distance less than the reward does; the last (3M-step) checkpoints are evaluated too (`experiments/phase10_final.csv`; <!--m:pqRerunN-->5<!--/m--> of the <!--m:pqRerunOf-->10<!--/m--> raw/EKF ones come from a retraining that diverged, `experiments/run46414036973/`).
- **Navigation error** (planar L1, k = 1, error × 0.1–10): DR-PPO goes from ~1.0× the classical (Kalman) envelope at 0.1× to 2.9–5.1× at 10×; noise-randomised training helps a little, RES-PPO on top of the Kalman filter stays at ~1.01–1.03×. Against a raw-data LQR, PPO is cheaper up to the default noise; at 3× the raw LQR dominates 1 of 5 agents, at 10× all 5, and in recovery all 5 at every level.
- **Earth–Moon L1/L2** (e-fold 1.5 / 2.0 days, control every 6 h): navigation noise dominates (raw LQR 4.0 m/s per year at L1, LQG 0.44). Raw PPO spends <!--m:pxEmOneRawKzeroHoldSameMin-->0.61<!--/m-->–<!--m:pxEmOneRawKzeroHoldSameMax-->0.71<!--/m-->× (L1) and <!--m:pxEmTwoRawKzeroHoldSameMin-->0.52<!--/m-->–<!--m:pxEmTwoRawKzeroHoldSameMax-->0.62<!--/m-->× (L2) the fuel of the unfiltered classical controllers while holding, undominated by them (<!--m:pgEmOneRawKzeroSameMin-->0.60<!--/m-->–<!--m:pgEmOneRawKzeroSameMax-->0.70<!--/m-->× and <!--m:pgEmTwoRawKzeroSameMin-->0.52<!--/m-->–<!--m:pgEmTwoRawKzeroSameMax-->0.61<!--/m-->× on fresh seeds), and also in recovery (<!--m:pxEmOneRawKzeroAcqSameMin-->0.76<!--/m-->–<!--m:pxEmOneRawKzeroAcqSameMax-->0.92<!--/m-->× and <!--m:pxEmTwoRawKzeroAcqSameMin-->0.70<!--/m-->–<!--m:pxEmTwoRawKzeroAcqSameMax-->0.89<!--/m-->×), but ~6× the Kalman-filtered envelope (LQG gets the same measurements; the difference is its filter). The Earth–Moon model is a pure CR3BP (no Sun, lunar eccentricity or SRP). Given the EKF estimate, PPO comes within 1.04–1.32× of it on test seeds; on fresh seeds a few episodes fall into a thrust limit cycle (up to ~92 m/s in a year) — a tail the classical controllers do not have.

Same pattern as phases 1–9, with a narrow RL advantage: PPO beats only unfiltered classical controllers, on the halo with SRP while holding and at Earth–Moon in both scenarios, and up to the default navigation error; on the halo without SRP even a raw LQR beats it, and with a Kalman filter or a force estimator the classical side is at least as good almost everywhere and level where it is not (raw-data agents at 0.1× the navigation error, <!--m:nnRawFpointoneMin-->1.000<!--/m-->–<!--m:nnRawFpointoneMax-->1.012<!--/m-->× its envelope, and one Earth–Moon L2 EKF agent in recovery, <!--m:pxEmTwoEkfKzeroAcqEnvMin-->0.98<!--/m-->×).

## The model

Nondimensional units: the Sun–Earth distance is 1, the total mass is 1, and one year is 2π time units (1 time unit ≈ 58.1 days). In the frame rotating with the Earth:

```
x'' - 2y' = ∂Ω/∂x + uₓ
y'' + 2x' = ∂Ω/∂y + u_y
z''       = ∂Ω/∂z + u_z

Ω = (x² + y²)/2 + (1 - μ)/r₁ + μ/r₂
```

`u` is the control acceleration supplied by the thrusters. With `u = 0` the Jacobi constant `C = 2Ω − v²` is conserved, which is the main accuracy check.

Velocity Verlet is not used because the Coriolis term depends on velocity, which breaks the scheme's symplectic property. RK4 (fixed step) drives the RL environment; DOP853 (adaptive, scipy) is the reference.

## Reproducing the results

```bash
git clone https://github.com/eeymens/l1-station-keeping.git
cd l1-station-keeping
make install        # pip install -e ".[dev,rl]"  (CPU-only PyTorch is enough)
make test           # pytest, 111 tests
make reproduce      # every figure, CSV and paper number from the trained models (~12 h on two cores; see the Makefile for the split)
make paper          # paper/main.pdf (needs LaTeX)
```

`make reproduce` evaluates the trained agents in `models/`; it does not retrain them. Re-running it on the committed models reproduces the CSVs in `experiments/` exactly. `make train` retrains all 38 agents from scratch (~13 h on one core, plus ~20 h for the five LSTM agents, which we trained on CI); PyTorch's nondeterminism across machines means retrained agents will differ slightly from the committed ones. `make -n <target>` prints the individual commands, one script per figure:

| Script | Output |
| --- | --- |
| `01_lagrange_points.py` | Lagrange-point table, `figures/lagrange_points.png` |
| `02_jacobi_validation.py` | `figures/jacobi_validation.png` |
| `03_l1_escape.py` | `figures/l1_escape.png` |
| `04_lqr_station_keeping.py` | `figures/lqr_station_keeping.png` |
| `05_lqr_pareto.py` | `experiments/lqr_pareto.csv`, `figures/lqr_pareto.png` |
| `06_train_dqn.py` | `models/dqn_*`, training log and learning curve |
| `07_compare_controllers.py` | `experiments/comparison_*.csv`, `figures/lqr_vs_*.png` |
| `08_train_ppo.py` | `models/ppo_*`, training log and learning curve |
| `09_robustness.py` | `experiments/robustness*.csv`, `figures/robustness*.png` |
| `10_seed_study.py` | `experiments/seed_study*.csv`, `figures/seed_study.png` |
| `12_model_mismatch.py` | `experiments/model_mismatch*.csv`, `figures/model_mismatch*.png` (phase 7) |
| `13_memory_residual.py` | `experiments/phase8.csv`, `figures/phase8_pareto.png` (phase 8) |
| `14_confirmation.py` | `experiments/confirmation*.csv` (phase 8, seeds 200–299) |
| `15_frontier_search.py` | `experiments/frontier_search*.csv` (phase 8, dense classical search) |
| `16_lstm.py` | `experiments/phase9.csv`, `figures/phase9_pareto.png` (phase 9, recurrent PPO) |
| `17_mission_benchmark.py` | `experiments/mission_benchmark.csv`, `figures/mission_benchmark.png` (phase 9) |
| `18_moon.py` | `experiments/moon*.csv`, `figures/moon_pareto.png` (phase 9, the Moon) |
| `19_moon_frontier.py` | `experiments/moon_frontier*.csv` (phase 9, dense classical search under the Moon) |
| `20_moon_confirmation.py` | `experiments/moon_confirmation*.csv` (phase 9, seeds 200–299) |
| `21_k3_tuning_sweep.py` | `experiments/k3_*.csv`, `figures/k3_frontier.png` (audit K3: filter process-noise / integral-time search, screening seeds 300–309, fresh seeds 200–299) |
| `11_paper_assets.py` | `paper/generated/` — every number and table in the paper |

Package versions verified to reproduce the committed results: [`requirements-lock.txt`](requirements-lock.txt).

**Phase 10 models were trained in two CI runs** (versions read from each zip's `system_info.txt`; both Python 3.12.16, torch 2.15.0+cpu, stable-baselines3 2.9.2, gymnasium 1.4.0):

| CI run | models | numpy | cloudpickle |
| --- | --- | --- | --- |
| 46368232684 | the 35 selected agents of the first phase 10 run (`ppo_halo*`, `ppo_haloekf*`, `ppo_em*`, DRN-PPO) | 2.5.5 | 3.1.3 |
| 46414036973 | the 5 BEKF agents (`ppo_halobekf_s*`) and the 15 halo last checkpoints (`*_final.zip`) | 2.5.3 | 3.1.2 |

The lock file (Python 3.13, torch 2.14.1, numpy 2.5.3, cloudpickle 3.1.2) reproduces their evaluation exactly, but retraining them needs torch 2.15.0; `.github/workflows/train-phase10.yml` now pins torch 2.15.0 (CPU wheel) and the other packages to the lock file. In run 46414036973, 5 of the 10 retrained halo/halo-EKF jobs repeated the first run's training logs and 5 diverged from the first evaluation on (`experiments/run46414036973/`).

**What is byte-for-byte reproducible.** `scripts/11` and `scripts/25` write the same `.tex` files, macros and tables on any machine, and the same figure PDFs when run twice on the same machine (`SOURCE_DATE_EPOCH` is fixed); figure PDFs are byte-identical only with the same font installation (the drawing is the same, the embedded font subsets differ). The classical sweeps of `scripts/27` agree across machines to about 1e-5 relative per episode, except the Floquet designs with a dead band, whose thrust switches on a threshold: there a last-digit difference can change an episode by tens of per cent and a 20-seed mean by up to ~1 % (measured Dec 2026 against the committed halo sweep; no reported number changes).

```python
import numpy as np
from cr3bp import MU_SUN_EARTH, lagrange_points, stability, rhs, dop853

mu = MU_SUN_EARTH
l1 = lagrange_points(mu)["L1"]
print(stability(l1, mu)["efold_days"])       # ~23.0

s0 = np.r_[l1 + [1e-9, 0, 0], 0, 0, 0]       # 150 m off L1, at rest
t, states = dop853(lambda t, s: rhs(t, s, mu), s0, t_end=6.0)
```

## Repository layout

```
src/cr3bp/
  constants.py     mass ratio and unit conversions (km, days, m/s)
  dynamics.py      equations of motion, effective potential, Jacobi constant
  integrators.py   RK4 and DOP853
  lagrange.py      L1–L5, Hessian, linearisation, eigenvalue stability
  control/
    station_keeping.py   simulator: daily thrust, navigation/thrust errors, delta-v log
    lqr.py               ZOH discretisation, discrete Riccati, LQR controller
    lqi.py               phase 7: LQI and Kalman bias-estimating LQR (Bias-LQR)
    harmonic.py          phase 9: Harmonic-LQR (internal model of the Moon's frequencies)
    riccati.py           Kalman-filter Riccati solve ("balanced" default, "legacy" for the RES bases)
  perturbations.py       phase 7: elliptic Earth orbit (pulsating coords) + solar radiation pressure;
                         phase 9: the Moon
  envs/l1_env.py         gymnasium environment (discrete or continuous thrust, history, residual base)
  evaluation.py          common test protocol: same scenarios and seeds for every controller
  training.py            shared RL pieces: evaluation callback, model config, load_policy
models/            trained agents (best checkpoint of each run) + .json with env settings
experiments/       raw CSV/JSON results
scripts/           one script per figure or check (01-24, see the Makefile)
tests/             pytest suite
docs/              explanatory notes (phases 7, 8 and 9, in Turkish)
figures/           generated plots
paper/             manuscript (main.tex, references.bib, generated/ numbers and tables)
Makefile           install, test, reproduce, paper, train
```

## References

- W. S. Koon, M. W. Lo, J. E. Marsden, S. D. Ross, *Dynamical Systems, the Three-Body Problem and Space Mission Design*.
- V. Szebehely, *Theory of Orbits: The Restricted Problem of Three Bodies*. Academic Press, 1967.
- S. H. Strogatz, *Nonlinear Dynamics and Chaos*.
- R. S. Sutton, A. G. Barto, *Reinforcement Learning: An Introduction*, 2nd ed. MIT Press, 2018.
- Full reference list: [`paper/references.bib`](paper/references.bib).

## Citing

If you use this code or its results, please cite it via [`CITATION.cff`](CITATION.cff) (GitHub's "Cite this repository" button).

## License

MIT © 2026 Emir Eymen Sargın

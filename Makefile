# Reproduce everything in the repository.
#
#   make install     install the package with all extras
#   make test        run the test suite
#   make reproduce   regenerate every figure, CSV and paper number from the
#                    trained models in models/: ~11.5 h on two cores (measured
#                    Nov-Dec 2026): phase 7-8 sweeps ~4 h (scripts 12-15), Moon
#                    sweeps ~1.5 h (18-20), K3 filter search ~3.5 h (21),
#                    audit checks ~3.5 h (22-24), phase 10 ~2.5 h (27-31),
#                    the rest minutes
#   make paper       build paper/main.pdf (needs a LaTeX distribution)
#   make rapor       build the Turkish TÜBİTAK 2204-A report paper/rapor_tr/rapor_tr.pdf
#                    (needs LuaLaTeX, biber and biblatex-apa; see paper/rapor_tr/README.md)
#   make train       retrain every RL agent from scratch (~13 h on one core,
#                    plus ~20 h for the five LSTM agents; the 40 phase-10
#                    agents are trained on CI, .github/workflows/train-phase10.yml;
#                    results will differ slightly from the committed models)
#
# Run `make -n <target>` to see the commands without running them.

PYTHON ?= python
S := scripts

.PHONY: install test reproduce figures lqr evaluate mismatch phase8 phase9 missions k3 audit phase10 paper-assets rapor-assets paper rapor train clean-paper

install:
	$(PYTHON) -m pip install -e ".[dev,rl]"

test:
	L1_REQUIRE_RL=1 $(PYTHON) -m pytest -q

reproduce: test figures lqr evaluate mismatch phase8 phase9 missions k3 audit phase10 paper-assets rapor-assets

# Phases 1-2: dynamics, Lagrange points, uncontrolled escape (seconds)
figures:
	$(PYTHON) $(S)/01_lagrange_points.py
	$(PYTHON) $(S)/02_jacobi_validation.py
	$(PYTHON) $(S)/03_l1_escape.py

# Phase 3: LQR baseline and its fuel/accuracy sweep (~1 min)
lqr:
	$(PYTHON) $(S)/04_lqr_station_keeping.py
	$(PYTHON) $(S)/05_lqr_pareto.py

# Phases 4-5: test-seed evaluation of the trained agents (~9 min)
evaluate:
	$(PYTHON) $(S)/07_compare_controllers.py --model dqn_l1
	$(PYTHON) $(S)/07_compare_controllers.py --model dqn_l1_run2
	$(PYTHON) $(S)/07_compare_controllers.py --model dqn_l1_run2 ppo_l1 ppo_l1_linear --out phase5
	$(PYTHON) $(S)/09_robustness.py --model dqn_l1_run2 ppo_l1
	$(PYTHON) $(S)/09_robustness.py --model ppo_l1 ppo_l1_s1 ppo_l1_s2 --out robustness_seeds
	$(PYTHON) $(S)/10_seed_study.py

# Phase 7: model mismatch (elliptic Earth orbit + solar radiation pressure)
mismatch:
	$(PYTHON) $(S)/12_model_mismatch.py

# Phase 8: RL with memory, residual RL on Bias-LQR, confirmation on fresh seeds
phase8:
	$(PYTHON) $(S)/13_memory_residual.py
	$(PYTHON) $(S)/14_confirmation.py
	$(PYTHON) $(S)/15_frontier_search.py

# Phase 9: recurrent (LSTM) PPO (~5 min)
phase9:
	$(PYTHON) $(S)/16_lstm.py

# Phase 9: the Moon as unmodelled physics (~45 min on two cores) and a dense
# classical frontier search under it (~45 min) with a fresh-seed check (~30 min),
# then the yearly delta-v vs.
# flown L1/L2 missions (seconds)
missions:
	$(PYTHON) $(S)/18_moon.py
	$(PYTHON) $(S)/19_moon_frontier.py
	$(PYTHON) $(S)/20_moon_confirmation.py
	$(PYTHON) $(S)/17_mission_benchmark.py

# Audit K3: the Moon comparison with the classical filters' process noise
# (bias_walk) and LQI's integral time also swept, ~15,000 designs screened on
# seeds 300-309, the best ~2,000 re-flown on fresh seeds 200-299 (~3.5 h on
# two cores; needs the missions target)
k3:
	$(PYTHON) $(S)/21_k3_tuning_sweep.py

# Audit follow-ups (Nov 2026): residual checkpoints (Ö1, ~1 min), LSTM frontier
# re-check on screening + fresh seeds (Ö2/Ö11, ~2.5 h, needs phase8's scripts/14),
# classical thrust vs. the agents' limit (Ö7, ~1 h, needs every sweep above)
audit:
	$(PYTHON) $(S)/22_residual_checkpoints.py
	$(PYTHON) $(S)/24_lstm_frontier_check.py
	$(PYTHON) $(S)/23_classical_thrust_limit.py

# Phase 10: halo orbit, navigation error, Earth-Moon L1/L2 (~2.5 h on two cores,
# with the committed fresh-seed cache experiments/phase10_fresh_perseed.csv.gz):
# classical sweeps (27, ~40 min: the halo part 15 min, measured Dec 2026),
# navigation-error sweep (28, ~50 min), agents vs. classical frontier on test and
# fresh seeds + halo eccentricity check (29, ~15 min with the cache, ~1.5 h
# without), its audit modes (--fresh-same-info and --per-family seconds with the
# cache, --final ~12 min), rare expensive episodes of the Earth-Moon agents on
# fresh seeds (30, ~15 min; --extended seconds, it reads the cache) and the
# classical envelope designs' thrust (31, ~5 min)
phase10:
	$(PYTHON) $(S)/27_phase10_classical.py      # one file per task
	$(PYTHON) $(S)/28_nav_noise.py
	$(PYTHON) $(S)/29_phase10_compare.py
	$(PYTHON) $(S)/29_phase10_compare.py --fresh-same-info
	$(PYTHON) $(S)/29_phase10_compare.py --final
	$(PYTHON) $(S)/29_phase10_compare.py --per-family
	$(PYTHON) $(S)/30_phase10_tails.py
	$(PYTHON) $(S)/30_phase10_tails.py --extended
	$(PYTHON) $(S)/31_phase10_classical_thrust.py

# Phase 6: every number and table in the paper, from experiments/*.csv
paper-assets:
	$(PYTHON) $(S)/11_paper_assets.py

paper: paper-assets
	cd paper && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

# Turkish report: numbers/tables/figures converted from paper/generated (seconds)
rapor-assets: paper-assets
	$(PYTHON) $(S)/25_rapor_tr_assets.py

rapor: rapor-assets
	cd paper/rapor_tr && latexmk -lualatex -interaction=nonstopmode -halt-on-error rapor_tr.tex

clean-paper:
	cd paper && latexmk -C
	cd paper/rapor_tr && latexmk -C rapor_tr.tex

# Retraining overwrites models/ and the training logs. Each PPO run takes ~11 min
# with 8 environments (domain-randomised phase-7 runs ~25 min); DQN runs ~22 min each.
train:
	$(PYTHON) $(S)/06_train_dqn.py --steps 1000000
	$(PYTHON) $(S)/06_train_dqn.py --steps 1000000 --lr 1e-4 --target-update 10000 \
		--w-pos 0.3 --name dqn_l1_run2
	for seed in 0 1 2; do \
		suffix=$$( [ $$seed -eq 0 ] && echo "" || echo "_s$$seed" ); \
		$(PYTHON) $(S)/08_train_ppo.py --steps 3000000 --seed $$seed --name ppo_l1$$suffix; \
		$(PYTHON) $(S)/08_train_ppo.py --steps 3000000 --seed $$seed --action-power 1 \
			--name ppo_l1_linear$$suffix; \
	done
	for seed in 0 1 2 3 4; do \
		$(PYTHON) $(S)/08_train_ppo.py --steps 3000000 --seed $$seed --dr-k-max 4 \
			--eval-ks 0,1,2,4 --name ppo_dr_s$$seed; \
		$(PYTHON) $(S)/08_train_ppo.py --steps 3000000 --seed $$seed --dr-k-max 4 \
			--eval-ks 0,1,2,4 --history 10 --name ppo_mem_s$$seed; \
		$(PYTHON) $(S)/08_train_ppo.py --steps 3000000 --seed $$seed --dr-k-max 4 \
			--eval-ks 0,1,2,4 --residual-rho 1 --name ppo_res_s$$seed; \
		$(PYTHON) $(S)/08_train_ppo.py --steps 3000000 --seed $$seed --dr-k-max 4 \
			--eval-ks 0,1,2,4 --dr-moon-max 2 --eval-moons 0,1 --name ppo_drm_s$$seed; \
		$(PYTHON) $(S)/08_train_ppo.py --steps 3000000 --seed $$seed --dr-k-max 4 \
			--eval-ks 0,1,2,4 --dr-moon-max 2 --eval-moons 0,1 --residual-rho 1 \
			--residual-base harmonic --name ppo_resm_s$$seed; \
	done
	# phase 9 LSTM agents: ~4 h each on one core (we trained them on CI,
	# .github/workflows/train-lstm.yml)
	for seed in 0 1 2 3 4; do \
		$(PYTHON) $(S)/08_train_ppo.py --steps 3000000 --seed $$seed --dr-k-max 4 \
			--eval-ks 0,1,2,4 --lstm 128 --name ppo_lstm_s$$seed; \
	done

# Belief-state world model for Sawyer Door (2026-12-19 to 2026-12-21)

Labels: **DATA** = measured; **INFERENCE** = reading of the data; **HYPOTHESIS** = untested idea. One seed throughout.

## Overview

- **The flow world model was the bottleneck.** In the 156k Door run it drifted over long rollouts, so Go judged door states unreachable. We replaced it with a belief-state world model: mixture beliefs fed back without sampling.
- **Offline, the belief model predicts the door much better** (DATA). At 40 moves, median door error is 0.005 m against the flow's 0.021 m, and still-door drift is 0.0007 m against 0.015 m. On Tabletop it is worse for the moving mug.
- **It is now the world model of a live 300k Door run.** The run evaluates at 7–8/13, flat; doing nothing scores 7.
- **On a broad, fixed test set, the model improves where the agent goes.**
- **The door is still not explored on purpose.** The curiosity reward pays for model improvement, so it works through empty hand space region by region. The few door contacts so far happened by chance.

## Question

Can a world model that rolls out accurately over 40 moves (the planning horizon) make the general MoReFree-style candidate explore and solve Sawyer Door, without door-specific signals?

## Background (earlier in this study)

1. **Stopped flow-WM Door run** (`door-candidate-fresh-both-300k-seed0`, 156k moves).
   - The run played with the door only from about 120k.
   - Diagnosis (DATA): Go's arrival head gave almost every replay door state a near-zero probability of being reached, because the flow world model's imagined 40-move rollouts drifted.
   - The real problem was that the available door states could not be reached under the model, not that the agent lacked interest.
2. **Progress fix** (`explorer_reward.progress_refit_old`, commit e2b730f8). The curiosity reward's progress term compares the current error predictor with an old one. The old predictor is now refit on current data, so "progress" no longer rewards stale gaps. Lowest-risk change; kept on.
3. **Deterministic and flow alternatives** were checked. Long-horizon drift was the common failure. Priam chose a belief-state model: everything is a belief, and a real observation is a confident belief.

## Design: the belief world model

Code: `src/morefree_jax/belief_world.py`; the offline versions are in `scripts/belief_wm.py` and `scripts/belief_train.py` in this folder.

- **Belief:** a mixture of K=4 diagonal Gaussians over the 7-dim observation, in normalized units. A real observation is a confident belief: one component, sd at the floor 0.0025.
- **Model:** a causal transformer over the last 17 steps, with one token per observation dimension (means, log sds, weights) and one per action dimension. It outputs the next belief: means are deltas from the current belief's weighted mean, and sd = floor + softplus.
  - **Autoregressive over beliefs:** the full mixture is fed back, never a sample.
- **Training:** a recursive rollout of k moves on the model's own beliefs, with mixture NLL of the real observation at every step.
  - Curriculum k = 1, 4, 8, 16, 40, each stage to patience on validation.
- **Speed-ups (all kept):**
  - a cached trunk with rotary time positions: each imagined step computes only the new step;
  - bf16 trunk (float32 head and loss);
  - batch 256;
  - Curious Replay priorities (one per window).
  - Measured at k=40, free GPU: 1,520 ms per 1,000 windows originally, 250 ms with all four.
- **In the agent (decision 3A):**
  - Imagined rollouts carry the belief and its cache internally.
  - Policies, rewards and heads see one observation drawn from the belief: a component picked by weight, then mean + sd·z.
  - Shortcut: the component is picked from the same noise z (via ndtr(sum z/√D)). This keeps every caller's noise unchanged; the choice is slightly correlated with z.
- **Refits in the run:**
  - The first refit runs the full curriculum to patience.
  - Later refits are warm starts of 1,000 updates (about 333 each at k = 1, 8, 40), keeping the better of start and end on 40-step validation.
  - Deep fits (16- and 40-step stages to patience every 10th refit) were planned, then turned off; see below.
- **Not decided yet:** how the curiosity reward should use the belief (decision 4), and whether policies should read the belief directly.

## What ran

| Experiment | Config / location | Status |
|---|---|---|
| Offline belief WM, uniform replay, original trunk | scratchpad `belief_*_curriculum_train` | done, Door + Tabletop |
| Offline, cached trunk | `belief_*_cached_train` | done |
| Offline, cached + bf16 + batch 256 + Curious Replay ("fast_curious") | `belief_*_fast_train` | done |
| Smoke run on the real simulator, 9k moves | `configs/experiments/engineering/morefree_door_candidate_belief_smoke9k_seed0_20261221.json` | passed |
| Door 300k, belief WM + progress fix | `configs/experiments/ablations/morefree_door_candidate_belief_300k_seed0_20261221.json` → archive `door-candidate-belief-300k-seed0` | ran 0–33k, stopped |
| Same, deep fits off, continued from the 30k saved state | `.../morefree_door_candidate_belief_nodeep_300k_seed0_20261221.json` (commit b79074be) → `door-candidate-belief-nodeep-300k-seed0` | **live** (75k at writing) |

- Offline models were trained and evaluated on each stopped run's replay: Door 156k, Tabletop 150k.
- The archives are under `results/morefree-remaining-benchmarks/` on the Windows drive (`/mnt/c/home/...`). They are not in git.

## Results

### 1. Offline accuracy, open-loop 40-move rollouts (DATA)

Median object error in metres at 40 moves. Validation windows; "moving" means the object moved ≥ 1 cm in the 40 moves. The flow score is the mean of 32 samples.

| Model | Door, door moving (2,048) | Door, still (3,995) | Tabletop, mug moving (2,048) | Tabletop, still (1,477) |
|---|---|---|---|---|
| Flow (run's WM) | 0.021 | 0.015 | 0.041 | 0.031 |
| Belief, uniform replay | 0.017 | 0.0035 | 0.041 | 0.019 |
| Belief, cached trunk | 0.016 | 0.0023 | 0.099 | 0.018 |
| Belief, fast_curious | **0.005** | **0.0007** | 0.078 | 0.035 |

- Door, door moving, fast_curious: cov90 is 83% (share of true coordinates inside the central 90% of the belief) against the flow's 55%, and NLL at step 40 is −6.8.
- **INFERENCE:**
  - On Door the fast model is 4× more accurate on door motion and about 20× on drift.
  - Tabletop regressed for the moving mug with the cached trunk. It was accepted for now, since Door is the target.
- Training wall time: cached about 20 min, against 44–56 min for uniform. The fast run's time is unreliable because it was paused.

### 2. Smoke run (DATA)

- 9k moves on the real Door simulator. All parts trained, and save and restore were exact.
- World-model refit times: 121 s for the first (capped curriculum) and 24 s for a warm refit.

### 3. Refit cost in the live run (DATA)

- First refit (full curriculum on 3k prefill moves): 24.7 min of world-model time, 28 min for the whole refit.
- Warm refits: 0.6–0.7 min of world-model time, 5.5–8 min for the whole refit.
- First deep fit (33k): 17.9 min of world-model time and 24 min in total. Its 40-step validation NLL ended at +2.2. The same 33k data under a warm refit gave +0.5.
- **Deep fits were turned off** (Priam's call). The run was continued from the 30k saved state (`continue_state`).
- Correction: the jump at 33k came from new open-door data entering the validation set, not from the deep fit itself. The deep fit added cost without gain.

### 4. Is the world model improving? Broad fixed test (DATA)

- **Test set:** windows from the stopped flow run's 156k replay. A different policy collected it, it has real door play, and this run never trained on it.
- 1,024 windows per group: 17 moves of history plus 40 real moves.
- Every saved model of the run rolls out 40 steps. Mixture NLL at steps 1 / 10 / 40, lower is better.

| Model | Door moving ≥ 1 cm | Door open, still | Door closed, still |
|---|---|---|---|
| 6k | 542 / 37,726 / 265,120 | −12.5 / 91 / 452 | −16.0 / 50 / 191 |
| 21k | 403 / 28,746 / 201,958 | −19.4 / 1.8 / 40.7 | −21.5 / −5.5 / 27.8 |
| 30k | 191 / 14,257 / 96,849 | −19.6 / −5.4 / 10.8 | −22.4 / −10.0 / 2.7 |
| 33k | −13.8 / 90 / 663 | −20.5 / −0.5 / 25.4 | −23.5 / −9.7 / 3.9 |
| 36k | −14.3 / 55 / 420 | −20.4 / −7.9 / 1.8 | −22.6 / −9.7 / 6.8 |
| 42k | −15.0 / 47 / 253 | −20.3 / 2.6 / 33.8 | −22.9 / −5.6 / 15.6 |
| 48k | −14.5 / 48 / 296 | −19.8 / −0.3 / 22.9 | −23.1 / −6.7 / 9.4 |
| 54k | −16.0 / 37 / 263 | −21.1 / −6.2 / 4.4 | −23.5 / −9.8 / −2.7 |
| 63k | −16.1 / 32 / 189 | −22.6 / −10.0 / −1.9 | −23.8 / −7.3 / 9.1 |
| 69k | **−15.7 / 18 / 111** | **−22.1 / −11.2 / −2.1** | **−23.7 / −11.0 / −0.0** |

**INFERENCE:**
- **Door motion is learned from each real contact.** Step-40 error falls about 2,000× once the door first moves (30.3k), and again after the contacts at 59.7k and 67.6k. It is still far worse than the still-door cases.
- **Still-door accuracy follows coverage.** It dipped at 42k while the explorer sat in one corner, and recovered as exploration widened (best at 54–69k).
- The run's own per-refit validation numbers are **not** comparable across refits, because the validation set grows with new experience. Use this fixed test instead.
- Script: `scripts/broad_val_nd.py`.

### 5. What the agent explores and how Go selects (DATA, `scripts/belief_monitor_nd.py`, `scripts/go_targets_nd2.py`)

- **Reward:** 0.1 × rarity (boosted where predicted error is high) + 0.9 × progress. Progress is the error head's predicted drop in model error, old model to current.

| Explore moves | Where the hand is (median) | Distance to handle | Notes |
|---|---|---|---|
| 7–10k | at the height limit, 83% | — | reward points to free motion |
| 17–20k | right-back (0.33, 0.87, 0.20) | 0.51 m | nearly still, 2 mm per move |
| 27–30k | left-back (−0.35, 0.85, 0.17) | 0.58 m | |
| 33–36k | back-left corner (−0.15, 0.94, 0.16) | 0.50 m | reward about 0 (area learned) |
| 47–50k | left side (−0.38, 0.57, 0.19) | 0.63 m | sweeping, 9 mm per move |
| 54–57k | low front-left (−0.27, 0.41, 0.05) | 0.52 m | 84% of top reward at the floor limit |
| 69–72k | centre-left (−0.20, 0.61, 0.20) | 0.35 m | drifting toward the door |

- **Door events:**
  - 30.3k: the door was pushed open 0.15 m by the panel (68 moves; the hand stayed at least 0.13 m from the handle).
  - 59.7k and 67.2k: small nudges.
  - 67.6k: a push, after which the door **swung closed on its own** over about 500 moves.
  - 69.25k: the first hand approach within 10 cm of the handle (7.8 cm), which opened the door 1.7 cm.
  - Total: 161 door-moving moves (64 Go, 77 Explore, 20 prefill).
- **Door contact is not rewarded more than empty space.** At 72k, door-moving explore moves score a total of −0.08: rarity is +0.66, but progress is −0.23. Yet the broad test shows the model *is* improving on door motion.
- **Go:** about 32 candidates per trip. It picks nearby targets (median hand move 0.10–0.15 m) with a high predicted arrival probability (median 0.96). Targets are 0.5–0.6 m from the handle, and 33–100% of trips arrive depending on the cycle.
- **Evaluation:** 8/13 at 10k, 20k, 40k, 50k and 60k; 7/13 at 30k and 70k. Doing nothing scores 7.

## Conclusion

- **The belief WM fixes the long-horizon accuracy problem it was built for.** Door prediction is much better offline, it trains in the run at 0.6 min per refit, and its accuracy follows the data the agent collects.
- **The bottleneck is now the exploration incentive, not the model.** Progress-based curiosity works through empty hand space region by region, and it does not reward door contact even when the model is learning from it. Rarity, with weight 0.1, is too weak to pull toward the door, and the error head does not track door-motion improvement.
- **Limits:**
  - one seed;
  - Tabletop accuracy regressed with the cached trunk;
  - the broad test set comes from one other policy;
  - the per-refit validation set is not a fixed benchmark.
- **Open (Priam to decide):** decision 4, how the reward should use the belief. HYPOTHESIS: a term for observed change in the world, or using belief spread or disagreement as novelty, would pay for revisiting door contacts. Any such term must also be checked offline on Tabletop (Priam's rule).

## Files in this folder

`scripts/` holds the analysis and offline scripts, copied from the session scratchpad. They contain absolute WSL paths. Run them with the venv python, `PYTHONPATH=morefree_research/jax_morefree/src` and `JAX_PLATFORMS=cpu`.

- `belief_wm.py`, `belief_train.py`, `belief_eval.py`: the offline study.
- `broad_val_nd.py`: the broad fixed test.
- `fixed_val_nd.py`: a fixed test from the run's own replay.
- `belief_monitor_nd.py`: explore kinds and curiosity terms, plus where the hand is.
- `go_targets_nd2.py`: Go targets and door events.
- `door_close.py`: the 67.6k self-closing event.

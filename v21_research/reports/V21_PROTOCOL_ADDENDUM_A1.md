# Protocol v1.0 — Addendum A1: Compute Budget and M3 Screen Design

Sealed 2026-10-27 after the timing pilot (`results/pilot/timing_pilot.json`),
before any M0–M3 training. This addendum PINS design details left open in
protocol §5/§7. It does not relax any gate.

## 1. Measured basis

- Train: mean 0.0440 s/episode, p95 0.112 (M2, seed 0, fold 0, 200 discarded
  pilot episodes); eval rollout 0.046 s/ep; peak RSS ~0.33 GiB (pilot),
  ~0.5 GiB at saturated replay.
- Full sealed matrix (M0–M2 + M3 screen + M3 final) fits in ~5–11 h
  sequential worst case; the machine has 16 logical CPUs and 63 GiB RAM, so
  bounded parallelism (≤6 concurrent training processes) is permitted with
  per-run logs. No descope-ladder step is triggered.

## 2. M3 screen design (pinned)

The F3 coefficient grid is a SCREEN INSIDE the M3 arm, not a separate arm:

- Screen: 8 grid points (w_lesion ∈ {2,5} × step_cost ∈ {0.005,0.01} ×
  P_trunc ∈ {1,2}) × 1 seed (0) × 2 folds (0,1) × 3000 episodes.
- Screen selection criterion (predeclared): mean held-out-fold validation
  reward; tie-break: lower truncation rate, then smaller coefficient set
  (w_lesion=2, step_cost=0.005, P_trunc=1 preferred order documented).
- Final M3: the selected grid point × 3 seeds {0,1,2} × 5 folds × 5000
  episodes.
- Selection uses ONLY the 2 screen folds' held-out volumes; the final M3
  evaluation covers all 5 folds.

## 3. Predeclared budget

- M0/M1/M2: 3 seeds × 5 folds × 5000 episodes each (45 runs, 225k eps).
- M3 screen: 16 runs, 48k eps. M3 final: 15 runs, 75k eps.
- Total: 76 runs, 348k training episodes ≈ 4.3–10.8 h sequential equivalent.
- Hard cap: 400k episodes / 14 h wall. Exceeding the cap triggers the
  §7 descope ladder in order (a), (b), (c), documented in RUN_LOG.

## 4. Evaluation plan (pinned)

Per run: greedy masked evaluation on the held-out fold's labeled volumes
(16–17 per fold), 3 restarts/volume via the V2-style seeded schedule
(val_seed=0), full traces. Baselines per protocol §6 computed per fold on
the same held-out volumes with the fold's probe. Headline metrics are
pooled out-of-fold (OOF) across the 5 folds (83 labeled volumes), reported
per seed and as 3-seed mean±SD, per protocol §8 gates.

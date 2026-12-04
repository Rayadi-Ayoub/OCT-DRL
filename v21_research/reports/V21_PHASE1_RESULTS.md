# V2.1 Phase 1 — Results Report

Date: 2026-10-27. Workspace: `v21_research\`. Protocol: sealed
`reports/V21_PHASE01_PROTOCOL.md` v1.0 + addendum A1. All numbers below are
**development estimates** from patient-grouped 5-fold CV (pooled
out-of-fold, 83 labeled volumes, volume-level units; fold-specific probes —
the frozen probe was contaminated for CV and never used). They are NOT
comparable to the frozen V2 TEST numbers and NOT a confirmatory evaluation.

Campaign: 76/76 runs completed, 0 failed, 348,000 training episodes,
5.47 h wall (driver log `results/campaign_driver.log`; per-run manifests in
`results/runs/`). Evaluation: `results/eval/` (aggregate:
`aggregate/aggregate_oof.json`). Tests: 77/77 green throughout.

## 1. Arms (sealed design)

- **M0** = V2 semantics (absolute jumps, reversal-only advisory masking,
  legacy penalties) on fold probes — reference arm
- **M1** = fractional actions {±1/16, ±1/64, ±1, SELECT, STOP} only
- **M2** = M1 + full validity masking (enforced) + selection-state
  (H_sel, a_sel)
- **M3** = M2 + reward screen (selected point: w_lesion=5, step_cost=0.01,
  P_trunc=1 — by the predeclared screen rule on folds {0,1}, seed 0)

## 2. Diagnostic results (pooled OOF, n=83, volume-level)

| Arm | Accuracy (3-seed mean±SD) | Balanced acc | AUC | AMD recall | DME recall |
|---|---|---|---|---|---|
| M0 | 0.924 ± 0.007 | 0.922 | 0.964 | 0.932 | 0.912 |
| M1 | 0.920 ± 0.030 | 0.915 | 0.943 | 0.939 | 0.892 |
| M2 | 0.924 ± 0.018 | 0.923 | 0.948 | 0.925 | 0.922 |
| M3 | 0.920 ± 0.018 | 0.915 | 0.948 | 0.939 | 0.892 |

Baselines (same folds/probes): Central-1 = 0.904 (Wilson [0.821, 0.950]);
dense reference = 0.867; Uniform-K: K1 0.904 / K2 0.747 / K4 0.807 /
K8 0.867; Random-K: K1 0.630 / K2 0.699 / K4 0.771 / K8 0.825;
matched-K random vs M0 ≈ 0.71, vs M2 ≈ 0.84;
**greedy-evidence-K = 0.976–1.000** (per seed).

All DRL arms pass diagnostic-validity gate G3 (above the dense reference;
DME recall within floor). All four beat Central-1 on accuracy by ~2 points
(within CI overlap — not a strong claim).

**Greedy-evidence-K finding:** the selector that ranks ALL scans by the
probe's per-scan evidence signal and takes the DRL arm's per-volume K
reaches near-perfect accuracy (0.976–1.000). Independent review verified
that this signal is computed with the **ground-truth label** (the same
true-class logp the training reward uses) and with access to every scan —
it is therefore a **label-aware oracle reference, not a deployable
competitor** (`src/eval_v21.py:880,1047`). Its correct interpretation: the
reward's target signal is strong and learnable; it is NOT evidence that a
deployable non-RL method beats the RL policy. The honest deployable
contrasts remain Central-1/Uniform-K/Random-K at matched budgets.

## 3. Behavioral results

| Arm | STOP rate | Truncation (3-seed mean) | Premature STOP | dup SELECT | invalid STOP | InspectionRatio | SelectionRatio |
|---|---|---|---|---|---|---|---|
| M0 | 0.66–0.80 | 0.279 | 0.036–0.060 | ~4500–4900 | ~500–1350 | 0.045 | 0.007 |
| M1 | 0.73–0.79 | 0.247 | 0.036–0.090 | ~4650–5230 | ~400–830 | 0.047 | 0.008 |
| M2 | 0.20–0.43 | **0.665** | 0.008–0.024 | **0** | **0** | 0.059 | 0.045 |
| M3 | 0.16–0.36 | **0.731** | 0.000–0.024 | **0** | **0** | 0.061 | 0.044 |

- H2 CONFIRMED (structure): masking + selection state eliminated all
  duplicate SELECTs and invalid STOPs (0 executed in every M2/M3 run) with
  diagnostic performance unchanged (M2 ≈ M0 accuracy).
- H1 CONFIRMED (structure): fractional actions reproduce the V2 jump set at
  N=512 (unit test) and M1 ≈ M0 behaviorally/diagnostically at V2 depths;
  clamped-jump degeneracy cannot occur (zero-rounding moves are masked).
  Depth *transfer* to short volumes is NOT evaluated in Phase 1 (Huang
  depths are 305–512 only) — that claim remains open for an external arm.
- H3 REJECTED: the reward screen did NOT control truncation; M2/M3 truncate
  far more than M0/M1 (0.67/0.73 vs 0.25–0.28). Gate G4 (truncation ≤ 0.25)
  FAILS for M2 and M3. Mechanism (hypothesis, marked as such): with
  duplicate SELECTs masked out and per-scan clinical evidence ~+0.7 per
  unique selection, the policy is incentivized to keep acquiring unique
  scans until the 64-step budget expires; the terminal −κ·k and step costs
  are too weak to make STOP attractive once evidence accumulates.

## 4. Lesion coverage (paired vs matched-K random, volume-level)

| Arm | Coverage | Matched-K random | Paired diff | 95% CI (clustered bootstrap) |
|---|---|---|---|---|
| M0 | 0.016–0.020 | 0.007–0.009 | ≈ +0.010 | excludes 0 |
| M1 | 0.018–0.019 | 0.008–0.009 | ≈ +0.010 | excludes 0 |
| M2 | 0.156–0.174 | 0.044–0.046 | **≈ +0.11 to +0.13** | excludes 0 |
| M3 | 0.151–0.156 | 0.044–0.045 | **≈ +0.11** | excludes 0 |

M2/M3's coverage advantage over budget-matched random is ~10× the V2-era
margin. Part of the absolute coverage comes from larger selection sets
(SelectionRatio 0.045 vs 0.007 — ~23 vs ~4 scans of 512); the matched-K
random controls for K, so the *advantage* reflects selection quality, not
budget. Note the acquisition-cost trade: M2/M3 select ~6× more scans than
M0/M1.

## 5. Gate outcomes (sealed §8, not relaxed)

| Gate | M0 | M1 | M2 | M3 |
|---|---|---|---|---|
| G1 correctness | PASS | PASS | PASS | PASS |
| G2 structure | PASS | PASS | PASS | PASS |
| G3 diagnostic validity | PASS | PASS | PASS | PASS |
| G4 behavior (trunc ≤ 0.25, premature ≤ 0.10) | FAIL (0.280) | PASS (0.247) | **FAIL (0.665)** | **FAIL (0.731)** |
| G5 value (coverage > matched-K + Central-1 axis) | weak PASS | weak PASS | **strong PASS** | **strong PASS** |

Per the lexicographic rule, **only M1 passes all five gates** (G4 barely:
0.2467 ≤ 0.25). M0 fails G4 marginally (0.2796); M2/M3 pass G5 decisively
but fail G4. Additionally, the sealed M3 screen rule (validation-reward
first) selected the grid point with the worst truncation — rule-compliant,
foreseeable in hindsight, and recorded as a Phase-2 protocol lesson
(reward-only screen criteria are blind to behavioral gates). This is a
mixed, reportable outcome — not a failure of the experiment.

## 6. Findings vs hypotheses

- **Findings (evidence-backed)**: masking+state eliminates action waste
  losslessly (H2); fractional actions are behaviorally equivalent at V2
  depths (H1 structural part); masking unlocks a large real coverage
  advantage; the reward's target signal is strong enough that a label-aware
  greedy oracle nearly saturates the task (greedy-evidence-K 0.976–1.000 —
  oracle reference, not deployable); masking shifts the failure mode from
  wasted actions to over-acquisition (truncation), exposing that the
  terminal/stop economics — not action validity — are the binding
  constraint on stopping behavior.
- **Hypotheses (untested here)**: depth transfer to short external volumes;
  encoder-side domain-shift mitigation; whether a rebalanced terminal
  reward (larger κ, evidence-saturation) can recover STOP behavior while
  keeping the coverage gain.
- **Rejected**: H3 as screened (the 8-point grid did not find a
  truncation-controlling configuration).

## 7. What improved vs what worsened (vs M0 reference)

- Improved: duplicate/invalid waste → 0; lesion coverage advantage ×10;
  premature STOP ↓ (0.008–0.024); diagnostic parity preserved.
- Unchanged: accuracy/AUC (all arms within noise of each other).
- Worsened: truncation (0.25→0.67+), selections per volume (~4→~23).

## 8. Limitations

All numbers are CV development estimates with fold-specific probes (stronger
than the frozen V2 probe on DME — a probe-quality difference, not a policy
difference); ~8 unidentifiable fellow-eye pairs remain a binding disclosure;
effective n = 69 patients; seed variance documented, not eliminated; the
coverage metric rewards PED/IRF only. No external, test-set, or NEH claims
are made in this phase.

## 9. Reproduction

```
cd v21_research
PYTHONPATH=. <python> scripts/train_campaign.py --jobs 6     # full campaign (resumable)
PYTHONPATH=. <python> scripts/evaluate_v21.py --runs results/runs --out results/eval
PYTHONPATH=. <python> -m pytest tests -v
```
Python: `C:\Users\you\Desktop\Drlkimi\tools\tools\python.exe`. Run log:
`results/RUN_LOG.md`. Campaign driver log: `results/campaign_driver.log`.

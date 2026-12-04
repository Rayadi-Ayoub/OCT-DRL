# V2.1 Final Model Specification — SEALED before final fitting

Sealed: 2026-10-27, after the M4 screen failure and BEFORE the final fit.
Protocol chain: v21_research `V21_PHASE01_PROTOCOL.md` v1.0 + addendum A1;
v21_finalization `V21_FINALIZATION_PREREGISTRATION.md` (M4). This document
fixes the final model definition, fitting procedure, and reporting rules.

## 1. Selected model

**V2.1-final = M1 configuration**: fractional depth-relative action space
{±1/16, ±1/64, ±1 scan, SELECT, STOP}, V2 reversal-advisory masking, R12
reward coefficients, Dueling Double DQN (γ=0.99, max_steps=64, all
hyperparameters frozen from V2).

Justification (gate-verified, independent review): M1 is the ONLY Phase-1
arm passing all five sealed gates G1–G5 (G4 truncation 0.2467 ≤ 0.25).
M2/M3's masking benefits do not transfer to a compliant STOP behavior
(G4 fail), and the bounded M4 repair attempt screen-failed on all three
pre-registered κ points. M1's known limitations (duplicate-SELECT waste
~87% of SELECT actions; thin coverage advantage +0.010) are disclosed, not
hidden.

## 2. Fitting procedure (eligible development data only)

- Data: the 160-volume development pool (V2 train+val pooled), case-key
  grouped; never the V2 TEST split; never NEH for fitting.
- Probe: encoder-tail + classifier refit on ALL 160 pool volumes using the
  frozen V2 training procedure (same as fold probes; deterministic seed);
  internal selection by a deterministic key-grouped internal split as in
  the fold-probe procedure. Embeddings re-extracted with this encoder.
- Policy: M1 trained on all 160 pool volumes, 3 seeds {0,1,2}, 5000
  episodes, checkpoint = best-validation-reward rule per the sealed
  protocol (validation = the deterministic internal schedule on the pool;
  identical rule as Phase 1, pool-wide).
- Freeze: all weights, preprocessing, decision rules, and the evaluation
  protocol frozen at fit completion; artifacts hash-pinned (SHA-256) and
  listed in the final report.

## 3. What the reported result IS and IS NOT

- The reported V2.1 performance is the **pooled out-of-fold grouped-CV
  estimate from Phase 1: accuracy 0.920 ± 0.030 (3-seed mean±SD; 83 labeled
  volumes, volume-level)** — a development estimate over three predefined
  seeds, not a single-model score and not an ensemble.
- The full-pool refit produces the deployable artifact set (3 seeds);
  its self-evaluation on training data is NOT a performance estimate and
  is never reported as one.
- **V2.1 independent final test accuracy: not yet measured.** No accessible
  independent AMD-vs-DME volumetric classification cohort exists
  (`V21_EXTERNAL_COHORT_FEASIBILITY.md`): RETOUCH has no DME; Duke iAMD has
  no DME; OCTDL is 2D; NEH is development-informed. A confirmatory endpoint
  requires a prospectively sealed, untouched, volumetric AMD-vs-DME cohort
  (≥100 volumes, non-training site/vendor) via new acquisition or a
  clinical-partner DUA.
- A NEH **development-aware** evaluation of the frozen final model
  (native-depth arm; the fractional actions need no resampling) may be run
  as an exploratory supplement, labeled exactly as such. It is not a
  confirmatory claim and no gate depends on it.

## 4. Immutable boundaries

V2 TEST and §14A remain closed. Frozen V2 conclusions unchanged. No gate
relaxed anywhere. No seed selection by any evaluation outcome: all three
seeds are reported; the headline is the predeclared 3-seed mean±SD.

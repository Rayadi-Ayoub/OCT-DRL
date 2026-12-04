# V2.1 Final Research Package — Deep Reinforcement Learning for Adaptive OCT Scan Analysis

Date: 2026-10-29. Workspace chain: frozen V2 (`workspace\workspace\oct-drl` @
`c752731`, untouched) → NEH external validation (`neh_external_validation\`,
untouched) → V2.1 planning (`v21_planning\`, untouched) → V2.1 Phase 1
(`v21_research\` @ `a046f81`, untouched) → **finalization**
(`v21_finalization\`). Independent review: `reports/V21_FINALIZATION_REVIEW.md`
(verdict: APPROVE-WITH-CORRECTIONS; corrections C1–C4 applied to this
document, see the erratum below).

**Erratum (review C1/C2):** the sealed pre-registration and final-model spec
carry "2026-10-27" dates; all finalization commits are actually 2026-10-29
(seal-before-run ordering verified by UTC timestamps). Final-run manifests
say validation over "ALL 160 pool volumes"; the env filters to the 83
labeled volumes (val_history n=83) — the manifest wording overstates
coverage; the actual validation set is the 83 labeled pool volumes.

**Research Prototype — Not for Clinical Diagnostic Use.**

---

## 1. The selected final model and its justification

**V2.1-final = the M1 configuration**: fractional depth-relative action space
{±1/16, ±1/64, ±1 scan, SELECT, STOP} (V2's absolute jumps are exactly the
N=512 special case), V2 reversal-advisory masking, R12 reward, Dueling
Double DQN (γ=0.99, max_steps=64, all V2 hyperparameters frozen).

Selection was rule-driven, not result-picking:
- M1 was the only Phase-1 arm passing all five sealed gates (M0 failed G4 at
  0.280 truncation; M2/M3 failed G4 at 0.665/0.731).
- The pre-registered M4 repair attempt (κ ∈ {0.1, 0.3, 1.0} terminal-cost
  screen) **screen-failed** — all points truncated 0.69–1.00 on the screen
  folds — indicating that the terminal −κ·k term alone cannot counteract
  per-scan evidence incentives at these magnitudes (screen-level evidence:
  seed 0, folds {0,1}). The sealed fallback (M1) activated automatically.

## 2. Reproduction and identifiers

- Final probe: `data/probes/final/classifier.pt`, MD5
  `6296d3bdfc35c3c29cef73905675a441` (internal-val acc 0.950 — a selection
  metric on development data, not a performance estimate).
- Final policy checkpoints: `results/final_model/seed{0,1,2}/` (best-val
  rule, 5000 eps, pool-wide). All 345 final artifacts SHA-256-pinned in
  `reports/FINAL_ARTIFACT_HASHES.md` (machine-readable:
  `results/final_artifact_hashes.json`).
- Reproduce: `v21_finalization/results/RUN_LOG.md` lists every command;
  core sequence: `src/probes/fold_probe.py --full-pool` →
  `scripts/train_final.py` (seeds 0,1,2) → `scripts/eval_neh_final.py`.
- Tests: 78/78 green (`python -m pytest tests -v`).

## 3. Results — with exact epistemic status

**(a) V2 (frozen, historical, unchanged):** TEST n=21: accuracy
**0.825 ± 0.137** (14/19/19 of 21 across three seeds), AUC 0.856 ± 0.076,
InspectionRatio 0.041, 3.72 selections/volume, premature STOP 6.3%. This is
the sealed in-domain evidence.

**(b) V2.1 (development, grouped 5-fold CV, 83 labeled volumes, fold-specific
probes):** accuracy **0.920 ± 0.030** (M1, 3-seed mean±SD), DME recall
0.892, AMD recall 0.939, truncation 0.247, InspectionRatio 0.047. These are
**development estimates** — patient-grouped CV on the development pool,
never a fresh test.

**(c) V2.1 independent final test accuracy: NOT YET MEASURED.** No
accessible independent volumetric AMD-vs-DME classification cohort exists
(verified: RETOUCH has no DME and unreleased disease labels; Duke iAMD has
no DME; OCTDL is 2D-only; OLIVES has no AMD). A confirmatory endpoint
requires a prospectively sealed, untouched ≥100-volume cohort from a
non-training site/vendor (new acquisition or clinical-partner DUA).

**(d) V2.1 NEH evaluation (development-aware, exploratory, NOT
confirmatory):** native-depth execution, final encoder re-encoding, 3 seeds
× 3 restarts: accuracy **0.765 ± 0.010** (per-seed 0.755/0.776/0.765;
Wilson CIs in the eval report), AUC 0.883, DME recall 0.940, AMD recall
0.583; DRL beats matched-K random in every seed (+0.16 to +0.21);
Central-1 0.745; truncation 0.162 ± 0.106; clamped-jump share reduced to a
low residual (3.3% of movement steps, mostly boundary no-ops — low but not
exactly zero). OOD Normal volumes:
near-maximum entropy — sane uncertainty behavior on an unsupported class.
Same-cohort context (development-informed on both sides): frozen V2 native
0.602 ± 0.020 / resampled 0.680 ± 0.048 → the V2.1 fractional actions
removed the native-depth collapse.

## 4. Baselines (V2.1 CV, development)

Central-1 0.904; dense reference 0.867; Uniform-K 0.747–0.904; Random-K
0.630–0.825; matched-K random ≈ 0.71–0.84 (arm-dependent); the label-aware
greedy-evidence oracle 0.976–1.000 (non-deployable reference showing the
reward signal is strong). M1 (0.920) exceeds all deployable baselines on
accuracy within overlapping CIs.

## 5. Demonstrated findings vs limitations vs hypotheses

**Demonstrated (verified, independently reviewed):**
- Fractional actions preserve V2 behavior at N=512 (unit-tested identity)
  and eliminate clamped-jump degeneracy on 17–73-scan volumes.
- Masking + selection state (M2) eliminates duplicate/invalid actions
  losslessly and raises matched-budget lesion coverage ~10× — but shifts
  the failure mode to over-acquisition (truncation 0.67–0.73, gate fail).
- κ-only STOP repair fails at 33× the default coefficient (M4 negative
  result) — meaningful stopping requires a structural reward change.
- V2.1-final transfers to a compound-shift external dataset at 0.765 native
  (development-aware), above its V2 predecessor on the same cohort.

**Limitations (binding):**
- V2.1's headline number is a CV development estimate; effective n = 69
  patients; ~8 unidentifiable fellow-eye pairs; no independent test exists.
- M1's G4 compliance is razor-thin: pooled truncation 0.2467 vs the 0.25
  gate, with per-seed values up to 0.272 (and 0.272 on NEH seed 1) — the
  margin is within noise and must be reported as such.
- M1 retains duplicate-SELECT waste (legacy penalized branch) and a thin
  coverage margin; its NEH AMD recall (0.58) is weak.
- NEH numbers are development-aware on both the V2 and V2.1 sides.

**Hypotheses (untested):** evidence-saturation/diminishing-returns terminal
rewards as the structural STOP fix; encoder augmentation for domain shift;
segmentation-guided front-ends.

## 6. What to present in the thesis

- Present **V2 as the sealed primary system** (frozen TEST evidence, full
  governance chain) and **V2.1 as the completed second iteration**
  (CV-verified design correction + development-aware external evidence).
- Report exactly: V2 TEST 0.825 ± 0.137 (n=21); V2.1 CV 0.920 ± 0.030
  (development, n=83 volumes); V2.1 NEH 0.765 ± 0.010 (development-aware);
  **V2.1 independent test: not yet measured** — write it exactly so.
- Claimable contributions: adaptive sequential OCT navigation with learned
  SELECT/STOP; the fractional depth-invariant action design; the
  governance/pre-registration methodology itself; the negative results
  (M3 screen lesson, M4 κ-failure) as scientific findings.

## 7. Completed vs blocked

**Completed:** frozen V2 with one-time TEST; NEH external validation
(corrected); V2.1 Phase 1 (4 arms × 3 seeds × 5 folds, reviewed); M4
bounded experiment (negative, sealed rules); final M1 model fitted, frozen,
hash-pinned; finalization independently reviewed.

**Blocked, with the exact remaining action:** a confirmatory V2.1 external
claim requires acquiring a new independent volumetric AMD/DME cohort
(≥100 volumes, non-training site/vendor) under a prospectively sealed
protocol. Everything else the project set out to do is done.

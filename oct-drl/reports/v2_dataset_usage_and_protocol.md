# V2 (Patient-Clean) — Dataset Usage and Evaluation Protocol (Definitive)

**Status: FINAL, packaging phase of the frozen V2 build.** This document is
the definitive record of *which data each stage of the V2 pipeline consumed*
and *under what protocol the frozen results were produced*. It only re-quotes
frozen artifacts; nothing was recomputed and no existing file was modified.
Primary verification source: the completed code-path audit
`experiments/v2_patient_clean/analysis/unlabeled_audit/audit_verification.json`
(`all_pass: true`), corroborated by `reports/v2_provenance.md`,
`reports/v2_methodology.md`, `reports/v2_final_test_protocol.md`, and
`data/splits/v2/TEST_ACCESS_LOG.md`.

---

## 1. Dataset block

Source release: AMD/DME 3D OCT dataset (Huang et al., *Scientific Data*;
figshare DOI 10.6084/m9.figshare.30582035), verified 1:1 against
`data/processed/*.npz` (`reports/v2_provenance.md` §1).

| Quantity | Value | Source |
|---|---|---|
| Total released volumes | **192** | `v2_provenance.md` §1 (296 tifs; 192 volume tifs, 104 masks) |
| Lesion-annotated ("labeled") volumes | **104** (62 AMD + 42 DME, each with one `_mask.tif`) | `v2_provenance.md` §1 |
| Diagnosis-known but mask-less ("unlabeled") volumes | **88** (disease known from name grammar; all-zero mask and burden — never lesion-negative) | `audit_verification.json:unlabeled_npz_spotcheck` |
| Missing vs publication cohort | **32 volumes (224 − 192), all unlabeled** — 16 AMD-unlabeled + 16 DME-unlabeled; the labeled cohort is complete at volume, eye, and patient level | `v2_provenance.md` §5 |
| Case keys (= eyes: disease + 2-digit case number; Picture IDs are same-eye repeat scans) | **135** (73 AMD + 62 DME) | `v2_provenance.md` §2, §4 |
| True patients behind the 135 keys | **≈ 120 (bounded 119–125)** — ~16 fellow-eye pairs exist in the source dataset and are unidentifiable from the release; expected **~8.3 pairs (~6.6 in the labeled pools) straddle V2 splits** | `v2_provenance.md` §4, §6 |

**Grouping disclosure (binding):** the V2 split is built with the case key
(one eye) as the atomic unit — zero volume, zero case-key/eye overlap across
splits by construction; all same-eye repeat scans are co-split. It is
**case/eye-level clean, not strictly patient-level clean** (≈ 120 true
patients; an expected ~8 unidentifiable fellow-eye pairs straddle the
splits). Every downstream claim and every confidence interval inherits this
caveat (`reports/v2_provenance.md` §6; `reports/v2_final_test_protocol.md`
§4, §9-4).

### Per-split composition

From `audit_verification.json:checks.split_counts` (pandas read of
`data/splits/v2/{train,val,test}.csv`; identity columns only):

| Split | Total volumes | Labeled (lesion-annotated) | Unlabeled (diagnosis-known, mask-less) |
|---|---|---|---|
| train | **130** | **65** | **65** |
| val | **30** | **18** (11 AMD / 7 DME) | **12** |
| test | **32** | **21** (13 AMD / 8 DME) | **11** |
| **total** | **192** | **104** | **88** |

Zero patient/eye/volume overlap at the case-key level, per the grouping
disclosure above. The 21 labeled TEST volumes span 19 case keys
(`results/v2_final/test_diagnostics.json:cohort`).

### TEST seal and access record

The V2 TEST split was created sealed on 2026-10-24 and unsealed **exactly
once**: `data/splits/v2/TEST_ACCESS_LOG.md`, entry 1,
**2026-10-25T14:31:21Z** — one-time owner-approved unseal for the frozen
final evaluation (git HEAD `c80cbe7`; checkpoint SHA-256 ×3 and probe MD5
verified before evaluation). No other entries exist. The decision freeze of
`reports/v2_final_test_protocol.md` §7 is in force: no threshold,
coefficient, checkpoint, or split changes after the unseal, regardless of
outcome.

---

## 2. Stage-by-stage data-usage table

Every row below is taken from the completed, passing audit
(`audit_verification.json`, `all_pass: true`); code references were
spot-checked against the current tree during packaging.

| # | Pipeline stage | Volumes used | Which rows | Code reference (from audit) |
|---|---|---|---|---|
| 1 | Encoder pretraining + classifier training | **130** (train, all) + 30 val monitored | All train rows — 65 labeled + 65 unlabeled | `experiments/v2_patient_clean/train_v2_classifier.py:139-140` (`OCTVolumeDataset` without `labeled_only`; default `False` at `src/datasets/oct_dataset.py:19,22-23`); mirror `src/training/train_classifier.py:96-99`; log header "train volumes=130 val volumes=30" |
| 2 | Classifier checkpoint selection (best val epoch) | **30** (val, all) | All val rows — selection over 18 labeled + 12 unlabeled; denominator proof: val_acc 0.533 = 16/30 and 0.667 = 20/30 | sidecar `best_val_acc` = 0.667 over all 30 val rows (`audit_verification.json:classifier_training.val_acc_denominator_check`) |
| 3 | Embedding generation | **104** (labeled only: 65 train + 18 val + 21 test) | Labeled rows only, all three splits | `experiments/v2_patient_clean/extract_v2_embeddings.py:68-69` (`labeled_only=True`); sidecar counts 65/18/21, total 104, matches the labeled set exactly |
| 4 | RL training episodes | **65** (labeled train) | Labeled train only — unlabeled volumes are never episodes | `src/env/oct_navigation_env_v2.py:189` `self.df = df[df.labeled]...`; `experiments/v2_patient_clean/train_rl_v2.py:663` |
| 5 | Clinical reward channel | **65** (same episodes) | Needs diagnosis only (computable for unlabeled in principle, but only ever computed inside the 65-volume labeled-train env) | `src/env/oct_navigation_env_v2.py:472-473` |
| 6 | Lesion reward channel | **65** (same episodes) | Needs mask burden from `.emb.pt`/npz; `B_v = 0 → r_lesion = 0` — not computable for unlabeled | `src/env/oct_navigation_env_v2.py:478-485` |
| 7 | RL validation / gates (screening, finalists, ablation) | **18** (labeled val) | Labeled val only (env filter applies) | `experiments/v2_patient_clean/train_rl_v2.py:406-423` (`validate_agent_v2` on val.csv; comment line 420) |
| 8 | Attention-MIL (validation-state competitor) | **65** bags train / 18 val report-only | Labeled only | `experiments/v2_patient_clean/attention_mil_v2.py:135` (`df[labeled]==True`) |
| 9 | Final diagnostic TEST | **21** (labeled test) | Labeled test only, asserted | `experiments/v2_patient_clean/eval_final_test_v2.py:213-215` (`df[df.labeled]`, `assert len == 21`, 13 AMD / 8 DME); env assert `len == 21` at `:262` |
| 10 | Lesion-coverage evaluation | **Labeled-only** (18 val / 21 test) | Burden comes from stored `embeddings_v2/*.emb.pt`; undefined for mask-less volumes, never fabricated | `experiments/v2_patient_clean/eval_baselines_v2.py:160-171`; `eval_final_test_v2.py:462,597` |

**Rules this table establishes:**

- The **88 unlabeled volumes** feed exactly two stages: encoder/classifier
  training (stage 1) and classifier checkpoint selection (stage 2). They are
  never RL episodes, never reward inputs, never diagnostic or coverage
  evaluation rows.
- The **21 labeled TEST volumes** were touched exactly once, at the single
  logged unseal, by the frozen evaluator only (stage 9–10).
- Unlabeled TEST volumes (11) were eligible at most for navigation-level
  evaluation, never coverage or diagnostic metrics (Reward V3 §5-R4 carried
  to TEST; `reports/v2_final_test_protocol.md` §4).

---

## 3. Evaluation-protocol summary (what was frozen, and in what order)

Full details in `reports/v2_methodology.md` §g–§h and
`reports/v2_reward_design.md`; summary of the frozen chain:

1. **Screening:** exactly 11 reward configurations (R0_ref + OFAT neighbors
   + one spam stress test; frozen matrix `v2_reward_design.md` §3.1), 2000
   episodes, seed 0, lexicographic gates G0/G1/G2/G3 — no scalar score
   (`results/v2_patient_clean/analysis/screening_gates.json`).
2. **Full-budget check:** R6/R7/R9 at 5000 episodes, seed 0
   (`full_budget_gates.json`).
3. **Amendment round:** R11/R12 (w_lesion 5.0, P_trunc 2.0; γ 1.0 vs 0.99),
   2000 episodes, seed 0 (`amendment_round_gates.json`).
4. **Ratified Amendment A2 — ceiling-relative gates** (`v2_reward_design.md`
   §8): the original G0 anchors were provably unattainable under the clean
   probe (the dense pooled ceiling itself is 12/18 on val with DME recall
   3/7 majority-vote), so the gates were recalibrated ceiling-relative —
   val accuracy ≥ **11/18**, DME recall ≥ **3/7**, other sub-gates
   unchanged. A2 also confirmed **P_trunc = 2.0** (the only pre-registered
   candidate producing majority-STOP behavior) and set the γ-selection rule.
5. **Finalists → R12 selection:** R12, R11, R6 at 5000 episodes × seeds
   {0, 1, 2} (`finalist_gates.json`). **R12 selected; γ = 0.99** by the
   amendment-4 rule — R12 beat R11 on the G2 lexicographic key on all 3
   seeds (≥2/3 seed-stability satisfied;
   `finalist_gates.json:gamma_selection`).
6. **DQN-family ablation (Exp-V2-A)** at frozen R12 coefficients
   (`dqn_family_gates.json`): dueling+double (the incumbent) tops the G2
   mean order; removing the dueling head raised the truncation rate by
   **+0.265 ± 0.028, same sign on all three seeds** — reported as an effect
   size, no significance claim (n = 3 seed convention).
7. **Frozen one-time TEST:** three equal R12 replicates (seeds {0, 1, 2},
   SHA-256-pinned checkpoints, hash-pinned probe MD5
   `9fd5392341f14204cb4a7b10e7047af9`) evaluated once at the single
   unseal 2026-10-25T14:31:21Z under `reports/v2_final_test_protocol.md`.
   All three seeds are reported regardless of outcome; a mixed result
   stands as the final result (§7 decision freeze).

### Statistical discipline

- **Uncertainty:** case-key-clustered bootstrap, **10000 draws, seed 44**,
  95% percentile, resampling unit = case key (eye) — never volume, restart,
  or seed×volume. Descriptive only: no CI creates a pass/fail gate,
  equivalence margin, or significance threshold.
- **Power honesty (Wilson):** n = 21 labeled TEST → Wilson 95% half-widths
  ≈ **±13–20pp**; all TEST diagnostic statements are interval statements,
  no point-estimate claims.
- **Three seeds are equals:** no seed is selected or dropped post-hoc; a
  seed is a training replicate, never a biological sample.
- **No diagnostic-superiority claims** over any baseline or the dense
  ceiling; **no clinical-utility or deployability claims**;
  `ORACLE_burden_topk` rows are **NEVER-DEPLOYABLE** (ground-truth burden
  ranking, evaluation-only upper bound); **Attention-MIL TEST = null**
  (frozen weights never persisted — `attention_mil_v2.py` contains no
  `torch.save`, verified `grep -c` = 0 at packaging; a pipeline lesson,
  stated openly, not hidden).
- **Split labeling:** wherever validation and test numbers are compared,
  the split is stated explicitly (val n = 18 labeled; test n = 21 labeled).

---

*Sources: `experiments/v2_patient_clean/analysis/unlabeled_audit/audit_verification.json`;
`reports/v2_provenance.md`; `reports/v2_methodology.md`;
`reports/v2_final_test_protocol.md`; `reports/v2_reward_design.md`;
`data/splits/v2/TEST_ACCESS_LOG.md`; `results/v2_final/test_diagnostics.json`.
All numbers spot-verified against these artifacts during packaging; no TEST
split file was read for this document.*

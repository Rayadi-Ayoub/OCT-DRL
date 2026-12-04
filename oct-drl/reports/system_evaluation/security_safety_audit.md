# System Evaluation §3 — Security & Safety Audit (Parts A–G)

**Status: audit complete; overall verdict FAIL (driven by Part A patient-level
split overlap). This report changes no artifact, no methodology, and no source
code.**

This report documents the security and safety audit of the frozen research
project *Deep Reinforcement Learning for Adaptive OCT Scan Analysis*, covering
tasking section 3, parts A–G. It is written from three machine-generated
artifacts under `results/system_evaluation/` and quotes only numbers that
appear in them:

| Artifact | Producer | Scope |
|---|---|---|
| `security_safety_audit.json` | `experiments/system_evaluation/security_safety_audit.py` (2026-10-24) | Parts A (data leakage), B (ground-truth leakage), C (train/val/test isolation), G (privacy/deployment) |
| `failure_analysis.json` | `experiments/system_evaluation/failure_analysis.py` | Part D (failure-mode frequencies) |
| `confidence_calibration.json` | `experiments/system_evaluation/failure_analysis.py` | Part E (confidence / calibration) |

**Overall audit verdict: FAIL** (`security_safety_audit.json → .overall`).
The FAIL is driven exclusively by Part A: the dataset is split at **eye level,
not patient level**, and 13 case_ids appear in more than one split. Parts B
and C PASS; Parts D and E are descriptive analyses with no pass/fail gate;
Part G passes its checks with two documentation FINDINGS. None of this is
softened below.

## 1. Hardware and measurement protocol

### 1.1 Host

From `security_safety_audit.json → .hardware` (identical block in
`failure_analysis.json` / `confidence_calibration.json → .metadata.hardware`):

| Item | Value |
|---|---|
| CPU | AMD64 Family 25 Model 97 Stepping 2 (AMD Ryzen 7 7700), 8 physical / 16 logical cores |
| RAM | 63.12 GB |
| GPU | none (CUDA not available) |
| OS | Windows 2022Server (10.0.20348) |
| Python | 3.12.10 |
| PyTorch | 2.14.1+cpu (8 torch threads) |
| Measurement device | cpu |

All runtime-sensitive statements in this system-evaluation section are valid
only for this host; this audit itself contains no latency measurement loops.

### 1.2 Protocol

- **Cohort (Parts B runtime check, D, E):** the 18 labeled validation volumes
  (`common.load_labeled_val_volumes()` from `data/splits/val.csv`; 12 AMD,
  6 DME: AMD0803, AMD1501, AMD2101, AMD2102, AMD2402, AMD2701, AMD2902,
  AMD3202, AMD3302, AMD3303, AMD3602, AMD3702, DME0601, DME0702, DME1001,
  DME1401, DME2501, DME3201). The final TEST split is **closed** and was not
  touched by Parts D/E; Part A's ID-column read of `test.csv` was explicitly
  authorized and computed no test metric (§2.4).
- **Seeds:** the three frozen C4 replicates, treated strictly as equals —
  C4-S1 (`agent_ep3000.pt`, SHA-256 `7dd9c569…5b7609`), C4-S2
  (`agent_ep4500.pt`, SHA-256 `cdd78445…c28d00`), C4-S3 (`agent_ep4000.pt`,
  SHA-256 `b4bc1724…0479ef`)
  (`failure_analysis.json → .metadata.models`). No best-seed selection is made
  or implied (`.metadata.seed_policy`).
- **Trace bases:** 54 validation traces per seed (3 restarts × 18 volumes;
  162 pooled), plus 54 frozen §14A controlled-start trajectories per seed for
  the trajectory-level modes (`.metadata.models`,
  `.metadata.adaptivity_14a_artifacts`). Terminal probabilities are the values
  stored in the frozen traces by `src/training/validation.py._terminal_probs`;
  no recomputation was performed (`.metadata.terminal_probs_source`).
- **Determinism:** the audit's env resets are seeded (`reset_seed = 0`);
  Parts D/E are deterministic aggregations of frozen traces with no randomness
  anywhere (`confidence_calibration.json → .metadata.rng_note`). The audit
  CLI block records `warmup = 10` / `runs = 50`, which the artifact itself
  marks as *"inapplicable to this audit (no latency measurement loops)"*
  (`security_safety_audit.json → .cli.note`); the 10-warm-up / 50-measured-run
  regime applies to the sibling latency protocol, not to this audit.
- **Thresholds:** all descriptive thresholds (low-confidence max-prob 0.6,
  premature-STOP min selections 2, very-low coverage 0.1, 10 calibration bins)
  are a-priori conventions fixed by the tasking; none were tuned
  (`confidence_calibration.json → .metadata.descriptive_thresholds`).

## 2. Part A — Data leakage: **FAIL**

### 2.1 Checks and verdicts

From `security_safety_audit.json → .parts.A.checks` (split row counts
train 124 / val 29 / test 39 from `.parts.A.row_counts`):

| # | Check | Verdict | Key evidence |
|---|---|---|---|
| 1 | `case_id_disjoint_across_splits` | **FAIL** | 13 case_ids in more than one split (unique cases: train 115, val 27, test 39) |
| 2 | `eye_disjoint_across_splits` | PASS | 0 overlapping eyes (train 124, val 29, test 39 unique eyes) |
| 3 | `volume_name_disjoint_across_splits` | PASS | 0 overlapping volume names |
| 4 | `bscan_atomicity_via_volume_atomicity` | PASS | one row per 512-B-scan volume per split ⇒ B-scan isolation by construction |
| 5 | `train_rl_py_test_free` | PASS | no test reference in the training entry point |
| 6 | `sealed_evaluators_present_not_run` | PASS | `test_evaluation.py`, `test_baselines.py` listed for completeness; never imported or executed here |

### 2.2 The patient-level overlap (the failed check)

From `security_safety_audit.json → .parts.A.checks[0].evidence.overlap`:

| Split pair | Overlapping case_ids | Cases |
|---|---|---|
| test ∩ train | 3 | AMD19, AMD28, AMD35 |
| test ∩ val | 4 | AMD24, AMD36, DME06, DME32 |
| train ∩ val | 6 | AMD08, AMD29, AMD32, AMD33, AMD37, DME07 |
| **Total** | **13** | |

The audit's own assessment
(`security_safety_audit.json → .parts.A.findings[1]`):

> "case_id (patient) appears in more than one split: the dataset is split at
> EYE level, not patient level — e.g. case AMD08 contributes eye 01/02 to
> train and eye 03 to val. Eye-level, volume-level, and B-scan-level isolation
> all hold (checks 2-4), but patient-level leakage between splits is real and
> must be disclosed as a limitation."

### 2.3 Implication

This is a genuine generalization caveat for **all** results of this project,
including the frozen ones: the same patient can contribute one eye to training
and the other eye to validation or TEST, so split-level metrics may be
optimistic relative to a strictly patient-disjoint evaluation. It does **not**
invalidate the frozen measurements — eye-level, volume-level, and B-scan-level
isolation all PASS, so no volume or scan appears in two splits — but it bounds
their interpretation: every accuracy, calibration, failure-mode, latency, and
cost figure in this system-evaluation section is an eye-level-generalization
estimate, not a patient-level one. This limitation is inherited from the
frozen dataset split and cannot be repaired retroactively without a new split
and a new frozen evaluation.

### 2.4 Authorization note

The audit's read of `data/splits/test.csv` was explicitly authorized by the
tasking (Phase 6 part A) and was restricted to ID columns only — pandas
`usecols` limited to `name/case_id/eye_id/pic_id` — with no other test
column, metric, image, or embedding touched
(`security_safety_audit.json → .parts.A.authorization`). No test metric was
computed by this audit; the final TEST evaluation remains closed
(`05c_c10_final_test_results.md`).

## 3. Part B — Ground-truth leakage: **PASS**

### 3.1 State-vector layout (1042 dims)

Every segment of the flat float32 observation is numerically traced to a
non-label source (`security_safety_audit.json → .parts.B.state_layout`;
dims sum to 1042 per check `layout_dimensions_sum_to_state_dim`):

| Segment | Offset | Dims | Provenance |
|---|---|---|---|
| `current_scan_embedding` | 0 | 512 | `z[pos]`: frozen per-scan embedding (`emb` key of `data/embeddings/<volume>.emb.pt`) at the agent's current position; no mask, burden, label, or future-position content |
| `selected_evidence_mean` | 512 | 512 | `g`: running mean of embeddings of SELECTed B-scans only; zero vector before the first SELECT |
| `normalized_position` | 1024 | 1 | `pos / (n − 1)` |
| `budget_left` | 1025 | 1 | `(max_steps − t) / max_steps` (remaining episode-budget fraction) |
| `visit_histogram` | 1026 | 16 | normalized histogram of the agent's own visited positions over `hist_bins = 16` |

### 3.2 Checks

From `security_safety_audit.json → .parts.B.checks`:

| Check | Verdict | Evidence |
|---|---|---|
| `state_source_free_of_reward_quantities` | PASS | no forbidden tokens in `_state` (`oct_navigation_env.py:129-137`) |
| `burden_mask_label_only_in_reward_or_eval_paths` | PASS | burden/label uses: 18 in reward path, 5 in evaluation-info path, 2 in module docstring, **0 in observation scope** |
| `layout_dimensions_sum_to_state_dim` | PASS | 512 + 512 + 1 + 1 + 16 = 1042 |
| `evidence_noise_zero_for_evaluation` | PASS | `evidence_noise = 0.0` in env and C4 env kwargs; the noisy probe is exactly `g` (`oct_navigation_env.py:145-150`) |
| `runtime_observation_layout_and_provenance` | PASS | all **18/18** labeled validation volumes passed, `reset_seed = 0` |

### 3.3 Honest side-channel note

A label/coverage side channel **does exist** — outside the observation. The
gym `info` dict and `episode_log` carry `label`, `lesion_coverage`, and
burden-derived reward components (evaluation and reward paths,
`oct_navigation_env.py:243-244, 395-413, 416-459`). These are evaluation-time
outputs and reward machinery; they are never part of the 1042-dim observation
the policy conditions on, and no reward-term quantity is reachable from the
observation (`security_safety_audit.json → .parts.B.side_channel_note`).

## 4. Part C — Train/val/test isolation: **PASS**

Verdict and conclusion from `security_safety_audit.json → .parts.C`: TEST was
unsealed **once** (2026-10-23T17:47:02Z, per `05c_c10`) after the protocol
freeze (`05c_c7`, commit `d97dae3`); the sealed evaluators carry a single
commit each; no reward-coefficient, hyperparameter, or model-selection surface
references test results — selection used validation gates only (`05c_b1`,
`05c_c0` §20).

### 4.1 Git-history evidence

From `security_safety_audit.json → .parts.C.file_histories` and `.parts.C.checks`:

| Artifact | Commit(s) | Date | Check verdict |
|---|---|---|---|
| `src/training/test_evaluation.py` | `3e8ec5a` (only commit) | 2026-10-23 | PASS — added once (Phase 5C-C8), never modified |
| `src/training/test_baselines.py` | `3e8ec5a` (only commit) | 2026-10-23 | PASS — added once, never modified |
| `reports/05c_c7_final_test_protocol.md` | `d97dae3` (only commit) | 2026-10-23 | PASS — frozen before TEST access; quotes "This protocol does NOT authorize TEST access." |
| `reports/05c_c10_final_test_results.md` | `fb31953` (only commit) | 2026-10-24 | PASS — declares the single TEST unseal (2026-10-23T17:47:02Z) |

The protocol commit (`d97dae3`) predates the results commit (`fb31953`)
(check `protocol_commit_predates_results_commit`: PASS). The scan of tuning
surfaces (`src/training/validation.py`, `src/training/train_rl.py`, and the
B1/B2/C0/C4 reports) found 18 guard/sealing statements and 19 historical or
protocol references, with **zero unclassified hits** — every mention of the
test split in a tuning surface is a sealing statement or a protocol reference
(check `no_test_reference_in_tuning_surfaces`: PASS). `results/final_test/`
was inspected metadata-only (names and mtimes; contents never read — check
`final_test_artifacts_metadata_only`: PASS).

### 4.2 Historical finding (disclosed, not hidden)

One FINDING (`security_safety_audit.json → .parts.A.static_test_reference_scan.findings[0]`,
severity `finding`):

> `scripts/train_weak_classifier.py:97` — `for sp in ["train", "val", "test"]:`

Assessment (verbatim from the artifact): this is a *"historical Phase-3
ablation script … predates the Phase 5C TEST-sealing regime"* that *"loads
test embeddings to REPORT a k-curve; fitting and n_comp selection inside the
script use train/val only. Not part of the frozen C4 lineage; recorded for
full disclosure, not re-executed."* It is the single `test_split_access`-class
hit in the entire static scan (counts by class: 63 sealed-evaluator
references, 5 guard statements, 4 plain references, 1 test-split access). It
does not touch any frozen artifact, but it is part of the repository's
history and is disclosed here rather than omitted.

## 5. Part D — Failure modes (descriptive)

All frequencies from `failure_analysis.json → .failure_modes`; denominators
are 54 traces per seed (162 pooled) for trajectory-level modes, and evaluable
volume-level predictions (3 seeds × 12 AMD = 36; 3 × 18 = 54) for
volume-level modes. All thresholds are a-priori descriptive conventions. Per
the project policy, all three C4 seeds are equal replicates; the §14A
controlled-start artifacts are included where the artifact reports them.

### 5.1 Frequency table (all 8 modes)

| # | Failure mode | A-priori rule | Level | Validation traces (pooled) | §14A controlled-start (pooled) |
|---|---|---|---|---|---|
| 1 | Wrong AMD prediction | argmax of mean restart terminal_probs = DME while true label is AMD | volume | 3/36 per class (8.3%), 3/54 cohort (5.6%); identical 1/12 per seed | — |
| 2 | Wrong DME prediction | argmax of mean restart terminal_probs = AMD while true label is DME | volume | **0/18 (0.0%)**; 0 per seed | — |
| 3 | Low-confidence prediction | volume confidence (max mean prob) < 0.6 | volume | 1/54 (1.9%; C4-S2 only) | — |
| 4a | Invalid STOP | STOP attempted with 0 successful selections | trajectory | **0/162 (0.0%)** | 1/162 (0.6%; 10 invalid attempts in one C4-S2 episode) |
| 4b | Premature STOP | terminates via STOP with n_selected < 2 | trajectory | **136/162 (84.0%)** (45/46/45 per seed) | 139/162 (85.8%) (45/46/48) |
| 5 | Zero-selection episode | trajectory ends with n_selected == 0 | trajectory | 5/162 (3.1%; 1/1/3 per seed) | 6/162 (3.7%; 2/1/3) |
| 6 | Very low lesion coverage | post-hoc coverage < 0.1 (post-hoc only; burden never enters an observation) | trajectory | **162/162 (100%)** | — |
| 7 | Excessive navigation (truncation) | `termination_type == "truncated"` at max_steps = 64 without a successful STOP | trajectory | 13/162 (8.0%; 4/4/5 per seed) | 11/162 (6.8%; 3/4/4) |
| 8 | Repeated revisits | n_revisits > 0 (rate = n_revisits / n_steps) | trajectory | 19/162 (11.7%; 8/7/4 per seed); mean revisit rate 0.090/0.106/0.056, max 0.906/0.915/0.953 | 14/162 (8.6%); mean rate 0.036/0.066/0.055 |

### 5.2 The AMD3702 oscillation / wrong-prediction cluster

The only wrong predictions in the entire validation cohort — 3 of 54
evaluable volume predictions — are **the same volume, AMD3702 (true label
AMD), under all three seeds** (`failure_analysis.json → .failure_modes.wrong_amd_prediction.examples`):

| Model | Mean terminal probs [AMD, DME] | Confidence | Mean n_selected | Mean post-hoc coverage | Zero-select restarts | Truncated restarts |
|---|---|---|---|---|---|---|
| C4-S1 | [0.2165, 0.7835] | 0.783 | 1.0 | 0.0 | 1 | 2 |
| C4-S2 | [0.4856, 0.5144] | 0.514 | 1.0 | 0.0023 | 0 | 2 |
| C4-S3 | [0.0597, 0.9403] | 0.940 | 0.33 | 0.0 | 2 | 2 |

The C4-S2 case is also the cohort's only low-confidence prediction
(0.514 < 0.6), and C4-S3's wrong prediction is emitted at 0.940 confidence —
a confidently-wrong failure. AMD3702 additionally dominates the
zero-selection and truncation clusters (e.g. 64-step truncated restarts with
58–62 revisits), consistent with an oscillation/prisoner episode pattern on
this volume.

### 5.3 Premature STOP and zero selection

Premature STOP (n_selected < 2 at termination) is the **dominant** mode:
84.0% of validation episodes and 85.8% of §14A episodes terminate via STOP
after fewer than 2 selections — typically exactly one SELECT (examples: C4-S1
AMD0803 restarts 0/1/2 stop after 1/5/7 steps with n_selected = 1). This is
the modal operating point of the frozen policy, not an anomaly. True invalid
STOPs (STOP with zero selections) are absent from the validation traces
(0/162) and occur once in §14A (C4-S2 AMD3302 restart 0: 10 invalid stop
attempts within one episode). Zero-selection episodes are rare (5/162 val,
6/162 §14A) and overlap heavily with truncations on AMD3702.

### 5.4 The 162/162 low-coverage observation — with its explanation

Every one of the 162 validation trajectories has post-hoc lesion coverage
below 0.1 (162/162, 100%). This must be read together with the policy's
operating point: the agents select on the order of **1 of 512 B-scans** per
volume (see §5.3 and the frozen TEST efficiency figures, SelectionRatio ≈
0.21%), so coverage of total annotated volume burden is structurally tiny.
The post-hoc coverage recomputation from `common.load_embeddings` burden
matched the traces' stored `lesion_coverage` with **0 mismatches above 1e-6**
(`failure_analysis.json → .metadata.coverage_consistency_check`). The
coverage figure is a descriptive property of the sparse-selection policy; it
is not, and was never claimed as, comprehensive lesion capture.

### 5.5 Cross-tabulation: wrong predictions co-occur with truncation and low coverage

From `failure_analysis.json → .cross_tabulation.tables.wrong_prediction`
(volume level, pooled, n = 54):

| Condition | Both (wrong + condition) | Wrong only | Condition only | Neither |
|---|---|---|---|---|
| Mean coverage < 0.1 | **3** | **0** | 51 | 0 |
| Mean selections < 2 | **3** | **0** | 49 | 2 |
| Any zero-selection restart | 2 | 1 | 2 | 49 |
| Any truncated restart | **3** | **0** | 7 | 44 |

**All 3 wrong predictions co-occur with truncation and with low mean
coverage** (no wrong prediction without either condition). The low-coverage
rows are uninformative on their own (coverage < 0.1 holds for 54/54 volumes),
but the truncation association is specific: only 10 of 54 volume predictions
have any truncated restart, and 3 of the 3 wrong predictions are among them.
Caveat: n = 3 wrong predictions; these are descriptive associations, not
established causal pathways.

## 6. Part E — Confidence / calibration (descriptive)

All values from `confidence_calibration.json`; unit = volume-level prediction
(mean of restart terminal_probs over the ≤3 valid restarts), pooled over the
three equal seed replicates.

### 6.1 Correct vs incorrect confidence

From `confidence_calibration.json → .confidence_correct_vs_incorrect.pooled`:

| Group | n | Mean conf | Median | Min | Max |
|---|---|---|---|---|---|
| Correct | 51 | **0.942** | 0.989 | 0.661 | 1.000 |
| Incorrect | 3 | **0.746** | 0.783 | 0.514 | 0.940 |

Per-seed the same direction holds (correct means 0.915 / 0.960 / 0.950 for
C4-S1/S2/S3 vs single incorrect values 0.783 / 0.514 / 0.940). Incorrect
predictions carry lower confidence on average, but the incorrect group is
n = 3 and one of its members (C4-S3, AMD3702) is at 0.940 — confidence is
informative on average yet does not reliably flag individual errors.

### 6.2 Calibration

From `confidence_calibration.json → .calibration`:

| Metric | Value |
|---|---|
| ECE (10 equal-width bins; empty bins excluded) | **0.0411** |
| Brier score (full vector, range [0, 2]) | **0.0891** |
| Brier score (predicted class) | 0.0445 |

10-bin calibration table (`confidence_calibration.json → .calibration.bins`;
bins 0–4 are empty and excluded from ECE):

| Bin (max-prob range) | Count | Mean confidence | Empirical accuracy |
|---|---|---|---|
| [0.0, 0.5) | 0 | — | — |
| [0.5, 0.6) | 1 | 0.514 | 0.000 |
| [0.6, 0.7) | 3 | 0.678 | 1.000 |
| [0.7, 0.8) | 5 | 0.760 | 0.800 |
| [0.8, 0.9) | 2 | 0.847 | 1.000 |
| [0.9, 1.0] | 43 | 0.982 | 0.977 |

### 6.3 Small-n caveat and the no-clinical-safety statement

The artifact's own caveat applies verbatim
(`confidence_calibration.json → .small_sample_caveat`): *"n = 54 volume-level
predictions total (18 volumes × 3 seeds); incorrect predictions are few, so
per-bin accuracies, ECE and the correct-vs-incorrect confidence contrast are
descriptive only and carry large uncertainty."* With 43 of 54 predictions in
the top bin, ECE is dominated by a single bin and is not a robust calibration
certificate. **No clinical-safety claim is made from accuracy or calibration
alone**: the cohort is small, the incorrect group is n = 3, a confidently
wrong prediction exists (0.940), and the TEST cohort's diagnostic ceiling
(Central-1 and Random-M both reached 1.000 accuracy on TEST) means diagnostic
accuracy here does not discriminate methods. The calibration numbers are
reported as descriptive evidence about the frozen pipeline's uncertainty
behavior, nothing more.

## 7. Part G — Privacy and deployment considerations: **FINDINGS**

Framing (`security_safety_audit.json → .parts.G.framing`): *"privacy and
deployment considerations only — no GDPR/HIPAA/compliance certification is
claimed or implied."* Nothing in this section is a legal-compliance
statement.

### 7.1 Checks (all PASS)

From `security_safety_audit.json → .parts.G.checks`:

| Check | Verdict | Evidence |
|---|---|---|
| `pseudonymous_volume_naming` | PASS | all volumes match `^(AMD\|DME)\d{4}(_unlabeled)?$`, cases `^(AMD\|DME)\d{2}$` — 124/124 train, 29/29 val, 39/39 test; no patient names or MRNs |
| `no_direct_identifier_columns` | PASS | split files carry only study-ID columns (`name`, `case_id`, `eye_id`, `pic_id`) plus clinical/statistical columns; no suspicious columns in any split or in the lesion-burden metadata |
| `pic_id_column_unpopulated` | PASS | 0 non-empty `pic_id` values in train / val / test |
| `no_absolute_paths_or_usernames_in_outputs` | PASS (code) | 93 files scanned; **0 code hits**; documentation hits are findings (§7.2) |
| `app_export_privacy_surface` | PASS | export refuses paths inside the frozen tree (`app/core/export.py:24-34`); exports carry only the pseudonymous volume_id, disease label, split name, and provenance hashes; classifier path is repo-relative; app split vocabulary has no test-split surface |

### 7.2 Findings (to fix before publication)

Two historical recovery/environment reports embed the developer's absolute
workspace path, including the local username, as provenance prose
(`security_safety_audit.json → .parts.G.findings[0]`):

| File | Line | Content |
|---|---|---|
| `reports/01_5_environment_correction.md` | 205 | `C:\Users\you\Desktop\Drlkimi\tools\tools\python.exe` |
| `reports/MISSING_FROM_OLD_SESSION.md` | 3 | `C:\Users\you\Desktop\Drlkimi` |

These are documentation-only hits (the verdict basis is FAIL only on code
hits, which can write outputs — there are none), and they are not identifiers
written into patient-facing artifacts. **Recommendation: scrub the absolute
paths / username from these two reports before publishing the repository.**

### 7.3 Deployment recommendations (from the artifact)

1. Retain the AMDxxxx/DMExxxx pseudonymous study IDs end to end; never join
   them against a re-identification key inside this repository or its
   outputs.
2. Populate `pic_id` only with pseudonymous values if it is ever used
   (currently empty in all splits).
3. When exporting episode bundles outside the study environment, keep the
   frozen-tree refusal and store exports on access-controlled storage.
4. Exported provenance (commit SHAs, checkpoint hashes) is safe to share; the
   volume_id pseudonym should be treated as potentially re-identifiable at
   the study site and shared only under the study's data-sharing terms.

## 8. Overall verdict and its consequences

| Part | Verdict |
|---|---|
| A — Data leakage | **FAIL** (patient-level overlap, 13 case_ids across splits; eye/volume/B-scan isolation PASS) |
| B — Ground-truth leakage | PASS (1042-dim observation traced to non-label sources; 18/18 runtime volumes pass) |
| C — Train/val/test isolation | PASS (single-commit sealed evaluators `3e8ec5a`; protocol `d97dae3` before single unseal 2026-10-23T17:47:02Z; one disclosed historical finding) |
| D — Failure modes | descriptive (no gate) |
| E — Confidence / calibration | descriptive (no gate) |
| G — Privacy / deployment | FINDINGS (checks pass; 2 documentation path/username hits to scrub) |
| **Overall** | **FAIL** (`security_safety_audit.json → .overall`) |

The FAIL is stated without qualification: the project's split is eye-level,
and 13 patients contribute eyes to more than one split. Every quantitative
claim of this project — frozen TEST results included — must be read as an
eye-level generalization estimate. At the same time, the audit establishes
what did **not** happen: no ground truth reaches the observation (Part B), no
test information entered training or selection (Part C, modulo the disclosed
pre-sealing Phase-3 script), and no direct identifiers appear in data or
outputs (Part G). Consistent with the project's binding constraints: the
final TEST is closed and was not re-opened for this report; §14A adaptivity
was negative, so adaptive acquisition is **not** claimed anywhere here; no
diagnostic-superiority claim is made (Central-1 and Random-M reached the TEST
ceiling); and the three C4 seeds are reported as equal replicates throughout.

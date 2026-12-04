# System Evaluation — Final Summary

**Project:** Deep Reinforcement Learning for Adaptive OCT Scan Analysis
**Section:** Phase 6 system evaluation (validation-only) — closing summary
**Status:** FINAL for this section. No training, tuning, or TEST access occurred.

## 1. Purpose, host, cohort, frozen artifacts

**Purpose.** Close out the system-evaluation section: one final comparison
table of diagnostic quality vs. acquisition/compute cost for the four
non-DRL index methods and the three frozen DRL agents, plus the ten
tasking answers, assembled **only** from the committed artifacts listed at
the end of this document.

**Hardware identity (all numbers are valid for this host only):**
AMD Ryzen 7 7700-class CPU, 8 physical / 16 logical cores (WMI string:
"AMD64 Family 25 Model 97 Stepping 2"), 63.12 GB RAM, **no CUDA device**
(all GPU fields null), Windows Server 2022 (10.0.20348), Python 3.12.10,
torch 2.14.1+cpu, 8 torch threads, measurement device `cpu`
(`results/system_evaluation/latency_summary.json` → `hardware_info`).

**Cohort.** The official 18-volume labeled validation cohort
(`common.load_labeled_val_volumes()` over `data/splits/val.csv`: 12 AMD,
6 DME, 512 B-scans each). Label encoding verified against the CSV and
`src/`: **AMD = label 0 (positive class), DME = label 1**
(`results/system_evaluation/final_table_metrics.json` → `label_encoding`).
`data/splits/test.csv` was never read by this section; the only authorized
exception was the ID-columns-only leakage audit (see answer 6).

**Frozen artifact identities:**

| Artifact | Identity |
|---|---|
| Probe classifier | `checkpoints/classifier.pt`, MD5 `76b468f6c7690f2669bb39de64f77fcd`, 65,922 params, 45,024,205 B (`computational_cost.json` → `model_sizes.classifier`) |
| C4-S1 | seed 1, episode 3000, SHA-256 `7dd9c56958226430500f59d3efbb5c7498146a22a3754097f4b883ef9f5b7609` |
| C4-S2 | seed 2, episode 4500, SHA-256 `cdd7844517dbfaf9603e8dc8745a347a86cc059af2d05305ce32c0bb70c28d00` |
| C4-S3 | seed 3, episode 4000, SHA-256 `b4bc1724324a4f9e29519eb201d156763c291d2d705193223e8203677e0479ef` |

(each agent checkpoint: DuelingQNet, 335,113 params, 5,376,401 B;
`computational_cost.json` → `model_sizes.c4_agents`).

**Frozen TEST reference (cited documentation, not recomputed here).** The
closed TEST evaluation (`reports/05c_c10_final_test_results.md`, commit
fb31953) reports accuracy/AUC/macro-F1 = 1.000 (21/21) for all three C4
replicates, InspectionRatio 0.00836 ± 0.00061, ≈4.28 unique B-scans
visited and ≈1.06 selected per volume, with an explicit diagnostic-ceiling
caveat (Central-1 and Random-M also 21/21). §14A adaptivity
(`reports/05d_a2_adaptivity_results.md`) is closed and **negative**
(`ADAPTIVITY_EVIDENCE_UNSTABLE_ACROSS_SEEDS`; A1 PASS / A2 NOT_EVALUABLE /
A FAIL for all three models). Neither tree was touched by this section.

## 2. THE FINAL COMPARISON TABLE (tasking §4)

Validation cohort (18 volumes). Diagnostic metrics from
`results/system_evaluation/final_table_metrics.json` unless footnoted.

| Method | Accuracy | AUC | F1 | Lesion coverage | Visited | Selected | InspRatio | Latency mean (ms) | Latency p95 (ms) | Peak RAM Δ (MB) | Peak GPU | Model size | Robustness |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full_volume | 0.944 (17/18) | 1.000 | 0.957 | 1.0000ᵉ | 512.0 | 512.0 | 1.00000 | 0.99 | 1.27 | 0.024 / 0.082 max | null (no CUDA) | 42.9 MiB (classifier) | n/a (not measured) |
| random_k | 0.611 (11/18) | 0.972 | 0.588 | 0.0022ᶠ | 1.22 | 1.22 | 0.00239 | 0.78 | 1.14 | 0.020 / 0.020 max | null | 42.9 MiB | n/a (not measured) |
| uniform_k | 0.444 (8/18) | 0.625 | 0.286 | 0.0000ᵉ | 1.22 | 1.22 | 0.00239 | 0.81 | 0.97 | 0.020 / 0.020 max | null | 42.9 MiB | n/a (not measured) |
| central_k | 0.944 (17/18) | 1.000 | 0.957 | 0.0105ᵉ | 1.22 | 1.22 | 0.00239 | 0.73 | 0.93 | 0.020 / 0.020 max | null | 42.9 MiB | n/a (not measured) |
| drl_C4-S1 | 0.944ᵃ (17/18) | 1.000ᵇ | 1.000ᶜ | 0.0079ᵈ | 1.83 | 1.00 | 0.00358 | 5.94 | 11.71 | 0.024 / 0.082 max | null | 48.1 MiB (classifier + agent) | acc 0.944–0.981, AUC 1.0 (7 conditions) |
| drl_C4-S2 | 0.944ᵃ (17/18) | 1.000ᵇ | 1.000ᶜ | 0.0079ᵈ | 1.67 | 0.94 | 0.00326 | 5.52 | 9.28 | 0.020 / 0.020 max | null | 48.1 MiB | acc 0.944–0.981, AUC 1.0 (7 conditions) |
| drl_C4-S3 | 0.944ᵃ (17/18) | 1.000ᵇ | 1.000ᶜ | 0.0079ᵈ | 1.33 | 0.89 | 0.00260 | 6.40 | 23.31 | 0.020 / 0.020 max | null | 48.1 MiB | acc 0.944–0.981, AUC 1.0 (7 conditions) |

Sources and footnotes:

- Index-method Accuracy/AUC/F1: `final_table_metrics.json` → `methods.*`
  (AUC: sklearn `roc_auc_score`, AMD positive; K per volume = ceil of the
  mean unique-selected count in the frozen C4-S1 validation trace, K=1 for
  15 volumes and K=2 for AMD1501/AMD2402/AMD3302/AMD3303 →
  `final_table_metrics.json` → `k_per_volume`). random_k is one
  deterministic draw per volume (seed 20261 + volume_idx) — not the
  1000-draw matched-baseline average.
- ᵃ DRL accuracy: frozen-trace per-seed validation accuracy from
  `failure_analysis.json` → `failure_modes.wrong_amd_prediction.per_seed`
  (1 wrong prediction per seed, AMD3702 → 17/18 = 0.944 for each seed).
  Cross-references: `robustness_summary.json` → `per_condition.clean.
  per_model` accuracy 0.944 / 1.000 / 0.944 (re-encoded clean 3-restart
  protocol); the deterministic single-restart protocol of
  `final_table_metrics.py` (reset seed 4502, start N//2) yields
  0.944 / 0.944 / 0.889 (`final_table_metrics.json` → `methods.drl_*`).
- ᵇ DRL AUC: `robustness_summary.json` → `per_condition.clean.per_model`
  (1.0 for every model, sklearn). The deterministic protocol also gives
  1.0, scored over the 17/17/16 volumes with a diagnostic representation
  (`final_table_metrics.json` → `methods.drl_*.n_scored_auc`).
- ᶜ DRL F1: computed in `final_table_metrics.py` under the deterministic
  DRL protocol (no F1 exists in any earlier artifact). **Zero-selection
  rule:** a volume whose episode ends with zero selections is never
  classified (the empty pooled vector is not fed to the classifier), counts
  as INCORRECT for accuracy, and is excluded from F1/AUC. Under this
  protocol AMD3702 zero-selects for all three models (and AMD2101 for
  C4-S3) — exactly the §14A R2 (start 256) failures — so the F1=1.000
  values are computed over the 17/17/16 evaluable volumes, all correct.
- ᵈ DRL lesion coverage: `robustness_summary.json` →
  `per_condition.clean.mean_lesion_coverage` = 0.00792 (selected-scan
  burden coverage, post-hoc).
- ᵉ Post-hoc coverage computed in `final_table_metrics.py` from the stored
  burden: `final_table_metrics.json` → `methods.*.
  mean_lesion_coverage_posthoc` (full_volume = 1.0 by construction).
- ᶠ random_k coverage: `runs/5c_level6/C4_step_high/seed1/baselines/
  baselines_ep3000.json` → `cohort.random_k_coverage_bar` = 0.002218
  (cohort bar over 1000 draws; the single deterministic draw used for the
  diagnostic metrics gives 0.001458 — `final_table_metrics.json`).
- Visited/Selected/InspRatio: `computational_cost.json` → `per_method.*.
  mean_visited_scans / mean_selected_scans / mean_inspection_ratio`.
- Latency: `latency_summary.json` → `methods.*.
  per_volume_mean_total_latency.mean_ms / p95_ms` (10 warm-up + 50 measured
  runs per method×volume; DRL runs are deterministic: reset seed 4502,
  start N//2).
- Peak RAM Δ: `computational_cost.json` → `per_method.*.
  peak_rss_delta_mb_mean / peak_rss_delta_mb_max` (MB, sampler thread).
  Peak GPU: `computational_cost.json` → `peak_gpu_mb` = null (host has no
  CUDA device).
- Robustness column (DRL): range of `robustness_summary.json` →
  `per_condition.*.accuracy_mean_over_models` over the 7 conditions
  (clean + 6 perturbations; min 0.9444 at contrast_scale:0.90, max 0.9815
  at intensity_shift:+10); AUC = 1.0 in every condition. Index baselines
  were not perturbed — marked n/a, not invented.
- Model size: `computational_cost.json` → `model_sizes` (classifier
  45,024,205 B ≈ 42.9 MiB; + agent checkpoint 5,376,401 B ≈ 5.1 MiB for
  DRL rows; ResNet-18 encoder 11,170,240 params is a shared precomputed
  upstream artifact, not a per-method cost here).

## 3. THE 10 ANSWERS (tasking §7)

1. **Per-volume time.** Mean total latency per volume on this host:
   full_volume 0.99 ms; random_k 0.78 ms; uniform_k 0.81 ms; central_k
   0.73 ms; DRL 5.52–6.40 ms depending on seed, with p95 up to 23.31 ms
   (C4-S3) driven by rare 64-step truncations (`latency_summary.json` →
   `methods.*.per_volume_mean_total_latency`). Every method is far below
   any clinical interactivity threshold; DRL is ≈6× full_volume.

2. **Scans the DRL agent actually inspects.** On the validation cohort the
   frozen policies visit a mean of 1.33–1.83 unique B-scans and select
   0.89–1.00 B-scans per volume (`computational_cost.json` →
   `per_method.drl_*`); cohort-wide that is 1.61 of 512 scans inspected
   (`full_vs_drl.drl_mean_scans_inspected`). The frozen TEST report
   independently records ≈4.28 visited / ≈1.06 selected per volume under
   its 3-restart protocol (`reports/05c_c10_final_test_results.md` §4).

3. **Computation saved vs full-volume.** Scan-level: 510.39 fewer scans
   inspected per volume, a 99.685% inspection reduction
   (`computational_cost.json` → `full_vs_drl`). Net wall-clock on this host
   is **negative** — net_latency_effect −2.33 ms, direction
   `drl_slower_than_full_volume` — because embeddings are precomputed and
   every method pays one whole-file load per volume (outcome C; see
   `reports/system_evaluation/computational_cost.md` §4). In an
   encode-on-demand deployment each skipped scan would additionally save
   one ResNet-18 forward measured at 15.59 ms
   (`latency_summary.json` → `architecture_microbenchmark.
   BScanEncoder_ResNet18.mean_ms`), i.e. ≈510.39 × 15.59 ms ≈ **8.0 s per
   volume of potential saving — a derived estimate, not a measurement**.

4. **DRL overhead significance.** The decision network costs
   0.848–0.906 ms per decision (`latency_summary.json` →
   `methods.drl_*.derived.LatencyPerDecision_ms`; pure DuelingQNet forward
   0.110 ms in the microbenchmark), totaling a measured 1.385 ms per volume
   of decision-network overhead (`computational_cost.json` →
   `full_vs_drl.drl_decision_network_overhead_ms_per_volume`). This
   overhead, not any per-scan saving, dominates the DRL latency on this
   precomputed-embedding host — small in absolute terms, decisive for the
   net-negative wall-clock outcome.

5. **Test-time ground-truth leakage: absent (PASS).** The observation is a
   flat 1042-dim float32 vector whose every segment (current-scan embedding
   512, selected-evidence mean 512, position 1, budget 1, visit histogram
   16) is numerically traced to a non-label source; burden/mask/label
   appear only in reward and evaluation-info paths, with a runtime proof
   that no forbidden token reaches `_state`
   (`security_safety_audit.json` → `parts.B`, verdict PASS;
   `reports/system_evaluation/security_safety_audit.md`).

6. **Patient/eye split leakage.** Eye-, volume-, and B-scan-level splits
   are clean (0 overlaps across all split pairs; B-scan isolation follows
   from volume atomicity). **Patient-level: FAIL** — 13 case_ids overlap
   across splits (test∩train 3, test∩val 4, train∩val 6; e.g. AMD24 and
   AMD36 appear in both val and test) because the split is eye-level, not
   patient-level (`security_safety_audit.json` → `parts.A.checks[0..3]`,
   overall FAIL). Interpretation bound: fellow eyes of the same patient can
   appear in different splits, so all validation/TEST accuracy estimates
   must be read as eye-level generalization, potentially optimistic at the
   patient level.

7. **Robustness.** Across the 7 frozen conditions (clean, Gaussian noise
   σ=2/5, intensity shift ±10, contrast ×1.10/×0.90) the mean-over-models
   validation accuracy stays in 0.9444–0.9815 and AUC stays 1.0 in every
   condition; trajectory divergence vs clean peaks at 0.2593 and selected-set
   Jaccard never drops below 0.8292, both at the strongest noise condition
   (`robustness_summary.json` → `per_condition`; encoder identity to the
   stored embeddings verified, max abs diff 1.3e-5). Diagnosis is thus
   robust to these perturbations; trajectories shift modestly but select
   overlapping evidence. Index baselines were not perturbed (n/a).

8. **Main failure modes.** The dominant hard failure is AMD3702: a
   deterministic ±32-step oscillation that truncates at 64 steps and yields
   a wrong prediction (or zero selection) for all three seeds
   (`failure_analysis.json` → `failure_modes.wrong_amd_prediction.examples`,
   `zero_selection_episodes`). Structural modes: premature STOP with <2
   selections in 136/162 trajectories (83.95%), zero-selection episodes
   5/162 (3.09%), step-budget truncation 13/162 (8.02%)
   (`failure_analysis.json` → `failure_modes.premature_stop /
   zero_selection_episodes / excessive_navigation`). Every wrong prediction
   co-occurs with near-zero lesion coverage and <2 mean selections
   (`cross_tabulation`).

9. **Privacy / deployment limitations.** Volume, case, and eye IDs are
   pseudonymous study IDs throughout (no names/MRNs; `pic_id` unpopulated)
   — PASS (`security_safety_audit.json` → `parts.G`). Finding: two
   historical recovery/environment reports (`reports/01_5_environment_correction.md`,
   `reports/MISSING_FROM_OLD_SESSION.md`) contain the developer's absolute
   workspace path including the local username and should be scrubbed
   before publishing (`parts.G.findings`). No GDPR/HIPAA or any compliance
   certification is claimed or implied; deployment would additionally
   require the encode-on-demand path whose cost here is only a derived
   estimate (answer 3).

10. **Trade-off verdict.** On validation, the frozen DRL policy preserves
    diagnosis (17–18/18 depending on the evaluation protocol, vs 17/18 for
    the full-volume ceiling itself) while inspecting ~0.3% of the scans,
    at ~6× the per-volume latency of full_volume on this
    precomputed-embedding host. The value proposition is therefore
    **information-acquisition efficiency** (diagnosis from ≈1 selected
    B-scan), not wall-clock speed on this host; the wall-clock case rests
    on the derived encode-on-demand estimate of ≈8 s/volume, which this
    section did not and could not measure with frozen embeddings.

## 4. Scope and honesty footer

- **TEST is closed and untouched by this section.** All numbers above are
  validation-only; the TEST figures quoted in §1 are citations of the
  frozen report `reports/05c_c10_final_test_results.md`, not new
  computations; `results/final_test/` was never read or written here.
- **§14A is closed and negative**: adaptive acquisition was not
  demonstrated (`ADAPTIVITY_EVIDENCE_UNSTABLE_ACROSS_SEEDS`;
  `reports/05d_a2_adaptivity_results.md`); "adaptive acquisition policy"
  wording remains unavailable for this method.
- **No diagnostic-superiority claim.** Every method sits at or near the
  cohort ceiling (full_volume itself scores 17/18; the frozen TEST cohort
  is a full ceiling for all evaluated methods), so no method can be shown
  diagnostically superior on this data.
- **The three C4 seeds are equals**: independent training replicates, none
  selected or dropped; per-seed differences are reported, never averaged
  into a "best seed".
- **All measurements are validation-only** on the host identified in §1;
  latency numbers are not transferable to other hardware.
- **Nothing was retrained or tuned** in this section; the only computation
  added is the deterministic, frozen-protocol metric evaluation in
  `experiments/system_evaluation/final_table_metrics.py`.

## 5. Artifacts this summary is assembled from

- `results/system_evaluation/latency_summary.json`, `latency_results.csv`
  — `reports/system_evaluation/latency.md`
- `results/system_evaluation/computational_cost.json` —
  `reports/system_evaluation/computational_cost.md`
- `results/system_evaluation/security_safety_audit.json` —
  `reports/system_evaluation/security_safety_audit.md`
- `results/system_evaluation/failure_analysis.json`,
  `confidence_calibration.json` (ECE 0.0411, Brier 0.0445, n = 54
  volume-level predictions; descriptive only)
- `results/system_evaluation/robustness_summary.json` —
  `reports/system_evaluation/robustness.md`
- `results/system_evaluation/final_table_metrics.csv` /
  `final_table_metrics.json` (this section's final deliverable)
- Cited frozen documentation: `reports/05c_c10_final_test_results.md`,
  `reports/05d_a2_adaptivity_results.md`

# V2.1-Final — NEH Development-Aware External Evaluation (exploratory supplement)

**Run date:** 2026-10-29. **Authorizing documents:** `reports/V21_FINAL_MODEL_SPEC.md`
§3 (exploratory supplement, explicitly permitted) and
`reports/V21_EXTERNAL_COHORT_FEASIBILITY.md` §4 (the development-aware plan; arm A1
native-depth only — the resampled-512 continuity arm was out of scope for this run).

> **BINDING LABEL (feasibility §4.7):** This is a **development-aware external
> evaluation — this cohort informed the design of the system under test; results
> are consistency checks, not confirmatory external validation.** No gate depends
> on any number in this document. The reported V2.1 performance remains the pooled
> out-of-fold grouped-CV estimate from Phase 1 (accuracy 0.920 ± 0.030, 3-seed
> mean±SD, 83 labeled volumes, volume-level — spec §3). Nothing here changes that.

## 1. What was evaluated

- **Policy:** V2.1-final = M1 (`configs/m1_fractional.json`: fractional actions
  {±1/16, ±1/64, ±1 scan, SELECT, STOP}, V2 reversal-advisory masking, R12 reward,
  Dueling Double DQN), full-pool fit, 3 seeds {0,1,2}, 5000 episodes each,
  best-pool-validation-reward checkpoints (`results/final_model/seed{0,1,2}/ckpt_best.pt`;
  SHA-256-pinned in `reports/FINAL_ARTIFACT_HASHES.md`).
- **Probe:** full-pool final probe `data/probes/final/classifier.pt`
  (MD5 `6296d3bdfc35c3c29cef73905675a441`), refit on all 160 development-pool
  volumes per the frozen V2 procedure (spec §2).
- **Embeddings — representation-consistency decision (spec §3 technical note):**
  the cached NEH embeddings in `neh_external_validation/data/embeddings_neh/native/`
  were produced by the **frozen V2 encoder**; the final M1 policy was trained on
  embeddings from the **new full-pool probe encoder**. Mixing them would be a
  representation mismatch. Per feasibility §4.3 ("V2.1 embeddings must be
  re-extracted … if the V2.1 encoder differs from the frozen V2 encoder"), all
  148 NEH native volumes (`neh_external_validation/data/processed_neh/native/*.npz`,
  read-only) were **re-encoded with the final encoder** into
  `data/embeddings_neh_final/` (`scripts/extract_neh_final_embeddings.py`; per-file
  SHA-256 in `_manifest.json`). Native depths verified against
  `native_depth_map.json` (range 17–73, 0 mismatches).
- **State-dim compatibility (verified before the run):** M1 uses the legacy
  1042-dim state (512 z_t + 512 g_t + pos + budget + 16-bin visit histogram). The
  DQN state uses only scan embeddings + position bookkeeping; a depth-24 NEH
  volume yields exactly 1042 dims and matches `cfg["agent"]["state_dim"]` (asserted
  in `scripts/train_final.py` at run time for all three seeds).
- **Execution:** strict native depth (N = 17–73), no resampling, no adapter;
  greedy masked argmax; frozen schedule `build_val_schedule(depths, val_seed=0,
  restarts=3)`; max_steps=64. All conventions from `src/eval_v21.py` (volume =
  statistical unit; headline = per-volume argmax of restart-meaned terminal
  probabilities; Wilson 95% CI with n = n_volumes; clustered bootstrap seed 44 /
  10000 draws; baseline stream seed 42 / 1000 draws).
- **Cohorts:** binary 98 vols (48 AMD / 50 DME; AMD=0, DME=1) and OOD 50 Normal
  (forced-choice confidence/entropy + navigation only — **never accuracy**; the
  system is never presented as 3-class).
- Lesion coverage is not computed: NEH has no lesion masks (burden = 0 → coverage
  undefined, never fabricated).

## 2. Binary cohort (98 vols) — diagnostic results

Per-seed volume-level headline (3 restarts/volume, restart-meaned):

| Seed | Accuracy [Wilson 95%] | Balanced acc | AMD recall (n=48) | DME recall (n=50) | F1 macro | AUC (AMD+) | ECE₁₀ |
|---|---|---|---|---|---|---|---|
| 0 | 0.7551 [0.661, 0.830] | 0.7512 | 0.5625 | 0.9400 | 0.7445 | 0.9037 | 0.1345 |
| 1 | 0.7755 [0.683, 0.847] | 0.7721 | 0.6042 | 0.9400 | 0.7677 | 0.8775 | 0.1358 |
| 2 | 0.7653 [0.672, 0.838] | 0.7617 | 0.5833 | 0.9400 | 0.7561 | 0.8683 | 0.1183 |
| **mean ± SD** | **0.7653 ± 0.0102** | 0.7617 ± 0.0104 | 0.5833 ± 0.0208 | 0.9400 ± 0.0000 | 0.7561 ± 0.0116 | 0.8832 ± 0.0184 | 0.1295 ± 0.0098 |

Confusion matrices (rows = true AMD/DME, cols = pred AMD/DME): seed0 [[27,21],[3,47]];
seed1 [[29,19],[3,47]]; seed2 [[28,20],[3,47]]. Per-episode (secondary convention,
unit = restart): accuracy 0.7279 / 0.7721 / 0.7483.

Baselines (same representation, same final probe; identical across seeds where the
baseline does not depend on the policy):

| Baseline | Accuracy | AUC | K (mean scans) |
|---|---|---|---|
| Central-1 | 0.7449 | 0.9058 | 1 |
| Uniform-K K=1 | 0.7245 | 0.9154 | 1 |
| Uniform-K K=2 | 0.5816 | 0.8604 | 2 |
| Uniform-K K=4 | 0.6224 | 0.8267 | 4 |
| Uniform-K K=8 | 0.6633 | 0.8958 | 8 |
| Matched-K random (K = DRL unique selections) | 0.5971 / 0.5690 / 0.6024 (per seed) | 0.878–0.885 | 2.83 / 2.21 / 2.42 |

The final model exceeds matched-K random accuracy in every seed (+0.158 / +0.207 /
+0.163) and sits slightly above Central-1 (+0.010 / +0.031 / +0.020).

## 3. Binary cohort — navigation behavior

| Seed | STOP rate | Truncation | Premature STOP (share of episodes) | Inspection ratio (vs native N) | Selection ratio (vs native N) | Mean n_selected | Mean episode length |
|---|---|---|---|---|---|---|---|
| 0 | 0.939 | 0.061 | 0.204 | 0.601 | 0.121 | 2.83 | 53.7 |
| 1 | 0.728 | 0.272 | 0.316 | 0.616 | 0.094 | 2.21 | 55.7 |
| 2 | 0.847 | 0.153 | 0.153 | 0.605 | 0.102 | 2.42 | 57.2 |
| **mean ± SD** | **0.838 ± 0.106** | **0.162 ± 0.106** | **0.225 ± 0.084** | **0.607 ± 0.008** | **0.106 ± 0.014** | — | — |

Known M1 limitations visible under shift (disclosed in spec §1, measured here, not
hidden): duplicate SELECTs total 3342 / 3221 / 4699 per seed (≈87% of SELECT
actions in Phase 1 CV); invalid STOPs (empty-pool, penalized legacy branch)
569 / 695 / 648. Seed 1's truncation rate 0.272 exceeds the G4 CV gate value
(0.25) — the gate applies to the pooled Phase-1 OOF evaluation, not to NEH; this
is reported as a behavior observation under compound shift, not a gate event.

### Clamped-jump verification (navigation sanity)

Definition: a movement step is *clipped* iff `pos + jump` falls outside
`[0, N−1]` at native depth N (the env clips the landing). The fractional action
space was expected to make this ≈ 0 (the frozen V2 absolute jumps {±8, ±32}
clamped systematically at NEH depths).

| Seed / cohort | Move steps | Clipped | Clipped share | of which full no-op boundary clips | ±1/64 zero-rounding no-ops |
|---|---|---|---|---|---|
| 0 / binary | 11036 | 244 | 0.0221 | 202 | 1902 |
| 0 / ood | 6586 | 171 | 0.0260 | 112 | 1015 |
| 1 / binary | 11802 | 700 | 0.0593 | 569 | 1490 |
| 1 / ood | 7106 | 681 | 0.0958 | 441 | 959 |
| 2 / binary | 10767 | 199 | 0.0185 | 146 | 2058 |
| 2 / ood | 6232 | 150 | 0.0241 | 99 | 1340 |

- Binary mean ± SD: **0.0333 ± 0.0226**; OOD: 0.0486 ± 0.0409.
- **Verdict: low but not exactly 0.** The residual clips are dominated by the
  largest fractional move (±1/16, i.e. ±1–5 scans at N = 17–73) issued adjacent
  to a boundary — 65–83% of them are *full* no-op boundary clips (already at the
  boundary); the rest are partial clips of at most a few scans. There is no
  systematic clamping of the kind that collapsed the frozen V2 native arm.
- Separately pre-registered (feasibility §4.1 caveat, **not** a clamp): the ±1/64
  action rounds to jump 0 at short N (priced no-op in M1 legacy mode), accounting
  for 13–19% of movement steps. At these depths the effective action set shrinks
  to {±1/16, ±1, SELECT, STOP}, exactly as pre-registered.

## 4. OOD cohort (50 Normal) — forced-choice behavior only

**No accuracy is computed or reported for this cohort** (feasibility §4.2/§4.6).

| Seed | mean p_AMD (volume, forced choice) | SD | mean 2-class entropy (nats) | STOP | Truncation | IR (native N) |
|---|---|---|---|---|---|---|
| 0 | 0.488 | 0.096 | 0.674 | 0.920 | 0.080 | 0.598 |
| 1 | 0.518 | 0.127 | 0.659 | 0.627 | 0.373 | 0.635 |
| 2 | 0.501 | 0.130 | 0.658 | 0.867 | 0.133 | 0.586 |

Forced-choice outputs on Normal volumes sit at near-maximum uncertainty
(p_AMD ≈ 0.49–0.52; entropy ≈ 0.66 nats vs ln 2 ≈ 0.693 maximum) — the sane
behavior for a class the system never saw; reported descriptively only.

## 5. Comparison to the frozen V2 NEH numbers (same-cohort, design-motivated
contrast — NOT independent evidence)

| System | Arm | Accuracy (3-seed mean ± SD) |
|---|---|---|
| Frozen V2 (frozen V2 encoder + V2 policy) | primary, resampled-512 | 0.680 ± 0.048 |
| Frozen V2 | sensitivity, native depth | 0.602 ± 0.020 (native collapse: −8 points, selection value lost) |
| **V2.1-final (this run)** | **native depth (A1)** | **0.765 ± 0.010** |

Read strictly as the pre-registered *before/after* narrative (feasibility §4.7):
the fractional-action final model executes at native NEH depths **without** the
V2 native-arm collapse — the direct consistency check of the depth-independence
design goal — and its native-depth accuracy sits above both frozen V2 arms. This
is **not** a superiority claim: same cohort, development-informed, not powered
for that comparison, different encoder (full-pool probe) and policy generation.

## 6. Provenance and integrity

- Final probe: MD5 `6296d3bdfc35c3c29cef73905675a441`; sidecar
  `data/probes/final/classifier.sidecar.json` (internal split 120 train / 40 val,
  key-grouped; best epoch 5; internal-val acc 0.950 — a **selection metric on
  training-adjacent data, not a performance estimate**, spec §3).
- Final policy manifests: `results/final_model/seed{0,1,2}/run_manifest.json`
  (git head, config sha256 `941189317ff5…`, probe MD5, 160-embedding count,
  pool-wide validation protocol, best-val episode/reward per seed).
- All final artifacts SHA-256-pinned: `reports/FINAL_ARTIFACT_HASHES.md`
  (345 files) + machine-readable `results/final_artifact_hashes.json`.
- Per-step traces: `results/neh_dev_aware/seed{0,1,2}/{binary,ood}/traces.jsonl`
  — trace counts exact: 98×3 = 294 (binary) and 50×3 = 150 (OOD) per seed
  (asserted at run time).
- Refuse-to-rerun guard active on all eval outputs (feasibility §4.9); decision
  freeze: no coefficient, checkpoint, seed, or threshold was changed in response
  to these results.
- No writes outside `v21_finalization` (all output paths `_guard_out`-guarded;
  `neh_external_validation`, `v21_research`, frozen repo verified unwritten).
- Test suite: 78/78 green after all runs.

## 7. What this evaluation does NOT show (feasibility §4.8, restated)

No independent/confirmatory external generalization (NEH is development-informed —
the guarantee is spent); no superiority over V2; nothing about Normal-vs-disease
or 3-class use; nothing about vendors beyond the TowardPi↔Spectralis compound
shift; no clinical utility. A confirmatory endpoint still requires the
prospectively sealed, untouched, volumetric AMD-vs-DME cohort described in spec §3.

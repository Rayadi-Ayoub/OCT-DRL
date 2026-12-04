# V2.1 Finalization — Independent Scientific Review

Reviewer: independent subagent audit (did not produce the work under review).
Date: 2026-10-29. Workspace under review: `v21_finalization\` @ `7ed711f`.
Method: all headline numbers recomputed independently from primary artifacts
(raw `traces.jsonl`, per-run `run_manifest.json`/`val_history.csv`,
`aggregate_oof.json`) using `tools\tools\python.exe` (torch 2.14.1+cpu,
numpy 2.5.4); my own metric implementations (volume-level restart-meaned
argmax, Wilson z=1.95996, Mann–Whitney AUC, matched-K redrawn with an
independent `default_rng(42)` stream re-implementation, 1000 draws). Frozen
trees were read-only throughout; the only write from this review is this file.

---

## A. NEH binary evaluation recomputed from raw traces — VERIFIED

Source: `results\neh_dev_aware\seed{0,1,2}\{binary,ood}\traces.jsonl`.
Convention confirmed from traces (not from the summary): volume = statistical
unit; per-volume prediction = argmax of restart-meaned terminal probs
(truncated restarts contribute their forced classification); Wilson n = 98.

| quantity | recomputed | reported | verdict |
|---|---|---|---|
| n_volumes / n_traces per seed | 98 / 294 (98×3 exact) | 98 / 294 | MATCH |
| class split | 48 AMD / 50 DME | 48/50 | MATCH |
| accuracy seed0/1/2 | 0.7551 (74/98) / 0.7755 (76/98) / 0.7653 (75/98) | 0.7551/0.7755/0.7653 | MATCH (exact) |
| 3-seed mean±SD | 0.7653 ± 0.0102 | 0.7653 ± 0.0102 | MATCH |
| Wilson 95% CIs | [0.6614,0.8296] / [0.6834,0.8468] / [0.6724,0.8382] | identical | MATCH (to 1e-12) |
| balanced acc / AMD recall / DME recall | 0.7512/0.7721/0.7617; 0.5625/0.6042/0.5833; 0.94 all seeds | identical | MATCH |
| confusion matrices | [[27,21],[3,47]] / [[29,19],[3,47]] / [[28,20],[3,47]] | identical | MATCH |
| AUC (AMD+) | 0.9037/0.8775/0.8683 (mean 0.8832) | identical | MATCH |
| matched-K random (independent redraw) | 0.5971/0.5690/0.6024; mean K 2.83/2.21/2.42 | identical | MATCH (exact, bit-level) |
| Central-1 | acc 0.7449, AUC 0.9058 (all seeds) | identical | MATCH |
| per-episode secondary | 0.7279/0.7721/0.7483 | identical | MATCH |
| duplicate-SELECT / invalid-STOP totals | 3342/3221/4699 ; 569/695/648 | identical | MATCH |
| OOD: n=50, traces 150/seed | p_AMD mean 0.488/0.518/0.501; entropy 0.674/0.659/0.658 nats | identical | MATCH (exact) |

The matched-K baseline was the strongest test: my own re-implementation of
the frozen draw discipline (one `default_rng(42)` stream, volume → restart →
draw order, 1000 draws, empty-selection placeholder 0.5/0.0) reproduces the
reported per-seed accuracies to full printed precision — the stream order is
exactly as documented. "Near-max entropy" for OOD is accurate (0.658–0.674
vs ln 2 = 0.6931; means 95–97% of maximum). Trace counts 294+150 per seed
confirmed.

## B. M4 screen and selection-rule compliance — VERIFIED

Checked all 6 run directories (`results\runs\m4_kappa_k{0.1,0.3,1}__seed0__fold{0,1}__screen`):

- Every run: status `completed`, 3000/3000 episodes, seed 0, folds {0,1},
  exactly as sealed in `V21_FINALIZATION_PREREGISTRATION.md` §5.
- Each manifest's `best_val` equals the argmax of its own `val_history.csv`
  (6/6; CSV rounding at 1e-6, e.g. 11.737927 vs 11.737926706207585).
- Campaign summary and `m4_selection.json` arithmetic recomputed exactly:
  mean truncation κ=0.1: (0.4375+1.0)/2 = 0.71875; κ=0.3: 1.0; κ=1.0:
  (0.375+1.0)/2 = 0.6875 — **all > 0.25**, so rule (i) discards every point.
- Stop-on-failure path followed exactly: `status: screen_failed`,
  `selected: null`, and **no final-matrix runs exist** (only the 6 screen
  runs in `results\runs\`). Fallback to M1 per §7 activated.
- Budget: 18,000 episodes ≤ predeclared 93,000 ≤ hard stop 120,000.
- Precedence verified by timestamps: pre-registration committed
  2026-10-29T00:50:15Z; first M4 run started 01:05:35Z; selection 01:22:48Z;
  final-model spec committed 01:29:41Z; final fit started 02:22:50Z. The
  seal-before-run order holds at every step.

## C. M1 gate conclusion (from `v21_research` aggregates) — VERIFIED

Recomputed from the 60 per-run `run_metrics.json` (mean-of-run-rates
convention), cross-checked against `results\eval\aggregate\aggregate_oof.json`:

- G4 truncation 3-seed means: M0 0.2796 / **M1 0.2467** (per-seed 0.2569,
  0.2113, 0.2718) / M2 0.6654 / M3 0.7309. Only M1 ≤ 0.25.
- M1 premature-STOP 0.0685 ≤ 0.10 (G4 second clause passes).
- Aggregate matches the Phase-1 independent review on all gate-relevant
  numbers (M1 accuracy 0.9197±0.0303; coverage paired diff +0.0103 with
  CIs excluding 0). G1/G2/G3/G5 pass verdicts stand per the sealed Phase-1
  review (77/77 tests there; 78/78 re-run here, see D).
- **Confirmed: M1 is the only Phase-1 arm passing all five gates.** Caveat
  (already flagged by the Phase-1 review, carried forward here): the G4 pass
  is razor-thin (0.2467 vs 0.25; per-seed spread 0.211–0.272). See G-4.

## D. Final-fit compliance and artifact pinning — VERIFIED (one minor doc fix)

- Probe trained on the development pool only: sidecar train list = 120
  volumes + 40 key-grouped internal-val volumes = exactly the 160-volume CV
  pool (`data\cv_folds_v21.csv`: 130 `train` + 30 `val`, zero `test` rows;
  no NEH names anywhere in the split lists). No test/NEH leakage path found.
- Probe MD5 recomputed: `6296d3bdfc35c3c29cef73905675a441` — matches the
  sidecar, all three final run manifests, and the NEH eval manifests.
- Internal-val acc 0.950 (epoch 5) is documented in the sidecar, the spec §2,
  and the final report §2 as a selection metric, **not** a performance
  estimate. Wording is binding and correct.
- Final fit: 3 seeds × 5000/5000 episodes, all `completed`, attempt 1;
  `best_val` equals argmax of each `val_history.csv` (3/3); checkpoint =
  best-validation-reward per spec §2; seed0 `ckpt_best.pt` SHA-256 matches
  the NEH eval manifest (`e0490b64…`).
- Hash pinning: `results\final_artifact_hashes.json` = 345 entries across 9
  sections; `reports\FINAL_ARTIFACT_HASHES.md` = 345 rows, **MD ≡ JSON, zero
  mismatches**. Independent SHA-256 spot-check of 10 spread artifacts
  (probe, probe manifest, pool embedding AMD4201, pool CSV, final_val CSV,
  seed1 ckpt_best, NEH embeddings manifest, NEH_DME26, NEH_NORM46,
  eval script): **10/10 match**.
- Test suite re-run by this reviewer (cache/bytecode writes disabled):
  **78/78 passed**, including the protected-paths guard (which also proves
  my own run wrote nothing to protected trees).
- Minor finding D-1 (documentation, not conduct): the run manifests'
  `val_protocol` string says "greedy masked rollouts over ALL 160 pool
  volumes", but the env filters to labeled rows
  (`oct_navigation_env_v21.py:158`), so the validation schedule actually
  covers the **83 labeled** pool volumes (`val_history.csv` n_volumes = 83).
  This is the only sensible choice (the reward is label-dependent), but the
  manifest string overstates coverage. See correction C2 below.
- Note (informational): final-fit manifests record `git_dirty: true` (fit
  outputs were uncommitted at run time; committed afterwards in `ef40172`).
  Tree is clean now; no integrity impact.

## E. NEH re-encoding claim — VERIFIED

- `data\embeddings_neh_final\` holds 148 volumes (98 binary + 50 OOD) +
  manifest. All 148 depths match
  `neh_external_validation\data\native_depth_map.json` exactly (range 17–73,
  0 mismatches; `native_depth_npz` agrees too).
- Spot-check of 3 volumes (NEH_AMD01, NEH_DME26, NEH_NORM46): new embeddings
  differ substantially from the frozen-V2 cache
  (`neh_external_validation\data\embeddings_neh\native\`) at identical shapes
  (max |Δ| = 29.6 / 9.9 / 19.5 over 512-d features) — genuinely re-encoded,
  not copied. Per-file SHA-256 matches the manifest; labels consistent
  (0/1/0) with the cohort CSVs.

## F. Protection re-verification — VERIFIED

- Frozen repo `workspace\workspace\oct-drl`: HEAD =
  `c7527318af37c6a2b029e8989b71a6a2c4e03807`, branch `v2/final-snapshot`;
  `git status --porcelain` shows exactly the 9 known untracked paths
  (`data/embeddings_v2/`, `data/raw_current_figshare_release/`,
  `reports/DATASET_DOWNLOAD_MANIFEST.md`, `requirements-lock.txt`,
  `results/5d_adaptivity/`, `results/archive_entries_2026-10-19.txt`,
  `results/final_test/`, `results/metadata_recovered_original_backup.csv`,
  `runs/`) and zero tracked modifications.
- Frozen V2 probe `checkpoints/v2/classifier.pt` MD5 =
  `9fd5392341f14204cb4a7b10e7047af9`. MATCH.
- `v21_research`: clean working tree at `a046f81`; history is sequential and
  in pre-registered order (seal → implementation → probes → pilot → addendum
  A1 → driver → eval harness → campaign → report → independent review); no
  post-result protocol/test/eval edits.
- `neh_external_validation`: 5,151 files (excl. caches), newest mtime
  2026-10-26 — count matches the Phase-1 review's record, nothing touched
  after finalization began. `v21_planning`: 12 files, newest mtime
  2026-10-26. MATCH.
- Limitation (inherited, disclosed in the Phase-1 review): no pre-work
  baseline hashes exist for the NEH/planning trees, so their protection
  evidence is mtime+count based; the Phase-1 review recorded spot hashes but
  without filenames, so they are not re-checkable. Git-verified protection
  exists only for the frozen repo and `v21_research`. Acceptable, but record
  path-keyed hashes going forward.

## G. Consistency sweep of the final reports — CONSISTENT, minor corrections

Verified against primary artifacts: V2 TEST 0.825±0.137 (14/19/19 of 21,
traced to the frozen repo's `v2_final_test_results.md`); V2.1 CV 0.920±0.030,
AMD recall 0.939 / DME recall 0.892 / truncation 0.247 / IR 0.047 (all match
`aggregate_oof.json`); NEH 0.765±0.010 with matched-K margins +0.158/+0.207/
+0.163 (report rounds to +0.16…+0.21 — fine); frozen-V2 NEH arms 0.602±0.020
native / 0.680±0.048 resampled (match the NEH report); "effective n = 69
patients / ~8 unidentifiable fellow-eye pairs" (matches the grouping audit:
69 exact, ≈8.3 expected straddle pairs); Duke Srinivasan page live (HTTP 200
re-verified today); "345 artifacts" exact; "78/78" reproduced.

Epistemic labeling is sound: the NEH evaluation is labeled development-aware
in the summary JSON, the eval report (binding label), and the final report;
the "independent final test: not yet measured" statement is prominent and
exact; OOD is never given an accuracy. **No confirmatory-overclaim found.**

Corrections required (all documentation-level; no number changes):

- **C1 (dates).** `V21_FINALIZATION_PREREGISTRATION.md` and
  `V21_FINAL_MODEL_SPEC.md` state "Sealed: 2026-10-27", and
  `V21_FINAL_REPORT.md` is dated "2026-10-27", but the git record shows all
  three were committed 2026-10-29 (00:50Z / 01:29Z / 03:03Z respectively),
  and all runs are 2026-10-29. The seal-before-run *ordering* is verified
  intact (B), but the stated calendar dates are factually wrong. Fix the
  dates or add a one-line erratum in each document.
- **C2 (manifest wording, D-1).** Correct the `val_protocol` string in the
  three `results\final_model\seed*\run_manifest.json` (and the matching
  docstring in `scripts\train_final.py`) from "ALL 160 pool volumes" to "the
  83 labeled pool volumes (env restricts to labeled rows; reward is
  label-dependent)". Note: these manifests are SHA-256-pinned; correcting
  them requires re-pinning those entries in `FINAL_ARTIFACT_HASHES.md` /
  `final_artifact_hashes.json` with an erratum note, or leaving the files
  untouched and documenting the correction in the reports only. The latter
  preserves the pin chain and is acceptable.
- **C3 (strength of language).** Final report §1: "proving the terminal −κ·k
  term alone cannot counteract…" — the M4 screen is seed-0 × 2 folds × 3000
  eps; "proving" overstates a bounded screen. Suggest "demonstrating on the
  pre-registered screen". Similarly §3(d) "clamped-jump degeneracy absent"
  while 3.3% of movement steps clip — the eval report's own verdict ("low
  but not exactly 0") is the precise statement; align the final report to it
  (the parenthetical quantification already present makes this a one-word
  fix).
- **C4 (carry forward the G4 margin caveat).** The final report's
  limitations (§5) should restate that M1's G4 pass margin is 0.003
  (0.2467 vs 0.25, per-seed 0.211–0.272) — the Phase-1 independent review
  explicitly required honest reporting of this; it is currently absent from
  the final report.

Advisory (no correction needed): the final report's forward reference to this
review file (`reports/V21_FINALIZATION_REVIEW.md`) is satisfied by the
present document.

## Final verdict

**APPROVE-WITH-CORRECTIONS.**

Every claimed number in the finalization chain (A–F) reproduces from primary
artifacts, several to full floating-point precision; the sealed rules were
followed exactly, including the stop-on-failure path; protections hold under
re-verification; and the epistemic framing never crosses into confirmatory
claims. The required corrections (C1–C4) are documentation-level: two date
errata, one manifest-wording correction (or documented erratum), two language
softenings, and one carried-forward caveat. None alters any result.

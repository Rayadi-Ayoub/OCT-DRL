# Phase 5C-B1 Addendum — Matched Baselines, Incomplete Cohorts, Random References

**Status: FROZEN, 2026-10-22**

This addendum supplements the frozen Phase 5C-B1 validation gates
(`reports/05c_b1_validation_gates.md`, frozen at commit `3243079`). It freezes
the formulas that B1 recorded as "formula-frozen" but did not write down
(B1 §3: "Unavailable on val (recorded, not invented)"). The B1 document itself
is **not** modified; nothing here changes any B1 gate, threshold, or level.

Frozen infrastructure context: Phase 5C-B2 reproducible training/validation
infrastructure, commit `09a9f3e`.

**TEST remains completely sealed. Nothing in this addendum touches the test
split, and no test-derived quantity is used anywhere.**

---

## Addendum A1 — Incomplete diagnostic cohorts

B1 diagnostic gates always use the full validation denominators:

- accuracy **/18**
- AMD recall **/12**
- DME recall **/6**

A volume with zero valid diagnostic restarts (`volume_pred = None` under the
zero-select invariant) has **no fabricated prediction** and **counts as
incorrect** for all gate calculations. Unevaluable volumes are **never**
dropped from the gate denominator. `diagnostic_complete == False` implies
**automatic Level-1 failure (R1)**. Subset accuracy over evaluable volumes may
be reported descriptively only and must be explicitly labeled
**non-gate-bearing**. Predicted-class counts remain out of the full 18-volume
cohort. Existing zero-select environment semantics are unchanged.

---

## Addendum A2 — Selection-matched Random-K baseline

(B1 §12 bar, §10 composite degeneracy rule, §15 Level 3.)

For each agent restart (v, r): **K_vr = that restart's actual `n_selected`**
from the validation trace. The matching primitive is the **count K**, not
SelectionRatio.

For each of exactly **N_BASELINE_DRAWS = 1,000** Monte Carlo draws:

- sample K_vr distinct B-scan indices uniformly **without replacement** from
  the actual N_v slices of that volume;
- compute **selected-lesion coverage** post-hoc as
  `min(1, Σ burden[drawn] / B_v)` from the index-aligned burden vector in the
  volume's embedding file;
- **B_v = 0 → coverage undefined, excluded** per existing environment/harness
  semantics;
- K_vr = 0 draws yield coverage **0.0** for labeled volumes (an empty
  selection covers nothing); they are not skipped.

Aggregation:

**1,000 draws → restart mean → volume mean over the 3 restarts → cohort mean
over the 18 volumes.**

The B1 §10/§12 "selection-matched Random-K bar" **is** that cohort mean.

**BASELINE_SEED = 42** is a fixed, non-tunable evaluation constant,
independent of the training seed and val_seed (matching the Phase 4 Random-1
convention: 1,000 reps, seed 42). Monte Carlo draws are **reference
simulations, not biological or statistical samples**; the volume remains the
sole statistical unit.

---

## Addendum A3 — Inspection-matched Random-M baseline

(B1 §13, §10 composite degeneracy rule, §15 Level 4 context.)

**This baseline is matched ONLY on the inspection budget M/N.** It is not a
random-action policy under the same schedule, and it is **not** a two-stage
M→K sampler: sampling K scans from a uniformly sampled M-set yields a marginal
uniform K-subset of the volume (`P(S=s) = C(N−K,M−K) / [C(N,M)·C(M,K)] =
1/C(N,K)`), which would make it an exact, redundant copy of A2. That two-stage
procedure was identified and **rejected** before freezing.

For each agent restart (v, r), define **M_vr = `n_unique_visited`** from the
trace (M_vr ≥ 1 always, since the start position is visited).

For each of exactly **N_BASELINE_DRAWS = 1,000** Monte Carlo draws, using the
BASELINE_SEED = 42 stream in fixed (volume, restart, draw) order:

1. sample the inspected set **I_d**: M_vr distinct B-scans uniformly without
   replacement from the volume's actual N_v slices;
2. compute the diagnostic probability vector from **all** M_vr inspected
   embeddings:

   ```
   g_d = mean(emb_v[I_d])
   p_d = softmax(frozen_classifier(g_d))
   ```

   using the same frozen classifier probe as the validation harness;
3. compute the post-hoc **inspection coverage**

   ```
   inspection_coverage_d = min(1, Σ burden[I_d] / B_v)
   ```

   (B_v = 0 → undefined, excluded per existing semantics).
   **inspection_coverage is coverage of the INSPECTED set and is NOT
   selected-lesion coverage from A2.** The two quantities are reported under
   distinct names and are never interchanged.

Probability aggregation:

**1,000 draw probability vectors → restart mean probability vector
(arithmetic mean of the p_d; never majority-vote of argmax labels) → mean of
the available restart probability vectors within the volume → one
`volume_pred = argmax`.**

Cohort diagnostic metrics are computed at **volume level only**, with full
denominators **/18, /12, /6**. Because M_vr ≥ 1, a baseline representation
always exists; should one ever be unavailable, the volume counts as incorrect
under A1.

This baseline answers: *"At the same amount of OCT data inspected, how much
diagnostic information would uniform random inspection provide?"*

Required disclosures and roles:

- **A3 matches the inspection budget M/N only.** A2 remains the separate
  selection-budget baseline (matched on K/N).
- **A2 is the sole source of the §10/§12 selected-coverage bar.**
- **Lower InspectionRatio versus A3 is not an advantage**, because
  InspectionRatio is matched by construction. Level-4 efficiency ranking among
  learned configurations still prefers lower InspectionRatio within similar
  diagnostic performance; A3 contextualizes diagnostic/coverage performance at
  that budget.
- The B1 §10 phrase "no efficiency advantage over the InspectionRatio-matched
  baseline" is operationalized as: *"no diagnostic advantage over the
  inspection-matched Random-M baseline at the agent's own inspection budget."*
- **Procedural asymmetry, disclosed:** Random-M uses a pool-all-inspected
  inference procedure (mean of all M inspected embeddings), whereas the
  learned policy diagnoses from its K *selected* embeddings. This asymmetry
  must be stated wherever the comparison is reported.
- **No improvement guarantee:** nothing in this addendum claims that pooling M
  random scans is guaranteed to improve diagnostic accuracy; Random-M is a
  reference distribution, not a performance bound.

---

## Random-policy revisit reference (B1 §9) — separate from A3

A uniform-random-**action** policy is executed in the environment under the
exact frozen validation schedule (volume_idx, restart_id, reset_seed,
start_pos). At every environment step it samples uniformly from the complete
discrete 8-action set:

**{−32, −8, −1, +1, +8, +32, SELECT, STOP}**

Environment semantics are unchanged: invalid STOP remains invalid (no
termination, penalty applied), duplicate SELECT semantics unchanged, boundary
handling unchanged, truncation remains truncation.

This reference is **descriptive context only** for §9
(`n_revisits/n_steps`, frozen restart-level denominator). It uses a separate
fixed, non-tunable seed **RANDOM_POLICY_SEED = 43**, independent of
BASELINE_SEED = 42, the training seed, and val_seed — so changes in the
number or order of A2/A3 Monte Carlo draws cannot alter the revisit reference.

The absolute frozen revisit thresholds remain the only triggers:

- **> 0.20 = warning**
- **> 1/3 = severe**

The random-policy reference does not modify these gates, and it is **not**
the InspectionRatio-matched baseline.

---

## Addendum A4 — Deferred adaptivity claim

B1 §14A adaptivity claims remain **disabled** until the controlled
identical-start evaluation schedule required by frozen B1 is implemented and
tested. Training and screening may proceed without making that claim;
"adaptive acquisition policy" wording per B1 §14 remains unavailable. §14B
remains governed by its already frozen matched-random protocol (per-volume
n_selected matching, 1,000 draws, fixed seed).

---

## Frozen constants

```
BASELINE_SEED      = 42     # A2/A3 Monte Carlo draws
RANDOM_POLICY_SEED = 43     # §9 random-action revisit reference
N_BASELINE_DRAWS   = 1000
```

All three are fixed, non-tunable evaluation constants, recorded in every
baseline output artifact; none is exposed as a CLI tuning knob.

---

## Mathematical definitions

- **A2 Random-K coverage** (restart (v,r); draw d = 1…1000):

  ```
  S_d ~ UniformWithoutReplacement({0,…,N_v−1}, K_vr)
  cov_{v,r,d} = min(1, Σ_{i ∈ S_d} burden_v[i] / B_v)   (undefined if B_v = 0)
  cov̄_{v,r}   = (1/1000) Σ_d cov_{v,r,d}
  cov̄_v       = (1/3) Σ_r cov̄_{v,r}
  bar         = mean of cov̄_v over volumes with B_v > 0     ← §10/§12 bar
  ```

- **A3 Random-M diagnosis and inspection coverage:**

  ```
  I_d ~ UniformWithoutReplacement({0,…,N_v−1}, M_vr)
  p_d = softmax(frozen_classifier(mean(emb_v[I_d])))
  restart_probs_vr = (1/1000) Σ_d p_d
  volume_probs_v   = mean of available restart_probs_vr over the 3 restarts
  volume_pred_v    = argmax(volume_probs_v)   (None only if all restarts None)
  inspection_coverage_d = min(1, Σ_{i ∈ I_d} burden_v[i] / B_v)
  ```

- **Cohort diagnostic metrics (both agent and A3 baseline):** volume-level
  predictions only; accuracy /18, AMD recall /12, DME recall /6; unavailable
  predictions count as incorrect (A1).

- **Rejected redundancy (recorded for the audit trail):** for I a uniform
  M-subset and S a uniform K-subset of I,
  `P(S=s) = C(N−K,M−K) / [C(N,M)·C(M,K)] = 1/C(N,K)` — the two-stage sampler
  collapses exactly to A2's sampler; it is not used anywhere in this addendum.

---

## Final baseline output schema

```
{
  "baseline_seed": 42,
  "random_policy_seed": 43,
  "n_draws": 1000,
  "source_traces": "<val_traces_epXXXX.jsonl filename>",
  "split": "val.csv",
  "classifier": {"path": "<...>", "md5": "<hex>"},
  "per_restart": [ { "volume_idx", "volume_id", "restart_id",
                     "K_vr", "M_vr",
                     "random_k_coverage_mean",            # A2
                     "inspection_coverage_mean",          # A3 (INSPECTED set)
                     "inspection_matched_probs_mean",     # A3 (M>=1: defined)
                     "inspection_matched_pred"            # argmax of probs_mean
                   }, ... ],                              # 54 records
  "per_volume":  [ { "volume_idx", "volume_id", "true_label",
                     "random_k_coverage_mean",
                     "inspection_coverage_mean",
                     "inspection_matched_volume_probs",
                     "inspection_matched_volume_pred"      # None -> incorrect (A1)
                   }, ... ],                              # 18 records
  "cohort": {
    "random_k_coverage_bar",                             # A2 — sole §10/§12 bar
    "inspection_matched_accuracy",                       # /18
    "inspection_matched_amd_recall",                     # /12
    "inspection_matched_dme_recall",                     # /6
    "inspection_coverage_mean",
    "n_volumes", "n_coverage_defined"
  },
  "random_action_reference": {                           # §9, descriptive only
    "revisit_rate", "n_revisits_total", "n_steps_total",
    "inspection_ratio_mean"
  }
}
```

---

## Classifier recording requirement

A3's diagnostic leg requires the **frozen classifier** (the same probe the
validation harness uses). It must be passed explicitly as a path/argument,
never defaulted implicitly, and recorded in every baseline output artifact as
`classifier: {"path", "md5"}` so the baseline is auditable against the exact
frozen probe.

## Data discipline

- **Burden is post-hoc only** — loaded from the volumes' `.emb.pt` files for
  baseline evaluation; it never enters any observation or policy state.
- **Volume is the statistical unit** — draws → restart → volume → cohort; no
  pseudoreplication from B-scans, restarts, or Monte Carlo draws.
- **TEST sealing** — baselines consume saved validation traces and val-only
  embedding files; non-`val.csv` split names are rejected before reading; the
  test split is never inspected.
- **Determinism** — a single `np.random.default_rng(BASELINE_SEED)` stream for
  A2/A3 consumed in fixed (volume, restart, draw) order, and a separate
  `np.random.default_rng(RANDOM_POLICY_SEED)` stream for the revisit
  reference.
- **No environment or policy mutation** — baseline computation never modifies
  RL policy or environment state; the random-action reference uses the
  existing environment read-only with unchanged semantics.

---

## Implementation plan (NOT yet implemented)

Implementation has **NOT** yet occurred. When approved, it will consist
exactly of:

- **NEW `src/training/baselines.py`** — validation-only; rejects non-`val.csv`
  split names before reading; deterministic per the frozen constants; burden
  post-hoc only; never modifies policy or environment state.
- **NEW `tests/test_matched_baselines.py`** — hermetic synthetic fixtures;
  tests for determinism, K/M matching, without-replacement bounds on variable
  depths, coverage parity with env semantics, B_v=0 exclusion, probability-mean
  aggregation (no majority voting), K=0/M≥1 asymmetry, restart→volume→cohort
  aggregation without pseudoreplication, split-name rejection before reading,
  seed separation between BASELINE_SEED and RANDOM_POLICY_SEED streams,
  classifier path/MD5 recording, schema conformance, and a regression test
  pinning the two-stage M→K sampling redundancy identity.

No changes are planned or permitted to:

- `reports/05c_b1_validation_gates.md` (frozen at `3243079`)
- `src/env/oct_navigation_env.py`
- `src/training/train_rl.py`
- `src/training/validation.py`

---

## Verdict

**ADDENDUM FROZEN — READY FOR IMPLEMENTATION OF `baselines.py` ON EXPLICIT
APPROVAL ONLY.**

This addendum freezes evaluation formulas and references only. It does not
authorize training, screening, finalist selection, or any claim about Reward
V2 efficacy.

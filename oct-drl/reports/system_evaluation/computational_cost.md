# System Evaluation — Computational Cost

**Status: descriptive measurement report, validation cohort only. FINAL TEST is
closed and was not touched by this evaluation.**

This report records the computational-cost dimension of the system evaluation:
per-method scan-usage and inference cost, memory footprint, model sizes, and a
direct full_volume-vs-DRL accounting. It changes no artifact, no methodology,
and no source code. Latency, robustness, safety, and monetary figures are
additional evaluation dimensions; they do not alter the project's scientific
objective (adaptive OCT scan analysis) and no adaptivity or
diagnostic-superiority claim is made here or anywhere else.

**Source artifacts (all numbers below are quoted or directly derived from
these; nothing else was measured for this report):**

- `results/system_evaluation/computational_cost.csv` (per-run rows,
  7 methods × 18 volumes)
- `results/system_evaluation/computational_cost.json` (protocol, hardware,
  per-method aggregates, `full_vs_drl` analysis, model sizes)
- `results/system_evaluation/latency_summary.json` (latency-benchmark
  protocol, seeds, and the architecture microbenchmark used for the encoder
  cost figure)

## 1. Measurement protocol and hardware

### 1.1 Hardware (valid only for this host)

All values are from `computational_cost.json → hardware` and are identical in
`latency_summary.json → hardware_info`:

| Item | Recorded value |
|---|---|
| CPU | `AMD64 Family 25 Model 97 Stepping 2, AuthenticAMD` (AMD Ryzen 7 7700 class), 8 physical / 16 logical cores |
| RAM | 63.12 GB |
| GPU | none (`gpu_model: null`, `cuda_available: false`) |
| OS | Windows 2022Server (10.0.20348) |
| Python / torch | 3.12.10 / 2.14.1+cpu (8 torch threads) |
| Measurement device | `cpu` |

**All latency, memory, and cost values in this report are valid only for this
CPU-only host.** They are not transferable to GPU deployments or other
hardware.

### 1.2 Cohort and methods

From `computational_cost.json → protocol`:

- **Cohort:** the 18 labeled validation volumes (`val.csv`, fixed CSV order):
  AMD0803, AMD1501, AMD2101, AMD2102, AMD2402, AMD2701, AMD2902, AMD3202,
  AMD3302, AMD3303, AMD3602, AMD3702, DME0601, DME0702, DME1001, DME1401,
  DME2501, DME3201 (12 AMD, 6 DME). The closed TEST cohort was not read.
- **Methods (7):** `full_volume`, `random_k`, `uniform_k`, `central_k`,
  `drl_C4-S1`, `drl_C4-S2`, `drl_C4-S3`. The three C4 seeds are equal
  training replicates of the frozen final configuration; none was selected
  or dropped.
- **Matched-K definition:** `K_v = max(1, ceil(mean unique selected count
  over restarts))` from C4-S1's frozen validation trace
  (`runs/5c_level6/C4_step_high/seed1/val_traces_ep3000.jsonl`), fallback
  K = 1; identical to `latency_eval.py`. Resulting K is 1 for 14 volumes and
  2 for 4 volumes (AMD1501, AMD2402, AMD3302, AMD3303).
- **Environment (Reward V2, frozen):** w_clinical 1.0, w_lesion 2.0,
  step_cost 0.02, revisit_pen 0.05, w_terminal 1.0, invalid_pen 0.05,
  evidence_noise 0.0, max_steps 64.

### 1.3 Repetitions and seeds

Two related but distinct measurements are involved:

- **Latency benchmark** (`latency_summary.json → protocol`, `seeds`):
  10 warm-up + 50 measured runs per method × volume (900 measured rows per
  method); `random_k` base seed 20261 with per-volume seed
  `RANDOM_K_SEED + volume_idx`; DRL reset seed 4502 with fixed
  `start_pos = N // 2` (the §14A controlled stratum R2, start_fraction 0.50),
  making DRL episodes deterministic per volume; architecture microbenchmark
  torch seed 7.
- **Computational-cost measurement** (`computational_cost.json → protocol`):
  1 warm-up pass + 5 measured runs per method × volume; the reported total
  inference time is the **median over the measured runs**; scan counts, peak
  RSS, and segment timings come from the first measured run ("representative
  run"). Same seeds as above (random_k base 20261; DRL reset seed 4502,
  start N // 2).

### 1.4 Frozen artifact identities

From `computational_cost.json → model_sizes` / `protocol.classifier_md5`
(also `latency_summary.json → frozen_artifacts`):

- Probe classifier `checkpoints/classifier.pt`, MD5
  `76b468f6c7690f2669bb39de64f77fcd`.
- C4-S1 `runs/5c_level6/C4_step_high/seed1/checkpoints/agent_ep3000.pt`
  (episode 3000, SHA-256 `7dd9c569…5b7609`).
- C4-S2 `runs/5c_level6/C4_step_high/seed2/checkpoints/agent_ep4500.pt`
  (episode 4500, SHA-256 `cdd78445…c28d00`).
- C4-S3 `runs/5c_level6/C4_step_high/seed3/checkpoints/agent_ep4000.pt`
  (episode 4000, SHA-256 `b4bc1724…0479ef`).

## 2. Per-method cost table

Means over the 18 validation volumes, from `computational_cost.json →
per_method` (per-volume rows in `computational_cost.csv`). "Inference ms" is
the median total inference time over the 5 measured runs of the
representative protocol; both mean and median of the per-volume medians are
shown because DRL has rare truncation outliers (note below the table). Peak RAM is the
**per-process delta** of the peak RSS monitor minus RSS immediately before
the representative run (`protocol.csv_peak_rss_mb`); peak GPU is null because
the host has no CUDA device (`peak_gpu_note`).

| Method | Visited scans | Selected scans | InspectionRatio | SelectionRatio | ScanReduction (%) | Inference ms (mean / median) | Peak RAM delta MB (mean / max) | Peak GPU |
|---|---|---|---|---|---|---|---|---|
| full_volume | 512.00 | 512.00 | 1.0000 | 1.0000 | 0.000 | 1.073 / 1.050 | 0.024 / 0.082 | null |
| random_k | 1.222 | 1.222 | 0.00239 | 0.00239 | 99.761 | 0.870 / 0.849 | 0.020 / 0.020 | null |
| uniform_k | 1.222 | 1.222 | 0.00239 | 0.00239 | 99.761 | 0.830 / 0.784 | 0.020 / 0.020 | null |
| central_k | 1.222 | 1.222 | 0.00239 | 0.00239 | 99.761 | 0.870 / 0.824 | 0.020 / 0.020 | null |
| drl_C4-S1 | 1.833 | 1.000 | 0.00358 | 0.00195 | 99.642 | 3.234 / 1.818 | 0.024 / 0.082 | null |
| drl_C4-S2 | 1.667 | 0.944 | 0.00326 | 0.00184 | 99.674 | 3.206 / 1.849 | 0.020 / 0.020 | null |
| drl_C4-S3 | 1.333 | 0.889 | 0.00260 | 0.00174 | 99.740 | 3.774 / 1.798 | 0.020 / 0.020 | null |

SelectionRatio = mean selected scans / 512, derived from the same artifact
fields. Absolute peak RSS stayed in a narrow band of ≈ 303.3–304.7 MB across
all methods (`peak_rss_absolute_mb_max` per method), so per-pass incremental
memory is negligible (≤ 0.082 MB) for every method on this host.

Notes on the DRL rows: mean visited > mean selected because navigation can
visit a scan without SELECTing it; three volumes show zero-select truncations
(C4-S1 AMD3702; C4-S2 AMD3702; C4-S3 AMD2101 and AMD3702 — per-run CSV,
`termination_type = truncated`), which produce ≈ 18–20 ms episodes dominated
by decision-network forwards and inflate the DRL means relative to the
medians. The latency benchmark recorded 200 such zero-select runs across its
900 DRL measured rows per seed (`latency_summary.json → notes`).

## 3. Model sizes

From `computational_cost.json → model_sizes`:

| Artifact | File bytes | Parameters | Identity |
|---|---|---|---|
| Probe classifier `checkpoints/classifier.pt` | 45,024,205 | 65,922 | MD5 `76b468f6c7690f2669bb39de64f77fcd` |
| C4-S1 `agent_ep3000.pt` | 5,376,401 | 335,113 (Q network) | SHA-256 `7dd9c569…5b7609` |
| C4-S2 `agent_ep4500.pt` | 5,376,401 | 335,113 (Q network) | SHA-256 `cdd78445…c28d00` |
| C4-S3 `agent_ep4000.pt` | 5,376,401 | 335,113 (Q network) | SHA-256 `b4bc1724…0479ef` |
| ResNet18 B-scan encoder | n/a | 11,170,240 | torchvision IMAGENET1K_V1 artifact (conv1 averaged to one OCT channel); no project checkpoint exists, so only the parameter count is reported |

Each C4 checkpoint holds the frozen dueling-double-DQN state (keys: episode,
eps, meta, opt, q, steps, target). Q-network architecture comparison
(`model_sizes.qnet_vs_dueling`, state_dim 1042):

| Architecture | Parameters |
|---|---|
| QNet | 334,856 |
| DuelingQNet (deployed in C4) | 335,113 (+257 over QNet) |

The trained checkpoints exist only for the frozen dueling-double C4
configuration; Double DQN differs from DQN only in the training target, so
inference cost is identical (`latency_summary.json →
architecture_microbenchmark.notes`).

## 4. full_volume vs DRL: the honest accounting (outcome C)

From `computational_cost.json → full_vs_drl`:

| Quantity | Value |
|---|---|
| full_volume mean scans inspected | 512.0 |
| DRL mean scans inspected (3-seed mean) | 1.611 |
| DRL mean scans selected | 0.944 |
| Fewer scans inspected per volume | 510.39 |
| **Scan reduction vs full_volume** | **99.685%** |
| Embedding load ms: full_volume / DRL | 0.690 / 1.023 |
| Classifier ms: full_volume (1 forward) / DRL terminal | 0.427 / 0.119 |
| DRL decision-network overhead | 1.385 ms per volume |
| Gross saving | −0.947 ms |
| **Net latency effect (full − DRL)** | **−2.332 ms → `drl_slower_than_full_volume`** |

**Interpretation (reported plainly).** The DRL policy inspects on average
≈ 1.6 of the 512 B-scans per volume — a ≈ 99.69% scan reduction — **but on
this precomputed-embedding host it is net slower than full_volume**. The
reason is structural, not a defect of the measurement: embeddings are frozen
precomputed artifacts, so every method pays one whole-file embedding load per
volume regardless of how many scans it inspects (DRL in fact pays slightly
more, 1.023 ms vs 0.690 ms, because the load happens inside `env.reset`), and
no ResNet18 encoding cost is incurred by any method at inference time. The
scan-level saving therefore cannot materialize as a compute saving here,
while the DRL policy adds a real decision-network overhead of ≈ 1.385 ms per
volume. The net effect is −2.332 ms in DRL's disfavor. Faster, similar, and
slower were all scientifically valid outcomes of this evaluation; the
measured outcome is **slower**.

The saving would materialize only in a deployment that encodes B-scans **on
demand**, where each skipped scan saves one ResNet18 forward. That encoder
cost is not re-measured in the cost experiment (frozen embeddings) but is
quantified by the latency microbenchmark artifact
(`latency_summary.json → architecture_microbenchmark.BScanEncoder_ResNet18`):
**mean 15.59 ms per single-scan forward** (median 14.64 ms, p95 20.69 ms;
n = 1000 measured forwards, batch 1, CPU, input 1×1×224×224, torch seed 7).
At ≈ 15.6 ms per skipped scan, the ≈ 510 skipped scans per volume would dwarf
the ≈ 1.4 ms decision overhead many times over in an encode-on-demand
setting; on the present host, that trade cannot be realized, and this report
claims nothing beyond the measured configuration.

## 5. CPU utilization samples (descriptive only)

From `computational_cost.json → cpu_utilization`: system-wide
`psutil.cpu_percent(interval=None)` sampled immediately after one
representative pass each returned 0.0% for full_volume and 0.0% for DRL.
These are instantaneous system-wide samples taken between passes, carry no
inferential weight, and are recorded for completeness only.

## 6. Monetary cost — NOT estimated

`computational_cost.json → monetary_cost` is `null`, with the recorded note:
*"no reproducible price source exists for this measurement host; a monetary
estimate is deliberately omitted rather than fabricated."* This report
maintains that separation: everything above is **MEASURED** on the named
host; no **ESTIMATED** monetary figure is presented.

## 7. Scope and honesty constraints

- The final TEST is closed; this evaluation used the validation cohort only.
- The §14A adaptivity analysis was negative: adaptive acquisition was **not**
  demonstrated, and nothing here claims it. Efficiency of inspection (few
  scans visited/selected) is not adaptivity.
- No diagnostic-superiority claim: on the closed TEST cohort, Central-1 and
  inspection-matched Random-M also reached the diagnostic ceiling.
- C4-S1, C4-S2, C4-S3 are equal replicates; per-seed differences above are
  descriptive, not a ranking.
- All latency/cost values are valid only for the recorded CPU-only host
  (§1.1); a GPU or encode-on-demand deployment would require a new,
  clearly-labeled experiment.

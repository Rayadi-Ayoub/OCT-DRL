# System Evaluation — Inference Latency and Response Time

**Status: FROZEN measurement report.** This document reports the latency /
response-time dimension of the Phase-6 system evaluation for the frozen
C4 configuration. It changes no artifact, no methodology, and no source
code. All numbers below are traceable to
`results/system_evaluation/latency_results.csv` (6,300 measured rows) and
`results/system_evaluation/latency_summary.json`; figure paths are given
**relative to the repository root**. The final TEST is closed and was not
touched: the cohort here is validation-only (`data/splits/test.csv` is
never read by the measurement script).

## 1. Scope and artifacts

| Item | Value |
|---|---|
| Measurement script | `experiments/system_evaluation/latency_eval.py` |
| Raw measurements | `results/system_evaluation/latency_results.csv` (7 methods × 18 volumes × 50 measured runs = 6,300 rows) |
| Summary statistics | `results/system_evaluation/latency_summary.json` |
| Figures (repo-root-relative) | `results/system_evaluation/figures/latency_per_volume_by_method.png`, `results/system_evaluation/figures/drl_latency_components.png` |
| Frozen classifier | `checkpoints/classifier.pt`, MD5 `76b468f6c7690f2669bb39de64f77fcd` |
| Frozen policies | C4-S1 `agent_ep3000.pt` (SHA-256 `7dd9c569…f5b7609`), C4-S2 `agent_ep4500.pt` (`cdd78445…c0b28d00`), C4-S3 `agent_ep4000.pt` (`b4bc1724…e0479ef`) — all DuelingQNet, 335,113 parameters |
| Matched-K trace | `runs/5c_level6/C4_step_high/seed1/val_traces_ep3000.jsonl` |

(Source: `latency_summary.json` → `frozen_artifacts`, `run_counts`.)

## 2. Hardware and protocol

### 2.1 Hardware (validity boundary)

| Item | Value |
|---|---|
| CPU | AMD64 Family 25 Model 97 Stepping 2 (AMD Ryzen 7 7700 class), 8 physical / 16 logical cores |
| RAM | 63.12 GB |
| GPU | none (`cuda_available = false`) |
| OS | Windows Server 2022 (10.0.20348) |
| Python / torch | 3.12.10 / 2.14.1+cpu, `torch_threads = 8` |
| Measurement device | CPU only |

(Source: `latency_summary.json` → `hardware_info`.)

**All latency values in this report are valid only for this host.** They are
single-machine, CPU-only, single-batch measurements; no cross-hardware or
GPU claim is made or implied.

### 2.2 Protocol

- **Cohort:** the 18 labeled validation volumes in fixed CSV order
  (AMD0803, AMD1501, AMD2101, AMD2102, AMD2402, AMD2701, AMD2902, AMD3202,
  AMD3302, AMD3303, AMD3602, AMD3702, DME0601, DME0702, DME1001, DME1401,
  DME2501, DME3201). Validation-only; TEST was not read.
- **Runs:** **10 warm-up runs (discarded) + 50 measured runs** per
  (method, volume), i.e. 900 measured rows per method
  (`latency_summary.json` → `protocol`, `run_counts`).
- **Why warm-up matters:** first-touch costs (OS file-cache population for
  the per-volume `.emb.pt` embedding files, torch thread-pool and allocator
  initialization, lazy one-time allocations) inflate early iterations.
  The need is visible in the data: the all-runs maximum for `full_volume`
  is 48.92 ms against a p95 of 1.06 ms
  (`methods.full_volume.all_runs_total_latency.max_ms` / `.p95_ms`) — rare
  large outliers that a cold-start-sensitive mean would otherwise absorb.
  Discarding 10 warm-up runs per (method, volume) removes systematic
  first-touch inflation; residual outliers remain visible in the reported
  max/p95 columns rather than being hidden.
- **Determinism of the DRL condition:** every measured DRL run of a volume
  uses reset seed 4502 and start_pos = N//2 (identical to the §14A
  controlled middle stratum R2, start_fraction 0.50), so the greedy
  trajectory is fully deterministic and latency variance is not confounded
  by trajectory variance (`latency_summary.json` → `seeds`, `notes`).
- **Baseline seeds:** `random_k` base seed 20261, per-volume seed =
  base + volume_idx. Microbenchmark torch seed 7.
- **Matched K:** K per volume = max(1, ceil(mean unique selected count of
  C4-S1's frozen validation trace)), fallback K = 1; the realized K values
  are 1 or 2 per volume (mean visited ≈ 1.22 scans for the index baselines;
  `computational_cost.json` → `protocol.k_per_volume`, `per_method`).
- **Timing convention:** `common.synchronize()` brackets every timed
  region (a no-op on CPU, kept for discipline). CSV component cells are
  empty (`""`) where a component does not apply to a method — never 0.

## 3. Per-method latency

Statistics over the **18 per-volume mean total latencies** (the volume is
the statistical unit; 50 runs per volume are averaged first).
Source: `latency_summary.json` → `methods.<method>.per_volume_mean_total_latency`.

| Method | Mean (ms) | Median (ms) | Std (ms) | Min (ms) | Max (ms) | p95 (ms) |
|---|---|---|---|---|---|---|
| full_volume | 0.992 | 0.921 | 0.282 | 0.865 | 2.101 | 1.266 |
| random_k | 0.776 | 0.726 | 0.152 | 0.643 | 1.166 | 1.141 |
| uniform_k | 0.813 | 0.815 | 0.112 | 0.652 | 1.097 | 0.969 |
| central_k | 0.731 | 0.700 | 0.124 | 0.597 | 1.058 | 0.931 |
| drl_C4-S1 | 5.935 | 4.534 | 5.089 | 3.550 | 25.625 | 11.715 |
| drl_C4-S2 | 5.516 | 4.150 | 5.041 | 3.595 | 25.469 | 9.279 |
| drl_C4-S3 | 6.400 | 4.283 | 6.409 | 3.790 | 24.922 | 23.312 |

Derived metrics. Source: `latency_summary.json` → `methods.<method>.derived`.

| Method | LatencyPerVolume (ms) | Throughput (volumes/s) | LatencyPerVisitedScan (ms) | LatencyPerDecision (ms) |
|---|---|---|---|---|
| full_volume | 0.992 | 1008.1 | 0.00194 | — |
| random_k | 0.776 | 1287.9 | 0.684 | — |
| uniform_k | 0.813 | 1230.3 | 0.728 | — |
| central_k | 0.731 | 1367.9 | 0.649 | — |
| drl_C4-S1 | 5.935 | 168.5 | 3.745 | 0.848 |
| drl_C4-S2 | 5.516 | 181.3 | 3.768 | 0.852 |
| drl_C4-S3 | 6.400 | 156.2 | 4.382 | 0.906 |

Definitions (`latency_summary.json` → `notes`): LatencyPerVolume = mean of
per-volume mean total latencies; ThroughputVolumesPerSecond =
1000 / LatencyPerVolume; LatencyPerVisitedScan = mean over runs of
total_latency / visited_scans; LatencyPerDecision = mean over runs of
navigation_latency / n agent decisions (env steps), DRL only. The
full_volume per-visited-scan value is near zero because all 512 embeddings
are precomputed and pooled in one operation; it is not a per-scan encoding
cost (see §5 for the ResNet18 encoder cost that a deployment without
precomputed embeddings would pay per scan).

**Figure 1** (`results/system_evaluation/figures/latency_per_volume_by_method.png`,
repo-root-relative): per-method mean total latency bars with p95 markers,
on the same numbers as the table above.

## 4. DRL component breakdown (A–E)

Per-run components for the DRL methods (`latency_eval.py` docstring):

- **A — embedding loading:** pure `torch.load` of the volume's `.emb.pt`.
- **B — env init + reset:** env construction + `env.reset`, which includes
  the env-internal embedding reload (`env._load` at reset).
- **C — navigation:** all agent forward passes + `env.step` calls until
  termination/truncation, **including the frozen probe evaluations the env
  performs on SELECT/STOP for Reward V2** — the deployed inference path,
  not a measurement artifact.
- **D — classifier:** `_terminal_probs` on the selected evidence.
- **E — end-to-end:** independent outer timer around A–D; E = A+B+C+D holds.

The CSV/summary carry A+B combined in `embedding_latency_ms` (no separate
column exists for B); the pure A/B split is visualized in Figure 2.
Mean component latencies per C4 seed (source: `latency_summary.json` →
`methods.drl_C4-Sx.all_runs_*` `.mean_ms`):

| Component | C4-S1 (ms) | C4-S2 (ms) | C4-S3 (ms) |
|---|---|---|---|
| A+B embedding load + env init/reset | 3.160 | 3.032 | 3.122 |
| C navigation (decision loop) | 2.637 | 2.350 | 3.150 |
| D classifier (terminal) | 0.142 (n = 850) | 0.139 (n = 850) | 0.140 (n = 800) |
| **E end-to-end** | **5.935** | **5.516** | **6.400** |

**Figure 2** (`results/system_evaluation/figures/drl_latency_components.png`,
repo-root-relative): stacked A–D component bars per seed (means over runs).
In that figure, the pure deserialization segment A is the small bottom
segment (~0.6 ms) of the ~3.0–3.2 ms A+B block; the remainder is B (env
construction plus the env-internal reload). The exact A/B split is kept in
the figure only (`latency_summary.json` → `notes`); the table above
therefore reports A+B combined exactly.

**Zero-select truncations:** a DRL episode that truncates with zero
selections contributes no classifier latency (the empty pooled vector is
never classified); 200 runs are affected in total, hence the reduced D
sample counts above (850/850/800 of 900).

## 5. Architecture microbenchmark

Pure per-forward network cost, batch = 1, CPU, 50 warm-up + 1,000 measured
forwards, state_dim 1042, torch seed 7, randomly initialized networks
(forward latency depends on architecture, not weights).
Source: `latency_summary.json` → `architecture_microbenchmark`.

| Network | Input shape | Parameters | Mean (ms) | Median (ms) | p95 (ms) |
|---|---|---|---|---|---|
| QNet | [1, 1042] | 334,856 | 0.0839 | 0.0756 | 0.1174 |
| DuelingQNet | [1, 1042] | 335,113 | 0.1099 | 0.1121 | 0.1357 |
| VolumeClassifier | [1, 512] | 65,922 | 0.0396 | 0.0384 | 0.0467 |
| BScanEncoder ResNet18 | [1, 1, 224, 224] | 11,170,240 | 15.5886 | 14.6352 | 20.6907 |

Two binding notes (`architecture_microbenchmark.notes`):

1. **Double DQN is a training-only difference.** It differs from DQN only
   in the training target; inference forward passes are identical, so no
   separate Double-DQN inference latency exists.
2. **Checkpoint availability.** Trained checkpoints exist only for the
   frozen dueling-double C4 configuration, so end-to-end policy latency
   for other variants is unavailable without retraining (out of scope);
   this microbenchmark quantifies the pure per-decision network cost
   instead.

The ResNet18 row is the per-scan encoding cost that the precomputed-
embedding design pays offline; it is reported so the per-scan saving of
inspecting ~1–2 instead of 512 scans can be priced in a deployment without
precomputed embeddings (cf. `computational_cost.json` →
`full_vs_drl.embedding_load_ms.note`). The DuelingQNet costs +257
parameters (+0.026 ms mean) over plain QNet (`computational_cost.json` →
`model_sizes.qnet_vs_dueling`).

## 6. Interpretation

Measured on this host, the DRL methods are **slower per volume than every
fixed baseline** (5.5–6.4 ms vs 0.73–0.99 ms LatencyPerVolume; throughput
156–181 vs 1008–1368 volumes/s). Both directions would have been valid
outcomes; this is what was measured. The component breakdown localizes the
overhead:

- **Embedding load + env init/reset (A+B) is the largest fixed cost**
  (~3.0–3.2 ms, roughly half of the DRL end-to-end time). The env reloads
  the volume embedding internally at every reset, so each episode pays a
  deserialization cost that the index baselines pay only once per run as
  well — but the baselines' totals (~0.7–0.8 ms) show a single load is
  cheaper than load + env construction + internal reload.
- **Navigation (C) is the decision-loop overhead:** 2.35–3.15 ms per
  episode, i.e. **0.85–0.91 ms per agent decision**
  (LatencyPerDecision). Against the DuelingQNet microbenchmark
  (0.11 ms/forward), most of C is not the Q-forward itself but the
  environment step, including the frozen probe classifier evaluations on
  SELECT/STOP required by Reward V2 — the deployed inference path.
- **The terminal classifier (D) is negligible** (~0.14 ms), identical in
  kind to the baselines' classifier cost.
- **p95 tail:** C4-S3's per-volume p95 is **23.312 ms** (S1: 11.715 ms,
  S2: 9.279 ms). The tail corresponds to long truncation episodes (the
  step-cost-limited `max_steps = 64` loop runs to the cap without a
  terminating STOP), consistent with the elevated invalid-STOP behavior
  recorded for C4-S3 on TEST (0.116; `reports/05c_c10_final_test_results.md`
  §6). The median DRL latency (4.15–4.53 ms) is well below the mean,
  confirming the tail drives the mean upward.
- **Companion cost analysis** (`computational_cost.json` → `full_vs_drl`):
  net latency effect of DRL vs full_volume is **−2.33 ms** (DRL slower),
  direction `drl_slower_than_full_volume`; the measured decision-network
  overhead is 1.385 ms/volume on top of a gross saving of −0.947 ms
  (already negative under precomputed embeddings — the DRL path pays the
  embedding load twice, once pure and once inside `env.reset`). The
  ~99.7% scan reduction (512 → ~1.6
  scans inspected) becomes a latency advantage only where the ResNet18
  per-scan encoding (15.59 ms/scan, §5) is on the critical path.

## 7. Validity and limitations

- All values are CPU-only, single-host (§2.1); they do not transfer to
  other hardware and no GPU claim is made.
- Latency is reported on the validation cohort only; the final TEST is
  closed and was not re-read.
- **No diagnostic-superiority claim accompanies these numbers:** on TEST,
  Central-1 and Random-M reached the diagnostic ceiling
  (`reports/05c_c10_final_test_results.md` §5), and the §14A/§14A-2
  adaptivity analysis was negative — adaptive acquisition is **not**
  demonstrated. This report adds an efficiency/latency dimension only; it
  changes nothing about those conclusions.
- The three C4 seeds are equal training replicates; their latency
  differences (5.5–6.4 ms mean) reflect episode-length/behavior
  differences, not a ranking.
- Random-k/uniform-k/central-k latency excludes any decision network by
  construction; LatencyPerDecision applies to DRL only.
- End-to-end latency for non-C4 architectures is unavailable (frozen
  checkpoints exist only for the dueling-double C4 configuration); §5
  provides the per-forward cost instead.

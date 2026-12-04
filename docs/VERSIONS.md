# Version history of the agent

All versions share the same idea (frozen visual encoder + small RL policy that chooses which B-scans to read). They differ in the split, the environment, the reward and the action space.

| Version | Where | Split | Environment / reward | Agent | Status |
|---|---|---|---|---|---|
| **V1** (original) | `oct-drl/src/env/oct_navigation_env.py`, `src/training/train_rl.py` | grouped by **eye**, seed 42 (`src/preprocessing/make_splits.py`) | moves ±1/±8/±32, SELECT, STOP · Reward V1 | DQN / Double / Dueling (`src/agents/dqn_agent.py`) | superseded — eye grouping leaked fellow eyes (≈29 of 135 eyes on both sides → inflated accuracy) |
| **Phase 1.5 / 2** | same env file | V1 | corrections: invalid empty STOP, no implicit SELECT, visited ≠ selected, truncation ≠ stop · per-step logging | same | kept as reference |
| **Phase 5B–5C** (Reward V2) | `reward_version="v2"`, `src/training/validation.py`, `baselines.py` | V1 | Reward V2, deterministic validation, matched baselines | seeded DQN | finalists **C4-S1/S2/S3** (used by Studio as legacy models) |
| **Phase 5D** | `src/evaluation/adaptivity_analysis.py` | V1 val | §14A identical-start adaptivity test | frozen C4 | closed — adaptive acquisition **not demonstrated** for V1 |
| **V2** (patient-clean) | `oct-drl/experiments/v2_patient_clean/`, `src/env/oct_navigation_env_v2.py` | **patient-level**, seed 20261024: 130 train / 30 val / 32 test | Gymnasium terminated/truncated split, reversal masking, reward R11/R12 (lesion w=5, trunc pen 2, γ 0.99) | masked Dueling Double DQN, 3 equal seeds | one-time TEST unseal 2026-10-25 (git `c80cbe7`), log in `data/splits/v2/TEST_ACCESS_LOG.md` |
| **V2.1** (final) | `v21_finalization/` | 5-fold **grouped CV** on the 160-volume pool (`v21_finalization/data/cv_folds_v21.csv`), fold-specific probes | **M0** reference · **M1** fractional actions (±1/16, ±1/64 of depth, ±1) · **M2** full mask + selection state (1059-d) · **M3** reward grid · **M4** κ | masked Dueling Double DQN (`src/agents/masked_dqn_v21.py`) | **M1 selected**; final fit on the full pool, seeds 0/1/2 (`results/final_model/`, git `1c3eb2c`); NEH development-aware evaluation |

### Why M1 (fractional actions) matters
Moves are relative to the volume depth N, so the same policy runs on 512-B-scan SS-OCT volumes and on 17–73-B-scan SD-OCT volumes (NEH) without retraining. At N = 512 the jumps are exactly {±32, ±8, ±1}.

### Git commits referenced inside the code
`8691175` V1 bundle · `12ac099` matched-baseline addendum frozen · `d583f8a` validation baselines · `d97dae3` final-test protocol · `0bbc550` adaptivity protocol · `c752731` V2 frozen · `c80cbe7` V2 final TEST · `a046f819` v21_research source of the V2.1 modules · `1c3eb2c` V2.1 final fit.
The full history lives in the original local repositories; this snapshot does not contain `.git`.

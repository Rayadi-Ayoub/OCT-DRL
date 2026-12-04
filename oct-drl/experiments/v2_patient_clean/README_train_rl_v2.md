# train_rl_v2.py — V2 (patient-clean) RL training

NEW (V2 RL Training Engineer phase). Trains a Dueling Double DQN navigation
agent on `OCTNavigationEnvV2` (Reward V3, amendments 3/5/6/7) against the
frozen V2 probe. Mirrors `src/training/train_rl.py` conventions; no V1 file
is modified. **Nothing here launches TEST access: `test.csv` is refused by
construction at every entry point.**

All commands assume repo root and the project interpreter:

```bash
cd oct-drl
PY=../../../tools/tools/python.exe
PYTHONPATH=. QT_QPA_PLATFORM=offscreen $PY experiments/v2_patient_clean/train_rl_v2.py ...
```

## What the script guarantees (hard guards, fail before any data read)

| guard | behavior |
|---|---|
| train split | only a file named exactly `train.csv` accepted (`data/splits/v2/train.csv`) |
| val split | only `val.csv` accepted by the validation harness |
| test split | unreachable — name checks reject it before any read |
| embeddings | directory must be named exactly `embeddings_v2` |
| classifier | `checkpoints/v2/classifier.pt` MD5 must equal `9fd5392341f14204cb4a7b10e7047af9`; mismatch refuses to train; probe is loaded frozen (`requires_grad_(False)`, `eval()`) |
| output | run dir must live under `runs/v2_patient_clean/`; `--allow-external-out` exists for smoke/debug only |

## Agent and replay semantics

- `MaskedDQNAgent` subclasses `src.agents.dqn_agent.DQNAgent` (that file is
  untouched). `env.action_mask()` (amendment 7, immediate-reversal mask) is
  applied at:
  - **action selection**: masked actions get Q = −inf in the greedy branch
    and are excluded from the epsilon branch's uniform draw;
  - **Double-DQN target**: masked next-state actions are excluded from the
    *online* argmax (next-state masks are stored per transition in
    `MaskedReplayBuffer`); the non-double ablation masks the target max too.
- **Amendment 5 replay**: `done = terminated` only. Truncated transitions
  (time limit) keep their bootstrap term.
- **Episode log** (`episode_logs.jsonl`, one line per episode): the V1 trace
  schema (`env.episode_log()`) plus `episode`, `reset_seed`, `epsilon`,
  `terminated`, `truncated` (separate flags), `n_selected`,
  `unique_visited_indices`, `n_mask_blocked_steps` (decision steps where a
  reversal action was withheld), `reward_components_sum` (== `total_reward`,
  verified), `train_loss_mean`.

## Validation during training

Deterministic schedule on `data/splits/v2/val.csv` (18 labeled volumes ×
`--val-restarts` restarts, default 3), greedy **masked** policy, volume =
statistical unit — mirroring `src/training/validation.py`. V2 amendment 6:
truncated restarts contribute their **forced** classification, so the
diagnostic denominator is inherently preserved (`diagnostic_source` =
`stop` | `truncation_forced` per trace). Writes `val_history.jsonl`
(appended per cadence) and `val_traces_ep%04d.jsonl` per cadence, plus
checkpoints `checkpoints/agent_ep%04d.pt` and `agent_final.pt`.

## Configs

`--config` accepts a frozen matrix name (`R0_ref` … `R10_spam_stress`,
embedded in the script, exactly the 11-config set of
`reports/v2_reward_design.md` §3.1) or a JSON file:

```json
{"name": "my_cfg",
 "env": {"w_clinical": 1.0, "w_lesion": 2.0, "beta": 0.05, "step_cost": 0.01,
         "revisit_pen": 0.05, "w_term_q": 1.0, "kappa": 0.03,
         "trunc_pen": 1.0, "invalid_pen": 0.05},
 "agent": {"gamma": 1.0, "double": true, "dueling": true},
 "max_steps": 64}
```

Fixed for the whole frozen matrix: `w_clinical=1.0, w_term_q=1.0,
step_cost=0.01, revisit_pen=0.05, invalid_pen=0.05, max_steps=64`; varied
per config: `beta, kappa, trunc_pen, gamma, w_lesion`. Incumbent DQN
hyperparameters (B2-frozen, not tuned): lr 1e-4, batch 64, replay 50k,
target sync 500, ε 1.0→0.05 decay 0.9995.

## Exact commands — 11-config screening matrix (§3.2: seed 0, val_seed 0, 2000 eps, cadence 250)

`--mode screening` = `--episodes 2000 --eval-cadence 250`. Run **R0_ref
first, alone**, pass the C0-style technical sanity check, then R1–R10:

```bash
for CFG in R0_ref R1_beta_low R2_beta_high R3_kappa_low R4_kappa_high \
           R5_ptrunc_low R6_ptrunc_high R7_gamma_099 R8_gamma_0995 \
           R9_lesion_high R10_spam_stress; do
  PYTHONPATH=. $PY experiments/v2_patient_clean/train_rl_v2.py \
      --config $CFG --mode screening --seed 0
done
```

Each writes `runs/v2_patient_clean/<CFG>/seed0/` with `run_config.json`,
`episode_logs.jsonl`, `val_history.jsonl`, `val_traces_ep{0250..2000}.jsonl`
(8 scheduled val events), `checkpoints/agent_ep*.pt`, `agent_final.pt`.

## Exact commands — finalist full runs (§3.3: ≤3 configs, 5000 eps × 3 seeds)

`--mode full` = `--episodes 5000 --eval-cadence 250`. For each G1-passing
finalist `<CFG>` (example seed set 0,1,2 — frozen here so commands are
copy-pasteable; an advantage in < 2 of 3 seeds is reported unstable):

```bash
for SEED in 0 1 2; do
  PYTHONPATH=. $PY experiments/v2_patient_clean/train_rl_v2.py \
      --config <CFG> --mode full --seed $SEED
done
```

## Smoke test (verified; writes outside the official tree)

```bash
PYTHONPATH=. $PY experiments/v2_patient_clean/train_rl_v2.py \
    --config R0_ref --episodes 30 --eval-cadence 30 --seed 0 \
    --run-dir /tmp/v2_rl_smoke/R0_ref/seed0 --allow-external-out
```

Verified outcomes (30 eps + 1 validation, ~7 s CPU): learning loop live
(ε 1.0→0.858, mean loss 0.281); 30/30 episodes terminated with valid STOP,
0 truncated; 249 reversal-mask-blocked decision steps logged; val on 18
labeled volumes × 3 restarts, `diagnostic_complete=true`, val acc 0.722,
truncation_rate 1.0 (expected for a barely-trained greedy policy — every
truncated restart still contributed its forced classification);
`reward_components_sum == total_reward` for every episode; all hard guards
(split names, embeddings dir, classifier MD5, run-dir root) exercised and
refusing correctly. Determinism: identical `val_seed` → identical val
schedule; training seeded via `random/numpy/torch` + independent env stream.

Do **not** pass `--no-validate` for any official screening/finalist run.

# OCT-DRL Studio — Architecture Contract

Professional desktop prototype around the **frozen** OCT-DRL research system.
This document is the binding contract for all application agents. Read it
fully before writing code.

## Hard scientific rules (never violated)

1. The frozen scientific core (`src/`, `reports/`, `results/`, `runs/`,
   `checkpoints/`, `data/`) is **read-only**. The app imports from `src` but
   never modifies it.
2. **`data/splits/test.csv` is unreachable.** The builtin dataset exposes
   train+val *labeled* volumes only. No code path may open test.csv.
3. No retraining, no tuning, no checkpoint selection, no §14A, no TEST
   rerun. Inference only, greedy, CPU, frozen checkpoints verified by
   SHA-256 before load.
4. Frozen conclusions must be represented honestly: final TEST closed; §14A
   closed; adaptive acquisition NOT demonstrated; no diagnostic-superiority
   claims. The three C4 seeds are equals — never call one "best".
5. `VISITED != SELECTED` everywhere in code and UI. Agent-visible vs
   evaluation-only information is always visually distinguished
   (masks/burden/labels are evaluation-only).
6. Medical disclaimer visible: "Research Prototype — Not for Clinical
   Diagnostic Use".

## Layout

```
app/
├── __init__.py            # __version__
├── ARCHITECTURE.md        # this contract
├── core/
│   ├── schemas.py         # data contracts (WRITTEN — do not change)
│   ├── services.py        # AppServices facade (WRITTEN — do not change)
│   ├── backend.py         # concrete AppServices over the frozen pipeline
│   ├── datasets.py        # dataset adapters + external-dataset validation
│   ├── models.py          # frozen model registry + hash-verified loading
│   ├── episode.py         # greedy episode runner (reuses src env)
│   └── export.py          # JSON/CSV/TXT export
├── api/
│   └── server.py          # FastAPI app wrapping AppServices
├── ui/
│   ├── theme.py           # design tokens + QSS (WRITTEN — extend, restyle
│   │                      #  via tokens only)
│   ├── app.py             # entry point
│   ├── main_window.py     # sidebar + page stack + status bar
│   ├── controllers.py     # UI<->core glue, QThread workers
│   ├── pages/             # dashboard.py, dataset.py, viewer.py,
│   │                      # agent.py, results.py, about.py
│   └── widgets/           # oct_canvas.py, scan_strip.py, timeline.py,
│                          # metric_cards.py, badges.py, empty_state.py
└── launcher.py            # `python -m app.launcher` entry
tests/app/                 # test_core_*.py, test_api.py, test_ui_*.py
```

## Conventions

- **Qt**: PySide6 only. UI tests run with `QT_QPA_PLATFORM=offscreen`.
  Long work (episode runs) in `QThread` workers defined in
  `controllers.py` — never block the GUI thread.
- **Backend**: pure Python + numpy/torch, no Qt imports anywhere under
  `app/core/` or `app/api/`.
- **Scientific reuse** (import, do not copy): `OCTNavigationEnv`,
  `C4_ENV_KWARGS` from `src.evaluation.adaptivity_analysis`,
  `_load_classifier` / `_md5` from `src.training.baselines`,
  `validation._greedy_action` semantics from `src.training.validation`,
  `QNet` from `src.models.dqn`. If an import proves unsafe, write a thin
  adapter and note it.
- **Registry**: exactly C4-S1 (seed 1, ep3000, sha256 7dd9c569…b7609),
  C4-S2 (seed 2, ep4500, cdd78445…c28d00), C4-S3 (seed 3, ep4000,
  b4bc1724…79ef); size 5,376,401 each; classifier MD5
  76b468f6c7690f2669bb39de64f77fcd. Verify before every load.
- **Episode defaults**: start_pos = N//2 unless the user overrides;
  greedy argmax-Q; record Q-values per step for display; capture reward
  components from `env.reward_history` (display-only context).
- **Prediction**: classifier softmax on the pooled selected-evidence vector,
  same semantics as `validation._terminal_probs`; zero-select → probs None
  (never fabricate a diagnosis).
- **Errors**: raise the typed errors from schemas.py; UI shows polished
  error/empty states (no tracebacks in the GUI).
- **Exports**: user-chosen directory only; never into `results/`.
- Style: type hints, Google-style docstrings, match existing repo tone.
- Tests: pytest; app tests under `tests/app/`; run with
  `PYTHONPATH=. ../../../tools/tools/python.exe -m pytest`.
  Existing suites must stay green (5 intentional V1 pins in
  tests/test_env_semantics.py keep failing — that is expected).

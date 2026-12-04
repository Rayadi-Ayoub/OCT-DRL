# Phase 4 — BLOCKED (2026-10-18)

> **RECONSTRUCTED IMPLEMENTATION — PROVISIONAL · FINAL EXPERIMENTS — BLOCKED**

## Planned analysis (unchanged)

Single-B-scan informativeness: per-slice classification accuracy, confidence
by slice index, confidence vs lesion burden, AMD/DME separately — using the
**original frozen V1 classifier** (`checkpoints/classifier.pt`) on the cached
512-D embeddings.

## Checkpoint search (executed)

Searched the entire transferred workspace for `*.pt` / `*.pth` / `*.ckpt` /
`*.bin` / `*.safetensors` and any checkpoint/classifier/agent paths:

- **Result: NOT FOUND.** The only `.pt` files present are the 104 data
  embedding files (`data/embeddings/*.emb.pt`). No `classifier.pt`,
  `agent.pt`, `agent_noisy.pt`, or equivalent exists anywhere in the
  workspace. V1 trained artifacts were not part of the transfer.

## Verdict

**Phase 4: BLOCKED — missing the original trained classifier checkpoint.**
No replacement was trained (that would silently change the probe). The
reconstructed `VolumeClassifier` in `src/models/classifier.py` is an
architecture-level stub with random weights — it must never be cited as the
V1 model.

## Proposed Phase 4A (PRELIMINARY — NOT executed, awaiting approval)

If approved, a clearly-labeled preliminary variant on the available data:

- Train a **new, simple probe** (e.g. logistic regression or small MLP) on
  the cached 512-D embeddings of the **labeled volumes available in the
  transfer** (train split only of the available subset), explicitly named
  "probe-4A", never "the V1 classifier".
- Measure per-slice accuracy/confidence vs slice index and vs lesion burden
  (burden from the verified embeddings, annotated volumes only — the 21
  unlabeled zero-mask volumes excluded per the 2026-10-18 correction).
- All outputs labeled **PRELIMINARY / PILOT** and invalidated for thesis
  claims until rerun with the original frozen classifier on the full data.

This does not unblock final experiments; it only de-risks the Phase-4
analysis code so it is ready when the real checkpoint arrives.

"""Phase J literature competitor: gated-attention MIL (Ilse, Tomczak & Welling,
ICML 2018) over the FROZEN V2 embeddings.

Bag = one volume's (N,512) B-scan embeddings (data/embeddings_v2/<V>.emb.pt,
never modified). Gated attention pooling -> bag embedding -> linear head;
bag-level cross-entropy.

Protocol (binding):
  - Train on the 65 LABELED TRAIN volumes ONLY (data/splits/v2/train.csv,
    labeled==True). Validation (18 labeled volumes) is used ONLY to REPORT
    metrics — there is NO val-based early stopping or model selection; a
    fixed epoch budget is trained and the final-epoch model is evaluated.
    Per-epoch val accuracy is logged for transparency/diagnosis only and is
    never used to pick a checkpoint. test.csv is NEVER read (refused by name).
  - Frozen probe checkpoints/v2/classifier.pt (MD5 verified on load) is used
    only for the ATTENTION-topK downstream classification (mean-pool top-K
    embeddings -> probe head). The probe and embeddings are never modified.
  - n=65 bags is tiny for ~66.8k parameters: heavy regularization (dropout
    0.5 on the bag embedding, Adam weight decay 1e-3, grad clip 1.0). Three
    equal seeds {0,1,2}; no "best seed". A collapse / null result at this
    sample size is a legitimate finding and is reported as such.

Outputs (new files only):
  - results/v2_patient_clean/baselines/attention_mil_budget.csv
      Long format, directly comparable with the sibling's budget_curves.csv.
      Columns: method, K, volume_id, restart_id, n_selected, prob_amd, pred,
      label, correct, coverage. One row per (seed x K x volume);
      restart_id is always 0 (single deterministic pass); method carries the
      seed, e.g. "attention_mil_seed0". coverage = burden coverage of the
      selected scans (sum(burden[sel]) / sum(burden), clipped to 1), same
      convention as experiments/v2_patient_clean/analysis/screening_gates.py.
      NOTE: results/v2_patient_clean/baselines/budget_curves.csv did NOT
      exist when this script was written (checked 2026-10-27), so these
      columns follow the schema specified in the Phase-J assignment.
  - results/v2_patient_clean/baselines/attention_mil_summary.json
      Provenance, per-seed training diagnostics, bag-level metrics, the
      aggregated budget curve, and case-key-clustered bootstrap CIs
      (10000 draws, seed 44; unit = disease + 2-digit case prefix, with the
      fellow-eye caveat that both eyes of a case fall in one cluster but
      different cases of one patient cannot be ruled out).

Statistical discipline: val n=18 (11 AMD / 7 DME) — all CIs are wide and
reported with small-n caveats; no non-inferiority claims.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score

# --------------------------------------------------------------------------
# Frozen constants (a priori; never tuned on val).
# --------------------------------------------------------------------------
SEEDS = [0, 1, 2]
EPOCHS = 200
BATCH_SIZE = 16
LR = 1e-3
WEIGHT_DECAY = 1e-3
DROPOUT = 0.5
ATTN_DIM = 64           # -> 66,755 parameters ("~66k")
GRAD_CLIP = 1.0
K_GRID = [1, 2, 5, 10, 20, 40]
PROBE_MD5 = "9fd5392341f14204cb4a7b10e7047af9"
BOOT_DRAWS = 10000
BOOT_SEED = 44          # ratified bootstrap seed


class GatedAttentionMIL(nn.Module):
    """Ilse et al. (2018) gated attention pooling + linear bag head."""

    def __init__(self, in_dim: int = 512, attn_dim: int = ATTN_DIM,
                 dropout: float = DROPOUT):
        super().__init__()
        self.attn_V = nn.Linear(in_dim, attn_dim)
        self.attn_U = nn.Linear(in_dim, attn_dim)
        self.attn_w = nn.Linear(attn_dim, 1)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(in_dim, 2)

    def forward(self, H: torch.Tensor, mask: torch.Tensor | None = None):
        """H: (B, N, in_dim); mask: (B,N) bool, True = real scan (padding).
        -> logits (B,2), attention weights (B,N)."""
        A = self.attn_w(torch.tanh(self.attn_V(H))
                        * torch.sigmoid(self.attn_U(H)))   # (B,N,1)
        if mask is not None:
            A = A.masked_fill(~mask.unsqueeze(-1), float("-inf"))
        a = torch.softmax(A, dim=1)
        z = (a * H).sum(dim=1)                              # (B,in_dim)
        return self.head(self.drop(z)), a.squeeze(-1)


class ProbeHead(nn.Module):
    """Frozen V2 probe classification head (src/models/classifier.py)."""

    def __init__(self, state: dict):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(512, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 2),
        )
        self.head.load_state_dict(
            {k.removeprefix("head."): v for k, v in state.items()})
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.head(z)


def _refuse_test(path_like) -> None:
    if "test" in Path(path_like).name.lower():
        raise SystemExit(f"REFUSED: TEST split is sealed ({path_like}).")


def case_key(volume_id: str) -> str:
    """disease + 2-digit case prefix, e.g. AMD3701 -> AMD37."""
    m = re.match(r"([A-Z]{3}\d{2})", volume_id)
    return m.group(1) if m else volume_id


def load_split(csv_path: Path, emb_dir: Path) -> list[dict]:
    _refuse_test(csv_path)
    df = pd.read_csv(csv_path)
    df = df[df["labeled"] == True].reset_index(drop=True)  # noqa: E712
    bags = []
    for _, row in df.iterrows():
        blob = torch.load(emb_dir / f"{row['name']}.emb.pt", map_location="cpu",
                          weights_only=True)
        bags.append({
            "name": row["name"],
            "disease": row["disease"],
            "label": int(row["label"]),          # AMD=0, DME=1
            "case_key": case_key(row["name"]),
            "emb": blob["emb"].float(),          # (N,512)
            "burden": blob["burden"].float().numpy(),
        })
    return bags


def train_one_seed(seed: int, train_bags: list[dict],
                   val_bags: list[dict]) -> tuple[GatedAttentionMIL, list[dict]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = GatedAttentionMIL()
    opt = torch.optim.Adam(model.parameters(), lr=LR,
                           weight_decay=WEIGHT_DECAY)
    loss_fn = nn.CrossEntropyLoss()
    X = [b["emb"] for b in train_bags]   # variable N per bag
    y = torch.tensor([b["label"] for b in train_bags])
    gen = torch.Generator().manual_seed(seed)
    Xv = [b["emb"] for b in val_bags]
    yv = torch.tensor([b["label"] for b in val_bags])

    def collate(embs: list[torch.Tensor]):
        n_max = max(e.shape[0] for e in embs)
        B, d = len(embs), embs[0].shape[1]
        H = torch.zeros(B, n_max, d)
        mask = torch.zeros(B, n_max, dtype=torch.bool)
        for i, e in enumerate(embs):
            H[i, :e.shape[0]] = e
            mask[i, :e.shape[0]] = True
        return H, mask

    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(len(X), generator=gen)
        ep_loss, ep_correct, ep_n = 0.0, 0, 0
        for i in range(0, len(X), BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            H, mask = collate([X[j] for j in idx.tolist()])
            logits, _ = model(H, mask)
            loss = loss_fn(logits, y[idx])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
            ep_loss += float(loss.detach()) * len(idx)
            ep_correct += int((logits.argmax(1) == y[idx]).sum())
            ep_n += len(idx)
        # Diagnostic-only val tracking: NEVER used for early stopping or
        # checkpoint selection (final-epoch model is the reported model).
        model.eval()
        with torch.no_grad():
            Hv, mv = collate(Xv)
            vlogits, _ = model(Hv, mv)
            val_acc = float((vlogits.argmax(1) == yv).float().mean())
        history.append({"epoch": epoch, "train_loss": ep_loss / ep_n,
                        "train_acc": ep_correct / ep_n, "val_acc": val_acc})
    return model, history


@torch.no_grad()
def bag_level_eval(model: GatedAttentionMIL, bags: list[dict]) -> dict:
    model.eval()
    prob_amd, preds, labels = [], [], []
    attn_entropy, attn_max = [], []
    for b in bags:
        logits, a = model(b["emb"].unsqueeze(0))
        p = torch.softmax(logits, dim=1)[0]
        prob_amd.append(float(p[0]))
        preds.append(int(p.argmax()))
        labels.append(b["label"])
        a = a[0]
        attn_entropy.append(float(-(a * (a + 1e-12).log()).sum()))
        attn_max.append(float(a.max()))
    n = len(labels)
    correct = [p == l for p, l in zip(preds, labels)]
    amd_pos = [1 if l == 0 else 0 for l in labels]
    recalls = {}
    for name, lab in (("amd", 0), ("dme", 1)):
        idx = [i for i, l in enumerate(labels) if l == lab]
        recalls[f"{name}_recall"] = (float(np.mean([correct[i] for i in idx]))
                                     if idx else None)
    n_scans = [float(b["emb"].shape[0]) for b in bags]
    pred_amd_pos = [1 if p == 0 else 0 for p in preds]
    return {
        "accuracy": float(np.mean(correct)),
        "n_correct": int(sum(correct)), "n_volumes": n,
        "auc_amd": float(roc_auc_score(amd_pos, prob_amd)),
        "f1_amd": float(f1_score(amd_pos, pred_amd_pos, pos_label=1,
                                 zero_division=0)),
        **recalls,
        "pred_amd_count": int(sum(1 for p in preds if p == 0)),
        "pred_dme_count": int(sum(1 for p in preds if p == 1)),
        "attention_entropy_mean": float(np.mean(attn_entropy)),
        "attention_entropy_uniform_mean": float(np.mean(
            [np.log(ns) for ns in n_scans])),
        "attention_max_weight_mean": float(np.mean(attn_max)),
        "attention_uniform_weight_mean": float(np.mean(
            [1.0 / ns for ns in n_scans])),
        "per_volume": [{"volume_id": b["name"], "label": b["label"],
                        "prob_amd": pa, "pred": pr, "correct": co}
                       for b, pa, pr, co in zip(bags, prob_amd, preds,
                                                correct)],
    }


@torch.no_grad()
def attention_topk_eval(model: GatedAttentionMIL, probe: ProbeHead,
                        bags: list[dict], seed: int) -> tuple[list[dict], dict]:
    """Rank scans by attention weight; mean-pool top-K through frozen probe."""
    model.eval()
    rows, per_k = [], {k: {"correct": [], "prob_amd": [], "labels": [],
                           "coverage": []} for k in K_GRID}
    for b in bags:
        _, a = model(b["emb"].unsqueeze(0))
        a = a[0]
        order = torch.argsort(a, descending=True)
        b_total = float(b["burden"].sum())
        for k in K_GRID:
            sel = order[:k]
            z = b["emb"][sel].mean(dim=0)
            p = torch.softmax(probe(z.unsqueeze(0)), dim=1)[0]
            prob_amd, pred = float(p[0]), int(p.argmax())
            cov = (min(1.0, float(b["burden"][sel.cpu().numpy()].sum())
                        / b_total) if b_total > 0 else None)
            correct = int(pred == b["label"])
            rows.append({
                "method": f"attention_mil_seed{seed}",
                "K": k,
                "volume_id": b["name"],
                "restart_id": 0,
                "n_selected": k,
                "prob_amd": prob_amd,
                "pred": pred,
                "label": b["label"],
                "correct": correct,
                "coverage": cov,
            })
            per_k[k]["correct"].append(correct)
            per_k[k]["prob_amd"].append(prob_amd)
            per_k[k]["labels"].append(b["label"])
            per_k[k]["coverage"].append(cov)
    agg = {}
    for k in K_GRID:
        d = per_k[k]
        amd_pos = [1 if l == 0 else 0 for l in d["labels"]]
        preds = [1 if pa < 0.5 else 0 for pa in d["prob_amd"]]  # class labels
        pred_amd_pos = [1 if p == 0 else 0 for p in preds]
        covs = [c for c in d["coverage"] if c is not None]
        agg[k] = {
            "accuracy": float(np.mean(d["correct"])),
            "n_correct": int(sum(d["correct"])),
            "auc_amd": float(roc_auc_score(amd_pos, d["prob_amd"])),
            "f1_amd": float(f1_score(amd_pos, pred_amd_pos, pos_label=1,
                                     zero_division=0)),
            "coverage_mean": float(np.mean(covs)) if covs else None,
        }
    return rows, agg


def mean_pool_control(train_bags: list[dict], val_bags: list[dict]) -> dict:
    """Ablation control: plain mean-pooling + logistic regression, same
    train/val protocol (train-only fitting, val report-only). Answers whether
    gated attention adds anything over the trivial pooling on the same frozen
    embeddings."""
    Xtr = np.stack([b["emb"].mean(0).numpy() for b in train_bags])
    ytr = np.array([b["label"] for b in train_bags])
    Xva = np.stack([b["emb"].mean(0).numpy() for b in val_bags])
    yva = np.array([b["label"] for b in val_bags])
    clf = LogisticRegression(C=1.0, max_iter=5000, random_state=0)
    clf.fit(Xtr, ytr)
    prob_amd = clf.predict_proba(Xva)[:, 0]
    preds = clf.predict(Xva)
    amd_pos = [1 if l == 0 else 0 for l in yva]
    pred_amd_pos = [1 if p == 0 else 0 for p in preds]
    correct = (preds == yva)
    return {
        "model": "mean-pool + sklearn LogisticRegression(C=1.0, "
                 "max_iter=5000, random_state=0)",
        "train_accuracy": float(clf.score(Xtr, ytr)),
        "accuracy": float(correct.mean()),
        "n_correct": int(correct.sum()), "n_volumes": int(len(yva)),
        "auc_amd": float(roc_auc_score(amd_pos, prob_amd)),
        "f1_amd": float(f1_score(amd_pos, pred_amd_pos, pos_label=1,
                                 zero_division=0)),
    }


def cluster_bootstrap_ci(values: list[float], keys: list[str],
                         rng_seed: int = BOOT_SEED,
                         draws: int = BOOT_DRAWS) -> dict:
    """Case-key-clustered bootstrap CI for a per-volume mean (ratified
    discipline: unit = case key, 10000 draws, seed 44)."""
    clusters: dict[str, list[float]] = {}
    for v, k in zip(values, keys):
        clusters.setdefault(k, []).append(v)
    ckeys = sorted(clusters)
    cmeans = np.array([np.mean(clusters[k]) for k in ckeys])
    rng = np.random.default_rng(rng_seed)
    stats = np.empty(draws)
    for i in range(draws):
        idx = rng.integers(0, len(cmeans), size=len(cmeans))
        stats[i] = cmeans[idx].mean()
    return {"point": float(np.mean(values)),
            "ci95": [float(np.percentile(stats, 2.5)),
                     float(np.percentile(stats, 97.5))],
            "n_volumes": len(values), "n_clusters": len(ckeys)}


def main() -> None:
    repo = Path(__file__).resolve().parents[2]
    emb_dir = repo / "data" / "embeddings_v2"
    train_csv = repo / "data" / "splits" / "v2" / "train.csv"
    val_csv = repo / "data" / "splits" / "v2" / "val.csv"
    probe_path = repo / "checkpoints" / "v2" / "classifier.pt"
    out_dir = repo / "results" / "v2_patient_clean" / "baselines"
    for p in (train_csv, val_csv, probe_path):
        _refuse_test(p)

    md5 = hashlib.md5(probe_path.read_bytes()).hexdigest()
    if md5 != PROBE_MD5:
        raise SystemExit(f"REFUSED: probe MD5 {md5} != frozen {PROBE_MD5}")
    ckpt = torch.load(probe_path, map_location="cpu", weights_only=False)
    probe = ProbeHead(ckpt["classifier"])

    train_bags = load_split(train_csv, emb_dir)
    val_bags = load_split(val_csv, emb_dir)
    n_tr = len(train_bags)
    tr_dist = {d: sum(1 for b in train_bags if b["disease"] == d)
               for d in ("AMD", "DME")}
    va_dist = {d: sum(1 for b in val_bags if b["disease"] == d)
               for d in ("AMD", "DME")}
    print(f"train bags={n_tr} {tr_dist}  val bags={len(val_bags)} {va_dist}")

    all_rows: list[dict] = []
    bag_level, budget_by_seed, train_diag = {}, {}, {}
    for seed in SEEDS:
        model, history = train_one_seed(seed, train_bags, val_bags)
        bl = bag_level_eval(model, val_bags)
        rows, agg = attention_topk_eval(model, probe, val_bags, seed)
        all_rows.extend(rows)
        bag_level[seed] = bl
        budget_by_seed[seed] = agg
        train_diag[seed] = {
            "final": history[-1],
            "best_val_acc_diagnostic_only": max(h["val_acc"]
                                                for h in history),
            "best_val_epoch_diagnostic_only": int(np.argmax(
                [h["val_acc"] for h in history])) + 1,
            "history": history,
        }
        print(f"seed{seed}: train_acc={history[-1]['train_acc']:.3f} "
              f"val_bag_acc={bl['n_correct']}/{bl['n_volumes']} "
              f"auc={bl['auc_amd']:.3f} "
              f"attn_entropy={bl['attention_entropy_mean']:.3f} "
              f"(uniform={bl['attention_entropy_uniform_mean']:.3f})")

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "attention_mil_budget.csv"
    pd.DataFrame(all_rows).to_csv(csv_path, index=False)

    # Budget curve averaged across the three equal seeds, with clustered
    # bootstrap CIs on per-volume mean correctness (unit = case key).
    val_keys = [b["case_key"] for b in val_bags]
    budget_mean = {}
    for k in K_GRID:
        per_vol = {}
        for seed in SEEDS:
            for r in [r for r in all_rows
                      if r["method"] == f"attention_mil_seed{seed}"
                      and r["K"] == k]:
                per_vol.setdefault(r["volume_id"], []).append(r["correct"])
        mean_correct = [float(np.mean(per_vol[b["name"]])) for b in val_bags]
        ci = cluster_bootstrap_ci(mean_correct, val_keys)
        accs = [budget_by_seed[s][k]["accuracy"] for s in SEEDS]
        aucs = [budget_by_seed[s][k]["auc_amd"] for s in SEEDS]
        covs = [budget_by_seed[s][k]["coverage_mean"] for s in SEEDS]
        budget_mean[k] = {
            "accuracy_mean": float(np.mean(accs)),
            "accuracy_seed_range": [float(min(accs)), float(max(accs))],
            "accuracy_cluster_boot": ci,
            "auc_amd_mean": float(np.mean(aucs)),
            "coverage_mean": float(np.mean(covs)),
        }

    bag_accs = [bag_level[s]["accuracy"] for s in SEEDS]
    bag_mean_correct = [
        float(np.mean([bag_level[s]["per_volume"][i]["correct"]
                       for s in SEEDS]))
        for i in range(len(val_bags))]
    control = mean_pool_control(train_bags, val_bags)
    print(f"mean-pool control: val_acc={control['n_correct']}/"
          f"{control['n_volumes']} auc={control['auc_amd']:.3f}")
    summary = {
        "provenance": {
            "script": str(Path(__file__).relative_to(repo)),
            "reads": [str(emb_dir.relative_to(repo)),
                      str(train_csv.relative_to(repo)),
                      str(val_csv.relative_to(repo)),
                      str(probe_path.relative_to(repo))],
            "test_access": "none (test.csv refused by name)",
            "probe_md5_verified": md5,
            "embeddings_modified": False,
            "probe_modified": False,
            "seeds": SEEDS,
            "hyperparameters": {
                "model": "gated-attention MIL (Ilse et al., ICML 2018)",
                "n_parameters": sum(p.numel()
                                    for p in GatedAttentionMIL().parameters()),
                "attn_dim": ATTN_DIM, "dropout": DROPOUT, "lr": LR,
                "weight_decay": WEIGHT_DECAY, "batch_size": BATCH_SIZE,
                "epochs": EPOCHS, "grad_clip": GRAD_CLIP,
                "loss": "bag-level cross-entropy",
            },
            "val_usage": "REPORT ONLY — fixed 200-epoch budget, no early "
                         "stopping, no checkpoint selection on val; per-epoch "
                         "val accuracy logged for diagnosis only",
            "small_n_caveat": "65 training bags for ~66.8k parameters; heavy "
                              "regularization applied; overfitting/collapse "
                              "at this sample size is an expected, reportable "
                              "outcome",
        },
        "data": {
            "n_train_bags": n_tr, "train_label_dist": tr_dist,
            "n_val_bags": len(val_bags), "val_label_dist": va_dist,
        },
        "training": train_diag,
        "bag_level_val": {
            "per_seed": {str(s): {k: v for k, v in bag_level[s].items()
                                  if k != "per_volume"}
                         for s in SEEDS},
            "accuracy_mean": float(np.mean(bag_accs)),
            "accuracy_seed_range": [float(min(bag_accs)),
                                    float(max(bag_accs))],
            "accuracy_cluster_boot": cluster_bootstrap_ci(bag_mean_correct,
                                                          val_keys),
        },
        "mean_pool_control_val": control,
        "attention_topk_budget_val": {
            "per_seed": {str(s): {str(k): budget_by_seed[s][k]
                                  for k in K_GRID} for s in SEEDS},
            "seed_mean": {str(k): budget_mean[k] for k in K_GRID},
        },
        "csv_schema": {
            "path": str(csv_path.relative_to(repo)),
            "note": "results/v2_patient_clean/baselines/budget_curves.csv "
                    "did not exist when this script was written; columns "
                    "follow the Phase-J assignment schema for direct "
                    "comparability",
            "columns": {
                "method": "baseline id incl. seed, e.g. attention_mil_seed0",
                "K": "top-K budget (attention-ranked scans)",
                "volume_id": "validation volume name",
                "restart_id": "always 0 (single deterministic pass)",
                "n_selected": "scans classified == K",
                "prob_amd": "P(AMD) from frozen probe on mean-pooled top-K",
                "pred": "argmax class (0=AMD, 1=DME)",
                "label": "true label (0=AMD, 1=DME)",
                "correct": "pred == label (0/1)",
                "coverage": "lesion-burden coverage of selected scans "
                            "(screening_gates.py convention)",
            },
            "row_count": len(all_rows),
        },
        "statistical_discipline": {
            "bootstrap": "case-key-clustered, 10000 draws, seed 44; unit = "
                         "disease + 2-digit case prefix (fellow-eye caveat: "
                         "eyes of one case share a cluster; cross-case "
                         "same-patient dependence cannot be ruled out)",
            "claims": "descriptive only; no non-inferiority claims; "
                      "val n=18 (11 AMD / 7 DME)",
        },
    }
    json_path = out_dir / "attention_mil_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"wrote {csv_path}")
    print(f"wrote {json_path}")

    print("\nseed-mean budget curve (val, n=18):")
    print(f"{'K':>4}{'acc_mean':>9}{'acc_range':>16}{'ci95':>22}"
          f"{'auc_mean':>9}{'coverage':>9}")
    for k in K_GRID:
        b = budget_mean[k]
        lo, hi = b["accuracy_seed_range"]
        c0, c1 = b["accuracy_cluster_boot"]["ci95"]
        print(f"{k:>4}{b['accuracy_mean']:>9.3f}"
              f"{'[' + f'{lo:.3f},{hi:.3f}' + ']':>16}"
              f"{'[' + f'{c0:.3f},{c1:.3f}' + ']':>22}"
              f"{b['auc_amd_mean']:>9.3f}{b['coverage_mean']:>9.3f}")


if __name__ == "__main__":
    sys.exit(main())

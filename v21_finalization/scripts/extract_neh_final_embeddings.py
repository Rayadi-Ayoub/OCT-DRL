"""Re-encode the NEH native-depth volumes with the FINAL V2.1 full-pool
probe encoder (V21_FINAL_MODEL_SPEC.md §2/§3 + feasibility §4.3).

REPRESENTATION-CONSISTENCY DECISION (documented in
reports/V21_NEH_DEV_AWARE_EVAL.md): the cached NEH embeddings in
neh_external_validation/data/embeddings_neh/native/ were produced by the
FROZEN V2 encoder, while the final M1 policy is trained on embeddings from
the NEW full-pool probe encoder. Mixing them would be a representation
mismatch. The scientifically consistent choice — also mandated by
feasibility §4.3 ("V2.1 embeddings must be re-extracted ... if the V2.1
encoder differs from the frozen V2 encoder") — is to re-encode the NEH
native npz volumes with the final encoder into
data/embeddings_neh_final/. NATIVE depth only (the fractional action space
is depth-relative; no resampling, feasibility §4.1 A1).

Reads neh_external_validation READ-ONLY. Writes only inside
v21_finalization/data/embeddings_neh_final/ (path-guarded). Frozen output
schema {emb, burden, label, name}; NEH has no lesion masks -> burden =
zeros(N) (lesion reward channel inert, coverage undefined) — the exact
neh_external_validation convention.

Labels come from the env-schema cohort CSVs (AMD=0, DME=1; Normal rows
keep the inert placeholder 0 — never used as ground truth; the OOD cohort
is evaluated as forced-choice only, never accuracy).

Usage (from v21_finalization root):
  python scripts/extract_neh_final_embeddings.py
"""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

V21_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V21_ROOT))

from src.models.encoder import BScanEncoder, encode_volume  # noqa: E402
from src.probes.fold_probe import _guard_out  # noqa: E402

NEH_ROOT = V21_ROOT.parent / "neh_external_validation"   # READ-ONLY
NPZ_DIR = NEH_ROOT / "data" / "processed_neh" / "native"
COHORT_CSVS = [NEH_ROOT / "data" / "cohort_binary_env.csv",
               NEH_ROOT / "data" / "cohort_ood_normal_env.csv"]
PROBE = V21_ROOT / "data" / "probes" / "final" / "classifier.pt"
OUT_DIR = V21_ROOT / "data" / "embeddings_neh_final"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    out_dir = _guard_out(OUT_DIR, V21_ROOT)
    out_dir.mkdir(parents=True, exist_ok=True)

    labels = {}
    for p in COHORT_CSVS:
        df = pd.read_csv(p)
        for _, row in df.iterrows():
            name = str(row["name"])
            if name in labels and labels[name] != int(row["label"]):
                raise ValueError(f"conflicting labels for {name}")
            labels[name] = int(row["label"])

    npzs = sorted(NPZ_DIR.glob("*.npz"))
    if not npzs:
        raise SystemExit(f"no npz files in {NPZ_DIR}")
    missing = [p.stem for p in npzs if p.stem not in labels]
    if missing:
        raise SystemExit(f"npz volumes missing from cohort labels: {missing}")

    enc = BScanEncoder(pretrained=False, freeze=False)
    ckpt = torch.load(PROBE, weights_only=True)
    enc.load_state_dict(ckpt["encoder"], strict=True)
    enc.eval()
    for p_ in enc.parameters():
        p_.requires_grad_(False)

    manifest = {
        "purpose": "NEH native-depth embeddings re-encoded with the FINAL "
                   "V2.1 full-pool probe encoder (representation-consistent "
                   "with the final M1 policy; replaces the frozen-V2-encoder "
                   "cache for this evaluation)",
        "encoder_source": str(PROBE.relative_to(V21_ROOT)),
        "encoder_checkpoint_sha256": sha256_of(PROBE),
        "npz_dir": str(NPZ_DIR),
        "npz_read_only": True,
        "out_dir": str(out_dir.relative_to(V21_ROOT)),
        "schema": ["emb", "burden", "label", "name"],
        "burden": "zeros(N) — NEH has no lesion masks (neh convention)",
        "label_convention": "AMD=0, DME=1, Normal=0 (inert placeholder, "
                            "OOD forced-choice only — never accuracy)",
        "files": {},
    }
    t0 = time.perf_counter()
    for i, p in enumerate(npzs):
        d = np.load(p)
        imgs = torch.from_numpy(d["imgs"]).float().div_(255.0).unsqueeze(1)
        emb = encode_volume(enc, imgs, batch_size=64, device="cpu")
        n = int(emb.shape[0])
        assert n == int(d["imgs"].shape[0])
        out = out_dir / f"{p.stem}.emb.pt"
        torch.save({"emb": emb,
                    "burden": torch.zeros(n, dtype=torch.float32),
                    "label": labels[p.stem], "name": p.stem}, out)
        manifest["files"][p.stem] = {
            "n": n, "label": labels[p.stem],
            "sha256": sha256_of(out),
            "native_depth_npz": int(d["native_depth"]),
        }
        if (i + 1) % 20 == 0 or i + 1 == len(npzs):
            print(f"encoded {i + 1}/{len(npzs)}", flush=True)
    manifest["n_files"] = len(manifest["files"])
    manifest["wall_sec"] = time.perf_counter() - t0
    with open(_guard_out(out_dir / "_manifest.json", V21_ROOT), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"DONE: {len(npzs)} volumes -> {out_dir} "
          f"({manifest['wall_sec']:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

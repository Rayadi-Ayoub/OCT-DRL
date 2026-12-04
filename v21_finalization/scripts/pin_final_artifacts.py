"""SHA-256-pin every final V2.1 artifact into reports/FINAL_ARTIFACT_HASHES.md
(sealed spec reports/V21_FINAL_MODEL_SPEC.md §2: "artifacts hash-pinned
(SHA-256) and listed in the final report").

Pinned set:
  * full-pool final probe (checkpoint + sidecar);
  * all 160 final-pool embeddings (data/embeddings_final/*.emb.pt) — per-file
    hashes, plus the pool CSV;
  * the M1 config and the final split CSVs;
  * all 3 final policy seeds: ckpt_best.pt, ckpt_last.pt, run_manifest.json;
  * the re-encoded NEH final embeddings manifest + all 148 files;
  * the NEH dev-aware evaluation outputs (run_metrics, manifests, summary);
  * the evaluation/training code files (code hash pins, feasibility §4.3).

Usage (from v21_finalization root):
  python scripts/pin_final_artifacts.py
"""

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

V21_ROOT = Path(__file__).resolve().parents[1]


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True, cwd=V21_ROOT).stdout.strip()
    except Exception:
        return "unknown"


def collect() -> dict[str, list[tuple[str, str, int]]]:
    """section -> [(relpath, sha256, bytes)]."""
    sections: dict[str, list[tuple[str, str, int]]] = {}

    def add(section: str, path: Path):
        rel = str(path.relative_to(V21_ROOT)).replace("\\", "/")
        sections.setdefault(section, []).append(
            (rel, sha256_of(path), path.stat().st_size))

    add("Final probe (full-pool, spec §2)",
        V21_ROOT / "data/probes/final/classifier.pt")
    add("Final probe (full-pool, spec §2)",
        V21_ROOT / "data/probes/final/classifier.sidecar.json")
    add("Final probe (full-pool, spec §2)",
        V21_ROOT / "data/probes/final/fold_probe_manifest.json")

    emb = V21_ROOT / "data/embeddings_final"
    for p in sorted(emb.glob("*.emb.pt")):
        add("Final pool embeddings (160 vols, full native depth)", p)
    add("Final pool embeddings (160 vols, full native depth)",
        emb / "_pool.csv")

    add("Final policy config + splits (spec §1/§2)",
        V21_ROOT / "configs/m1_fractional.json")
    for f in ("final_train.csv", "final_val.csv"):
        add("Final policy config + splits (spec §1/§2)",
            V21_ROOT / "data/folds" / f)

    for seed in (0, 1, 2):
        d = V21_ROOT / "results/final_model" / f"seed{seed}"
        for f in ("ckpt_best.pt", "ckpt_last.pt", "run_manifest.json"):
            add(f"Final policy seed{seed} (results/final_model/seed{seed})",
                d / f)

    neh = V21_ROOT / "data/embeddings_neh_final"
    add("NEH final embeddings (re-encoded with the final encoder)",
        neh / "_manifest.json")
    for p in sorted(neh.glob("*.emb.pt")):
        add("NEH final embeddings (re-encoded with the final encoder)", p)

    ev = V21_ROOT / "results/neh_dev_aware"
    if ev.exists():
        for p in sorted(ev.rglob("*.json")):
            add("NEH dev-aware evaluation outputs (development-aware, "
                "exploratory supplement)", p)

    for f in ("src/probes/fold_probe.py", "scripts/train_final.py",
              "scripts/extract_neh_final_embeddings.py",
              "scripts/eval_neh_final.py", "src/eval_v21.py",
              "src/env/oct_navigation_env_v21.py",
              "src/agents/masked_dqn_v21.py"):
        add("Code pins (evaluator/training code hashes, feasibility §4.3)",
            V21_ROOT / f)

    return sections


def main() -> int:
    sections = collect()
    out = V21_ROOT / "reports" / "FINAL_ARTIFACT_HASHES.md"
    lines = [
        "# V2.1 Final Artifact Hashes (SHA-256)",
        "",
        f"Generated: {datetime.now(tz=timezone.utc).isoformat()}  ",
        f"git HEAD at pin time: `{git_head()}`  ",
        "Pinned per sealed spec `reports/V21_FINAL_MODEL_SPEC.md` §2 "
        "('artifacts hash-pinned (SHA-256) and listed in the final report'). "
        "Any artifact whose hash differs from this table is not the frozen "
        "final artifact.",
        "",
    ]
    total = 0
    for section, rows in sections.items():
        lines.append(f"## {section}")
        lines.append("")
        lines.append("| file | SHA-256 | bytes |")
        lines.append("|---|---|---|")
        for rel, h, size in rows:
            lines.append(f"| `{rel}` | `{h}` | {size} |")
            total += 1
        lines.append("")
    lines.append(f"Total pinned files: {total}")
    lines.append("")
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out} ({total} files pinned)")
    # machine-readable twin
    twin = V21_ROOT / "results" / "final_artifact_hashes.json"
    with open(twin, "w") as f:
        json.dump({"generated_utc": datetime.now(tz=timezone.utc).isoformat(),
                   "git_head": git_head(),
                   "sections": {k: [{"file": r, "sha256": h, "bytes": b}
                                    for r, h, b in v]
                                for k, v in sections.items()}}, f, indent=1)
    print(f"wrote {twin}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

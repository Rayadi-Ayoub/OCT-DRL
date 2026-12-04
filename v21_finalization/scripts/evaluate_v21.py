"""V2.1 Phase-1 evaluation CLI (sealed protocol §6/§8, addendum A1 §4).

Drives src/eval_v21.py over a runs directory (campaign mode) or a single
explicit checkpoint (ad-hoc/smoke mode). Resumable: a run whose output
directory already contains a COMPLETE eval_manifest.json is skipped;
existing outputs are never overwritten without --overwrite.

Campaign mode (discovers results/runs/{config}__seed{S}__fold{F}/):
  PYTHONPATH=. python scripts/evaluate_v21.py --runs results/runs \
      --out results/eval [--configs m2_mask_state ...] [--seeds 0,1,2] \
      [--folds 0,1,2,3,4] [--checkpoint NAME] [--aggregate-only] [--overwrite]

Single-checkpoint mode (smoke / ad-hoc):
  PYTHONPATH=. python scripts/evaluate_v21.py --single \
      --checkpoint path/to/agent.pt --config configs/m2_mask_state.json \
      --fold 0 --seed 0 --out results/eval/<label> [--synthetic] [--overwrite]

Checkpoint discovery in campaign mode: within each run directory the first
existing name from --checkpoint candidates (default: checkpoint_best.pt,
agent_best.pt, best.pt, checkpoint_final.pt, agent_final.pt, final.pt,
checkpoint.pt, agent.pt). "best" names are preferred per protocol §7
(best-CV-validation-reward checkpoint selection); the discovered name is
recorded in the manifest.

Config resolution in campaign mode: (1) configs/{run-prefix}.json where the
run prefix is the directory name before "__seed"; (2) any configs/*.json
whose "name".lower() equals the prefix; (3) run-dir config_snapshot.json /
run_manifest.json with an embedded config. M3 screen runs (grid points) must
carry (1)/(3) produced by the training campaign; the F3 grid coefficients
inside the config's "env" block are used as-is.

Aggregation (--aggregate-only or automatically after campaign evaluation):
pooled out-of-fold across the 5 folds (83 labeled volumes when complete),
per seed and 3-seed mean+-SD, written to <out>/aggregate/aggregate_oof.json.
"""

# COPIED from v21_research/scripts/evaluate_v21.py @ a046f819b279d83eddf74c3cdcf9c0a8e424888f into v21_finalization
# for the bounded M4 experiment (sealed pre-registration
# reports/V21_FINALIZATION_PREREGISTRATION.md section 9). The
# v21_research original is READ-ONLY; edit only this copy.
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

V21_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V21_ROOT))

from src.eval_v21 import aggregate_oof, evaluate_run  # noqa: E402

CKPT_CANDIDATES = ("checkpoint_best.pt", "agent_best.pt", "best.pt",
                   "checkpoint_final.pt", "agent_final.pt", "final.pt",
                   "checkpoint.pt", "agent.pt")


def load_config_for_run(run_dir: Path) -> dict:
    """Resolve the config for a run directory (see module docstring)."""
    # Authoritative source first: the run's own manifest carries the fully
    # resolved config (incl. the M3 grid point actually trained).
    mp = run_dir / "run_manifest.json"
    if mp.exists():
        with open(mp) as f:
            man = json.load(f)
        rc = man.get("resolved_config")
        if rc and "env" in rc and "agent" in rc:
            return rc
    prefix = run_dir.name.split("__seed")[0]
    direct = V21_ROOT / "configs" / f"{prefix}.json"
    if direct.exists():
        with open(direct) as f:
            return json.load(f)
    for p in sorted((V21_ROOT / "configs").glob("*.json")):
        with open(p) as f:
            cfg = json.load(f)
        if cfg.get("name", "").lower() == prefix.lower():
            return cfg
    for name in ("config_snapshot.json", "run_manifest.json"):
        p = run_dir / name
        if p.exists():
            with open(p) as f:
                snap = json.load(f)
            if "config" in snap and "env" in snap["config"]:
                return snap["config"]
            if "env" in snap and "agent" in snap:
                return snap
    raise SystemExit(f"cannot resolve config for run dir {run_dir}")


def find_checkpoint(run_dir: Path, candidates) -> Path:
    for name in candidates:
        p = run_dir / name
        if p.is_file():
            return p
        sub = run_dir / "checkpoints" / name
        if sub.is_file():
            return sub
    pts = sorted(run_dir.rglob("*.pt"))
    if pts:
        return pts[0]
    raise SystemExit(f"no checkpoint (.pt) found under {run_dir}")


def discover_runs(runs_dir: Path) -> list[Path]:
    # Screen runs (suffix "__screen") are coefficient-screening artifacts,
    # not evaluation arms (protocol addendum A1 §2); excluded by design.
    return sorted(d for d in runs_dir.iterdir()
                  if d.is_dir() and "__seed" in d.name and "__fold" in d.name
                  and not d.name.endswith("__screen"))


def parse_run_name(name: str) -> tuple[str, int, int]:
    name = name.removesuffix("__screen")
    prefix, rest = name.split("__seed", 1)
    seed_s, fold_s = rest.split("__fold", 1)
    return prefix, int(seed_s), int(fold_s)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path, default=V21_ROOT / "results" / "runs",
                    help="campaign runs directory")
    ap.add_argument("--out", type=Path, default=V21_ROOT / "results" / "eval",
                    help="evaluation output root")
    ap.add_argument("--configs", nargs="*", default=None,
                    help="restrict to these run-name prefixes")
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--folds", nargs="*", type=int, default=None)
    ap.add_argument("--checkpoint", nargs="*", default=list(CKPT_CANDIDATES),
                    help="checkpoint filename candidates, in priority order")
    ap.add_argument("--aggregate-only", action="store_true",
                    help="skip per-run evaluation; aggregate existing outputs")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--single", action="store_true",
                    help="single-checkpoint mode (requires --checkpoint path "
                         "as a single existing file, --config, --fold, "
                         "--seed)")
    ap.add_argument("--config", type=Path, default=None,
                    help="single mode: config JSON")
    ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--synthetic", action="store_true",
                    help="single mode: mark the checkpoint as synthetic "
                         "(e.g. randomly initialized, not trained)")
    ap.add_argument("--label", default=None,
                    help="single mode: output subdirectory name")
    args = ap.parse_args()

    if args.single:
        ckpts = [Path(c) for c in args.checkpoint]
        if len(ckpts) != 1 or not ckpts[0].is_file():
            raise SystemExit("--single requires --checkpoint to be exactly "
                             "one existing .pt file")
        if args.config is None or args.fold is None or args.seed is None:
            raise SystemExit("--single requires --config, --fold, --seed")
        with open(args.config) as f:
            cfg = json.load(f)
        label = args.label or f"{Path(args.config).stem}__seed{args.seed}" \
                                f"__fold{args.fold}__adhoc"
        res = evaluate_run(cfg, args.fold, args.seed, ckpts[0],
                           args.out / label, overwrite=args.overwrite,
                           synthetic=args.synthetic, run_label=label)
        d = res["diagnostics_volume_headline"]
        print(f"[{label}] volumes {d['n_correct']}/{d['n_volumes']} "
              f"acc {d['accuracy']:.3f}  "
              f"trunc {res['diagnostics_episode_secondary']['truncation_rate']:.3f}"
              f"  dup-select {res['navigation']['structural_zero_checks']['duplicate_select_total']}"
              f"  invalid-stop {res['navigation']['structural_zero_checks']['invalid_stop_total']}")
        return 0

    if not args.aggregate_only:
        run_dirs = discover_runs(args.runs) if args.runs.is_dir() else []
        if not run_dirs:
            print(f"no run directories under {args.runs} "
                  "(campaign not started?) — nothing to evaluate")
        for rd in run_dirs:
            prefix, seed, fold = parse_run_name(rd.name)
            if args.configs and prefix not in args.configs:
                continue
            if args.seeds is not None and seed not in args.seeds:
                continue
            if args.folds is not None and fold not in args.folds:
                continue
            out_dir = args.out / rd.name
            if (out_dir / "eval_manifest.json").exists() \
                    and not args.overwrite:
                print(f"skip {rd.name} (complete; use --overwrite)")
                continue
            cfg = load_config_for_run(rd)
            ckpt = find_checkpoint(rd, args.checkpoint)
            res = evaluate_run(cfg, fold, seed, ckpt, out_dir,
                               overwrite=args.overwrite, run_label=rd.name)
            d = res["diagnostics_volume_headline"]
            print(f"[{rd.name}] {d['n_correct']}/{d['n_volumes']} "
                  f"acc {d['accuracy']:.3f} (ckpt {ckpt.name})")

    agg_dir = args.out / "aggregate"
    if (args.out.is_dir() and
            any((d / "eval_manifest.json").exists()
                for d in args.out.iterdir() if d.is_dir()
                and d.name != "aggregate")):
        out = aggregate_oof(args.out, agg_dir, overwrite=True)
        print(f"aggregate -> {agg_dir / 'aggregate_oof.json'} "
              f"({out['n_runs_included']} runs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Build strict PATIENT-level V2 splits for the OCT-DRL project.

Reads the frozen V1 splits (data/splits/{train,val,test}.csv), regroups every
volume by true patient id, and writes leakage-free splits to
data/splits/v2/{train,val,test}.csv plus data/splits/v2/split_metadata.json.

Grouping rule (verified against the cohort, see reports/v2_patient_split_audit.md):
  patient_id = disease prefix + FIRST TWO digits of the case identifier.
  - Labeled rows:   case_id == patient_id            (e.g. AMD37), eye_id in {01,02,03}
  - Unlabeled rows: case_id == '<patient><eye>_unlabeled' (e.g. AMD4502_unlabeled
                    -> patient AMD45, eye 02). Grouping by case_id alone would
                    treat two eyes of one patient as two patients.

Hard guarantees enforced BEFORE anything is written:
  * one disease per patient, homogeneous labeled-status per patient
  * stratified assignment keeps each patient (all eyes/volumes/masks) in
    exactly one split; patient/eye/volume pairwise intersections are EMPTY
  * coverage: every V1 row appears exactly once across the V2 splits
  * refuses to overwrite any existing output

Deterministic: master seed 20261024; per-stratum sub-seeds derived from it.
No test metrics are computed; test.csv rows are only re-routed by identity.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MASTER_SEED = 20261024

REPO = Path(__file__).resolve().parents[2]
V1_DIR = REPO / "data" / "splits"
OUT_DIR = REPO / "data" / "splits" / "v2"

# Same schema as V1 splits.
COLUMNS = ["name", "disease", "labeled", "n_slices", "case_id", "eye_id",
           "pic_id", "max_burden", "lesion_slices", "label"]

# Volume targets for the labeled strata chosen for statistical continuity with
# the historical evaluation cohorts: labeled val ~= 18 volumes, labeled
# test ~= 21 volumes (V1: exactly 18 and 21). 62:42 split of the 104 labeled
# volumes between AMD/DME gives 11/7 for val and 13/8 for test.
LABELED_VOL_TARGETS = {  # (disease) -> {split: target labeled volumes}
    "AMD": {"train": 38, "val": 11, "test": 13},   # 62 vols / 43 patients
    "DME": {"train": 27, "val": 7, "test": 8},     # 42 vols / 37 patients
}
# Patient targets for the unlabeled strata. Set so that the GLOBAL patient
# ratio lands near 65/15/20 once the labeled strata (driven by the 18/21
# labeled-volume continuity targets) are accounted for.
UNLABELED_PATIENT_TARGETS = {  # (disease) -> {split: target patients}
    "AMD": {"train": 23, "val": 3, "test": 4},     # 30 patients / 44 vols
    "DME": {"train": 18, "val": 3, "test": 4},     # 25 patients / 44 vols
}
SPLIT_ORDER = ["train", "val", "test"]  # deterministic tie-break order


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def load_v1() -> pd.DataFrame:
    frames = []
    for split in SPLIT_ORDER:
        df = pd.read_csv(V1_DIR / f"{split}.csv")
        if list(df.columns) != COLUMNS:
            sys.exit(f"FATAL: V1 {split}.csv schema drifted: {list(df.columns)}")
        frames.append(df)
    allv = pd.concat(frames, ignore_index=True)
    if allv["name"].duplicated().any():
        sys.exit("FATAL: duplicate volume names inside V1 splits")
    return allv


def patient_id(case_id: str) -> str:
    """Disease prefix + first two digits; validates the full case_id shape."""
    import re
    m = re.fullmatch(r"(AMD|DME)\d{2}(?:\d{2}_unlabeled)?", case_id)
    if not m:
        sys.exit(f"FATAL: unparseable case_id {case_id!r}; grouping rule broken")
    return case_id[:5]


def build_patient_table(allv: pd.DataFrame) -> pd.DataFrame:
    allv = allv.copy()
    allv["patient_id"] = allv["case_id"].map(patient_id)
    g = allv.groupby("patient_id").agg(
        disease=("disease", "first"),
        n_disease=("disease", "nunique"),
        vols=("name", "count"),
        n_labeled=("labeled", "sum"),
        n_unlabeled=("labeled", lambda s: int((~s).sum())),
    )
    if (g["n_disease"] > 1).any():
        bad = g[g["n_disease"] > 1].index.tolist()
        sys.exit(f"FATAL: patients with >1 disease: {bad}")
    if ((g["n_labeled"] > 0) & (g["n_unlabeled"] > 0)).any():
        bad = g[(g["n_labeled"] > 0) & (g["n_unlabeled"] > 0)].index.tolist()
        sys.exit(f"FATAL: patients mixing labeled/unlabeled volumes: {bad}")
    g["has_labeled"] = g["n_labeled"] > 0
    return allv, g.reset_index()


def assign_stratum(patients: pd.DataFrame, targets: dict, unit: str,
                   sub_seed: int) -> dict:
    """Greedy deficit assignment. `unit` is the column whose per-patient mass
    counts against the targets ('vols' for labeled strata, 'patients' constant
    1 for unlabeled strata). Returns {patient_id: split}."""
    rng = np.random.default_rng(sub_seed)
    pts = patients.copy()
    pts["mass"] = pts["vols"] if unit == "vols" else 1
    pts["_shuffle"] = rng.random(len(pts))
    # Largest patients first; ties broken by the seeded shuffle.
    pts = pts.sort_values(["mass", "_shuffle"], ascending=[False, True],
                          kind="mergesort")
    current = {s: 0 for s in SPLIT_ORDER}
    assignment = {}
    for row in pts.itertuples():
        deficits = {s: targets[s] - current[s] for s in SPLIT_ORDER}
        split = max(SPLIT_ORDER, key=lambda s: deficits[s])
        assignment[row.patient_id] = split
        current[split] += row.mass
    return assignment


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=MASTER_SEED)
    args = ap.parse_args()

    outputs = [OUT_DIR / f"{s}.csv" for s in SPLIT_ORDER] + [
        OUT_DIR / "split_metadata.json"]
    existing = [str(p) for p in outputs if p.exists()]
    if existing:
        sys.exit(f"FATAL: refusing to overwrite existing outputs: {existing}")

    allv, patients = build_patient_table(load_v1())

    assignment = {}
    stratum_report = {}
    idx = 0
    for (disease, has_lab), grp in patients.groupby(["disease", "has_labeled"]):
        if has_lab:
            targets = LABELED_VOL_TARGETS[disease]
            unit = "vols"
        else:
            targets = UNLABELED_PATIENT_TARGETS[disease]
            unit = "patients"
        sub_seed = args.seed * 10 + idx
        idx += 1
        got = assign_stratum(grp, targets, unit, sub_seed)
        assignment.update(got)
        achieved = {s: 0 for s in SPLIT_ORDER}
        for pid, s in got.items():
            achieved[s] += int(grp.set_index("patient_id").loc[pid, "vols"])
        stratum_report[f"{disease}|labeled={has_lab}"] = {
            "unit": unit, "sub_seed": sub_seed,
            "patients": int(len(grp)), "volumes": int(grp["vols"].sum()),
            "targets": targets, "achieved_volumes": achieved,
        }

    allv["split"] = allv["patient_id"].map(assignment)
    if allv["split"].isna().any():
        sys.exit("FATAL: unassigned patients remain")

    # ---- validation (all must pass BEFORE writing) ----
    errors = []
    splits = {s: allv[allv["split"] == s] for s in SPLIT_ORDER}
    for i, a in enumerate(SPLIT_ORDER):
        for b in SPLIT_ORDER[i + 1:]:
            for key in ("patient_id", "name"):
                inter = set(splits[a][key]) & set(splits[b][key])
                if inter:
                    errors.append(f"{a}/{b} overlap on {key}: {sorted(inter)}")
    v1_names = sorted(allv["name"])
    v2_names = sorted(n for s in splits.values() for n in s["name"])
    if v1_names != v2_names:
        errors.append("coverage mismatch: V2 names != V1 names")
    if len(v2_names) != len(set(v2_names)):
        errors.append("duplicate volumes across V2 splits")
    if errors:
        sys.exit("FATAL: validation failed, nothing written:\n" +
                 "\n".join(errors))

    # ---- write ----
    OUT_DIR.mkdir(parents=True, exist_ok=False)
    for s in SPLIT_ORDER:
        out = splits[s].sort_values("name", kind="mergesort")[COLUMNS]
        out.to_csv(OUT_DIR / f"{s}.csv", index=False)

    def stats(df: pd.DataFrame) -> dict:
        return {
            "patients": int(df["patient_id"].nunique()),
            "volumes": int(len(df)),
            "eyes": int(df[["patient_id", "eye_id"]].drop_duplicates()
                         .shape[0]),
            "disease_patients": df.groupby("patient_id")["disease"].first()
                                  .value_counts().to_dict(),
            "labeled_volumes": int(df["labeled"].sum()),
            "unlabeled_volumes": int((~df["labeled"]).sum()),
        }

    metadata = {
        "master_seed": args.seed,
        "created_by": "experiments/v2_patient_clean/make_patient_split.py",
        "grouping": ("patient_id = disease prefix + first two digits of "
                     "case_id; unlabeled case_ids '<patient><eye>_unlabeled' "
                     "collapse to their patient"),
        "stratification": "disease x labeled-status; greedy seeded deficit "
                          "assignment per stratum",
        "targets": {
            "labeled_val_volumes": 18, "labeled_test_volumes": 21,
            "patient_ratio": "65/15/20 train/val/test",
        },
        "strata": stratum_report,
        "splits": {s: stats(splits[s]) for s in SPLIT_ORDER},
        "provenance": {
            "derived_from": "V1 rows regrouped by patient_id; no rows added, "
                            "removed, or edited",
            "v1_md5": {s: md5(V1_DIR / f"{s}.csv") for s in SPLIT_ORDER},
            "v1_rows": {s: int(len(pd.read_csv(V1_DIR / f"{s}.csv")))
                        for s in SPLIT_ORDER},
        },
        "validation": {
            "patient_overlap_pairwise": "empty (checked pre-write)",
            "volume_overlap_pairwise": "empty (checked pre-write)",
            "coverage": "every V1 volume exactly once across V2 splits",
        },
    }
    with open(OUT_DIR / "split_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"seed={args.seed}")
    for s in SPLIT_ORDER:
        print(f"  {s}: {stats(splits[s])}")
    lab_val = int(splits["val"]["labeled"].sum())
    lab_test = int(splits["test"]["labeled"].sum())
    print(f"labeled val volumes={lab_val} (target 18), "
          f"labeled test volumes={lab_test} (target 21)")


if __name__ == "__main__":
    main()

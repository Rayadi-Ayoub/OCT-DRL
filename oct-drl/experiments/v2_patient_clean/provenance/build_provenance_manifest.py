"""Provenance cross-check: raw figshare release vs processed npz vs V2 splits.

Amendment 2 of the V2 rebuild. Evidence-only; reads:
  - data/raw_current_figshare_release/AMD_DME_3D_Dataset.7z  (listing only)
  - data/processed/*.npz + metadata.csv
  - data/splits/v2/{train,val,test}.csv  (identity columns only; NO metrics)
Writes:
  - experiments/v2_patient_clean/provenance/raw_archive_listing.txt
  - experiments/v2_patient_clean/provenance/provenance_manifest.csv
  - experiments/v2_patient_clean/provenance/provenance_summary.json
Deterministic; no seeds needed (pure parsing/joins).
"""

import json
import re
import subprocess
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[3]
ARCHIVE = REPO / "data" / "raw_current_figshare_release" / "AMD_DME_3D_Dataset.7z"
SEVEN_Z = "C:/Users/you/Desktop/Drlkimi/tools/7z.exe"
OUT_DIR = Path(__file__).resolve().parent

LISTING = OUT_DIR / "raw_archive_listing.txt"


def list_archive() -> list[str]:
    """Return tif paths inside the archive; cache the full `7z l` output."""
    if LISTING.exists():
        text = LISTING.read_text(encoding="utf-8")
    else:
        r = subprocess.run([SEVEN_Z, "l", str(ARCHIVE)],
                           capture_output=True, text=True, check=True)
        text = r.stdout
        LISTING.write_text(text, encoding="utf-8")
    paths = []
    for line in text.splitlines():
        m = re.search(r"(AMD_DME_3D_Dataset\\\S+\.tiff?)$", line, re.I)
        if m:
            paths.append(m.group(1))
    return sorted(paths)


def parse_raw_path(p: str) -> dict:
    parts = p.split("\\")
    # labeled:   AMD_DME_3D_Dataset\<AMD|DME>_labeled\<input|label>\<file>.tif
    # unlabeled: AMD_DME_3D_Dataset\<AMD|DME>_unlabeled\<file>.tif
    cohort, fname = parts[1], parts[-1]
    kind = parts[2] if len(parts) == 4 else None
    disease, lab_status = cohort.split("_")
    stem = Path(fname).stem
    is_mask = stem.endswith("_mask")
    vol = stem[:-5] if is_mask else stem
    return {"raw_path": p, "raw_cohort_dir": cohort, "disease": disease,
            "raw_labeled": lab_status == "labeled", "is_mask": is_mask,
            "volume": vol}


def grammar(volume: str) -> dict:
    """EXACT naming grammar of the release: (Disease)(Case)(Eye).tif, 6 chars.

    Labeled pool:   AMD0101..DME37xx, 4 digits = 2-digit case + 2-digit eye.
    Unlabeled pool: <case><eye>_unlabeled embedded in stem? -> verify here.
    """
    m = re.fullmatch(r"(AMD|DME)(\d{2})(\d{2})", volume)
    if m:
        return {"volume": volume, "grammar": "DISEASE+CC+EE",
                "patient_key": volume[:5], "eye": m.group(3), "pic": None}
    m = re.fullmatch(r"(AMD|DME)(\d{2})(\d{2})_unlabeled", volume)
    if m:
        return {"volume": volume, "grammar": "DISEASE+CC+EE_unlabeled",
                "patient_key": volume[:5], "eye": m.group(3), "pic": None}
    return {"volume": volume, "grammar": "UNPARSED",
            "patient_key": None, "eye": None, "pic": None}


def main() -> None:
    paths = list_archive()
    rows = [parse_raw_path(p) for p in paths]
    df = pd.DataFrame(rows)

    vols = (df[~df["is_mask"]]
            [["volume", "raw_cohort_dir", "disease", "raw_labeled", "raw_path"]]
            .copy())
    mask_vols = set(df[df["is_mask"]]["volume"])
    vols["has_mask_in_raw"] = vols["volume"].isin(mask_vols)

    g = pd.DataFrame([grammar(v) for v in vols["volume"]])
    vols = vols.merge(g, on="volume", how="left")

    # --- join to processed ---
    proc_dir = REPO / "data" / "processed"
    npz = {p.stem for p in proc_dir.glob("*.npz")}
    vols["processed_npz"] = vols["volume"].isin(npz)

    meta = pd.read_csv(proc_dir / "metadata.csv")
    vols = vols.merge(meta[["name", "n_slices", "max_burden", "lesion_slices"]],
                      left_on="volume", right_on="name", how="left")

    # --- join to V2 splits (identity only) ---
    split_map = {}
    for s in ("train", "val", "test"):
        sp = pd.read_csv(REPO / "data" / "splits" / "v2" / f"{s}.csv",
                         usecols=["name", "case_id", "eye_id"])
        for n, c, e in sp.itertuples(index=False):
            split_map[n] = {"v2_split": s, "v2_case_id": c, "v2_eye_id": e}
    vols["v2_split"] = vols["volume"].map(lambda v: split_map.get(v, {}).get("v2_split"))
    vols["v2_case_id"] = vols["volume"].map(lambda v: split_map.get(v, {}).get("v2_case_id"))
    vols["v2_eye_id"] = vols["volume"].map(lambda v: split_map.get(v, {}).get("v2_eye_id"))

    vols = vols.sort_values("volume", kind="mergesort")
    vols.to_csv(OUT_DIR / "provenance_manifest.csv", index=False)

    # ================= analysis =================
    summary = {}
    summary["raw_files_total"] = int(len(df))
    summary["raw_volume_tifs"] = int((~df["is_mask"]).sum())
    summary["raw_mask_tifs"] = int(df["is_mask"].sum())
    summary["raw_cohort_dirs"] = df[~df["is_mask"]].groupby(
        "raw_cohort_dir")["volume"].count().to_dict()
    summary["grammar_counts"] = vols["grammar"].value_counts().to_dict()
    summary["volumes_without_npz"] = sorted(
        vols.loc[~vols["processed_npz"], "volume"])
    summary["volumes_without_v2_split"] = sorted(
        vols.loc[vols["v2_split"].isna(), "volume"])
    summary["masks_without_volume_tif"] = sorted(mask_vols - set(vols["volume"]))
    summary["labeled_volumes_without_mask"] = sorted(
        vols.loc[vols["raw_labeled"] & ~vols["has_mask_in_raw"], "volume"])

    # patient counts at each grouping level
    pat = vols.groupby("patient_key").agg(
        disease=("disease", "first"),
        n_disease=("disease", "nunique"),
        n_vol=("volume", "count"),
        eyes=("eye", lambda s: sorted(set(s))),
        n_labeled=("raw_labeled", "sum"),
        raw_dirs=("raw_cohort_dir", lambda s: sorted(set(s))),
    ).reset_index()
    summary["n_patients_2digit"] = int(len(pat))
    summary["patients_multi_disease"] = sorted(
        pat.loc[pat["n_disease"] > 1, "patient_key"])
    summary["patients_mixed_labeled_status"] = sorted(
        pat.loc[(pat["n_labeled"] > 0) &
                (pat["n_labeled"] < pat["n_vol"]), "patient_key"])
    summary["patients_spanning_labeled_and_unlabeled_dirs"] = sorted(
        pat.loc[pat["raw_dirs"].map(len) > 1, "patient_key"])
    summary["eye_values"] = sorted(vols["eye"].dropna().unique().tolist())
    summary["patient_vol_hist"] = (pat["n_vol"].value_counts()
                                   .sort_index().to_dict())
    summary["patients_by_disease"] = (pat.groupby("disease")["patient_key"]
                                      .count().to_dict())
    summary["patients_labeled_pool"] = int((pat["n_labeled"] > 0).sum())
    summary["patients_unlabeled_only"] = int((pat["n_labeled"] == 0).sum())
    summary["patient_id_ranges"] = {
        d: sorted(pat.loc[pat["disease"] == d, "patient_key"].tolist())
        for d in ("AMD", "DME")}

    # do 2-digit keys ever appear in BOTH labeled and unlabeled cohort dirs?
    # (would mean the key is shared by structurally different pools)
    summary["n_volumes_per_patient_labeled_pool"] = (
        pat[pat["n_labeled"] > 0]["n_vol"].value_counts().sort_index().to_dict())
    summary["n_volumes_per_patient_unlabeled_pool"] = (
        pat[pat["n_labeled"] == 0]["n_vol"].value_counts().sort_index().to_dict())

    # eye-level: does any (patient, eye) hold >1 volume? (repeat scans / PictureID)
    pe = vols.groupby(["patient_key", "eye"])["volume"].count()
    summary["patient_eye_with_multiple_volumes"] = {
        f"{p}/{e}": int(c) for (p, e), c in pe.items() if c > 1}

    # cross-check with metadata.csv parse (case_id/eye_id columns)
    mm = vols["volume"] != vols["name"]
    summary["raw_vs_metadata_name_mismatch"] = sorted(vols.loc[mm, "volume"])

    with open(OUT_DIR / "provenance_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps({k: v for k, v in summary.items()
                      if k != "patient_id_ranges"}, indent=2))


if __name__ == "__main__":
    main()

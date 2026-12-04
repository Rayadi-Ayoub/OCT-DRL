"""Stream-extract the AMD_DME_3D_Dataset.7z archive one volume at a time.

Disk is tight (archive ~20 GB, extracted data would be >60 GB), so we:
  1. list entries inside the 7z
  2. extract ONE volume tiff (+ its mask tiff) to a temp dir
  3. load with tifffile, preprocess, save a compact .npz to --out
  4. delete the temp tiff, move to the next volume
  5. optionally delete the archive at the end (--delete-archive)

Each output .npz contains:
  imgs          uint8   (512, 224, 224)   B-scan order preserved (axis 0)
  mask          uint8   (512, 128, 128)   lesion mask (0/1), only for labeled vols
  lesion_burden float32 (512,)            fraction of lesion pixels per B-scan
  disease       str                      'AMD' | 'DME'
  name          str                      original tiff stem, e.g. 'AMD0101'

Usage:
  python -m src.preprocessing.extract_dataset \
      --archive data/raw/AMD_DME_3D_Dataset.7z \
      --out data/processed \
      --img-size 224 --mask-size 128
"""

import argparse
import re
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from PIL import Image
from tqdm import tqdm


def list_entries(archive: Path) -> list[str]:
    out = subprocess.run(
        ["7z", "l", "-slt", str(archive)], capture_output=True, text=True, check=True
    ).stdout
    entries = []
    for line in out.splitlines():
        if line.startswith("Path = "):
            p = line[len("Path = "):].strip()
            if p.lower().endswith((".tif", ".tiff")) and p != archive.name:
                entries.append(p)
    return entries


def parse_name(stem: str) -> dict:
    """AMD0101 -> case AMD01, eye 01, picture 01 (dataset naming convention)."""
    m = re.match(r"(AMD|DME)(\d+)(\d{2})$", stem)
    if m:  # case | eye | picture
        case, eye, pic = m.group(1) + m.group(2), m.group(3), None
        return {"case_id": case, "eye_id": eye, "pic_id": pic}
    return {"case_id": stem, "eye_id": stem, "pic_id": None}


def volume_pairs(entries: list[str]) -> dict[str, dict]:
    """Pair each volume tiff with its _mask.tiff."""
    vols: dict[str, dict] = {}
    for e in entries:
        stem = Path(e).stem
        if stem.endswith("_mask"):
            vols.setdefault(stem[:-5], {})["mask"] = e
        else:
            vols.setdefault(stem, {})["img"] = e
    return vols


def extract_one(archive: Path, entries: list[str], tmpdir: Path) -> dict[str, Path]:
    subprocess.run(
        ["7z", "e", "-y", str(archive), *entries, f"-o{tmpdir}"],
        capture_output=True, check=True,
    )
    return {Path(e).stem: tmpdir / Path(e).name for e in entries}


def normalize_uint8(vol: np.ndarray) -> np.ndarray:
    """Per-volume robust min-max to uint8 (OCT dynamic range varies a lot)."""
    lo, hi = np.percentile(vol, (1, 99))
    if hi <= lo:
        hi = lo + 1
    return np.clip((vol - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)


def resize_stack(stack: np.ndarray, size: int) -> np.ndarray:
    """Resize each 2D slice (last two axes) to size x size. Returns uint8."""
    n = stack.shape[0]
    out = np.empty((n, size, size), dtype=np.uint8)
    for i in range(n):
        out[i] = np.asarray(
            Image.fromarray(stack[i]).resize((size, size), Image.BILINEAR)
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--mask-size", type=int, default=128)
    ap.add_argument("--delete-archive", action="store_true")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    print("listing archive contents ...")
    entries = list_entries(args.archive)
    vols = volume_pairs(entries)
    print(f"found {len(vols)} volumes "
          f"({sum(1 for v in vols.values() if 'mask' in v)} labeled)")

    meta_rows = []
    skipped = 0
    CHUNK = 16  # volumes per 7z call: ~aligns with solid blocks
    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        tmpdir = Path(tmp)
        items = sorted(vols.items())
        for c0 in range(0, len(items), CHUNK):
            chunk = items[c0:c0 + CHUNK]
            all_files = [f for _, fs in chunk for f in fs.values()]
            t0 = time.time()
            subprocess.run(
                ["7z", "e", "-y", str(args.archive), *all_files, f"-o{tmpdir}"],
                capture_output=True, check=True,
            )
            print(f"[chunk {c0}..{c0 + len(chunk) - 1}] 7z {time.time() - t0:.0f}s "
                  f"({len(all_files)} files)", flush=True)
            for stem, files in chunk:
                out_npz = args.out / f"{stem}.npz"
                extracted = {Path(e).stem: tmpdir / Path(e).name
                             for e in files.values()}
                if out_npz.exists():  # resumable: skip already-processed
                    for p in extracted.values():
                        p.unlink(missing_ok=True)
                    skipped += 1
                    continue
                if not extracted[stem].exists():
                    subprocess.run(
                        ["7z", "e", "-y", str(args.archive),
                         *files.values(), f"-o{tmpdir}"],
                        capture_output=True, check=True)
                t1 = time.time()
                raw = tifffile.imread(extracted[stem])
                # axis 0 = B-scan index (volumetric tiff pages)
                raw = normalize_uint8(raw)
                imgs = resize_stack(raw, args.img_size)

                burden = np.zeros(raw.shape[0], dtype=np.float32)
                mask_small = np.zeros(
                    (raw.shape[0], args.mask_size, args.mask_size),
                    dtype=np.uint8)
                if "mask" in files:
                    mstem = stem + "_mask"
                    mraw = tifffile.imread(extracted[mstem]) > 0
                    if mraw.shape != raw.shape:  # align slice count if needed
                        mraw = mraw[: raw.shape[0]]
                    burden = mraw.mean(axis=(1, 2)).astype(np.float32)
                    mask_small = (resize_stack(mraw.astype(np.uint8) * 255,
                                               args.mask_size)
                                  > 127).astype(np.uint8)

                info = parse_name(stem)
                disease = "AMD" if stem.startswith("AMD") else "DME"
                t2 = time.time()
                np.savez_compressed(
                    out_npz,
                    imgs=imgs, mask=mask_small, lesion_burden=burden,
                    disease=disease, name=stem,
                )
                print(f"  {stem}: proc={t2 - t1:.1f}s "
                      f"save={time.time() - t2:.1f}s", flush=True)
                for p in extracted.values():
                    p.unlink(missing_ok=True)
                meta_rows.append({
                    "name": stem, "disease": disease,
                    "labeled": "mask" in files,
                    "n_slices": raw.shape[0],
                    **info,
                    "max_burden": float(burden.max()),
                    "lesion_slices": int((burden > 0).sum()),
                })

    if not meta_rows:  # full resume: rebuild metadata from existing npz files
        labeled_stems = {s for s, v in vols.items() if "mask" in v}
        for f in sorted(args.out.glob("*.npz")):
            z = np.load(f)
            burden = z["lesion_burden"]
            meta_rows.append({
                "name": f.stem, "disease": str(z["disease"]),
                "labeled": f.stem in labeled_stems,
                "n_slices": int(z["imgs"].shape[0]),
                **parse_name(f.stem),
                "max_burden": float(burden.max()),
                "lesion_slices": int((burden > 0).sum()),
            })
    df = pd.DataFrame(meta_rows)
    if len(df):
        df = df.sort_values("name")
        df.to_csv(args.out / "metadata.csv", index=False)
        print(df.groupby(["disease", "labeled"]).size())
        print(f"\nsaved {len(df)} volumes to {args.out}"
              + (f" ({skipped} skipped, already existed)" if skipped else ""))

    if args.delete_archive:
        args.archive.unlink()
        print("archive deleted")


if __name__ == "__main__":
    main()

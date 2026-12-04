"""Fellow-eye / repeat-scan provenance analysis (amendment 2, part 2).

Evidence sources:
  A. Archive timestamps (raw_archive_listing.txt): same-session clustering of
     volumes across DIFFERENT case keys = candidate fellow-eye pairs.
  B. Image fingerprints from data/processed/*.npz: within-case PictureID
     repeats should be near-duplicates (validates grammar); any CROSS-case
     near-duplicate = same eye under two case keys (definitive key-splitting).
  C. V2 split assignments of every candidate pair (identity columns only).

Reads data/splits/v2/*.csv for `name`->split routing only. No metrics.
Deterministic (pure computation; numpy default, no RNG).
Writes:
  experiments/v2_patient_clean/provenance/timestamp_sessions.txt
  experiments/v2_patient_clean/provenance/pairwise_fingerprint_top.txt
  experiments/v2_patient_clean/provenance/candidate_pairs.json
"""

import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
PROC = REPO / "data" / "processed"

CASE_RE = re.compile(r"(AMD|DME)(\d{2})(\d)(\d)(_unlabeled)?$")


def parse(stem: str):
    m = CASE_RE.fullmatch(stem)
    if not m:
        return None
    return {"disease": m.group(1), "case": m.group(1) + m.group(2),
            "eye": int(m.group(3)), "pic": int(m.group(4)),
            "labeled": m.group(5) is None}


# ---------- A. timestamps ----------
def load_times():
    text = (OUT / "raw_archive_listing.txt").read_text(encoding="utf-8")
    rows = []
    for line in text.splitlines():
        m = re.match(r"(\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}:\d{2}).*?  "
                     r"\S+\\((?:AMD|DME)\d{4}(?:_unlabeled)?)\.tif$", line)
        if m:
            rows.append((m.group(3),
                         datetime.fromisoformat(m.group(1) + "T" + m.group(2))))
    return dict(rows)


def session_analysis(times):
    lines = []
    by_day = {}
    for v, t in times.items():
        by_day.setdefault(t.date(), []).append((t, v))
    cross_case_pairs = {}   # (caseA, caseB) -> min gap seconds
    within_case = {}
    for day, items in sorted(by_day.items()):
        items.sort()
        lines.append(f"== {day} ({len(items)} volumes) ==")
        for i, (t, v) in enumerate(items):
            gap = ""
            if i:
                dt = (t - items[i - 1][0]).total_seconds()
                prev_case = parse(items[i - 1][1])["case"]
                cur_case = parse(v)["case"]
                tag = "SAME-CASE" if prev_case == cur_case else "cross-case"
                gap = f"  +{dt:6.0f}s {tag}"
                pair = tuple(sorted((prev_case, cur_case)))
                if prev_case != cur_case:
                    cross_case_pairs[pair] = min(
                        dt, cross_case_pairs.get(pair, 1e18))
                else:
                    within_case.setdefault(pair[0], []).append(dt)
            lines.append(f"  {t.time()}  {v}{gap}")
    return lines, cross_case_pairs, within_case


# ---------- B. image fingerprints ----------
def fingerprint(stem: str) -> np.ndarray:
    """Small deterministic descriptor robust to B-scan jitter:
    - axial mean projection (mean over B-scan axis), downsampled 224->28
    - central B-scan (index 256), downsampled 224->28
    both z-scored, concatenated."""
    z = np.load(PROC / f"{stem}.npz")
    imgs = z["imgs"]  # (512,224,224) uint8
    proj = imgs.mean(axis=0)
    central = imgs[256].astype(np.float32)
    def ds(a):
        a = a.reshape(28, 8, 28, 8).mean(axis=(1, 3))
        return (a - a.mean()) / (a.std() + 1e-8)
    return np.concatenate([ds(proj).ravel(), ds(central).ravel()])


def corr(a, b):
    return float(np.dot(a, b) / len(a))


def fingerprint_analysis(stems):
    fps = {s: fingerprint(s) for s in stems}
    rows = []
    for i, a in enumerate(stems):
        for b in stems[i + 1:]:
            pa, pb = parse(a), parse(b)
            same_case = pa["case"] == pb["case"]
            r = corr(fps[a], fps[b])
            rf = corr(fps[a], flip_fp(fps[b])) if not same_case else None
            rows.append({"a": a, "b": b, "same_case": same_case,
                         "same_disease": pa["disease"] == pb["disease"],
                         "corr": r, "corr_hflip": rf})
    return rows


def flip_fp(fp):
    half = len(fp) // 2
    def f(x):
        return x.reshape(28, 28)[:, ::-1].ravel()
    return np.concatenate([f(fp[:half]), f(fp[half:])])


def main():
    stems = sorted(p.stem for p in PROC.glob("*.npz"))
    assert all(parse(s) for s in stems), "unparseable stem"

    # grammar sanity: Eye ID digit is ALWAYS 0 in the release
    eye_digits = sorted({parse(s)["eye"] for s in stems})
    pic_digits = sorted({parse(s)["pic"] for s in stems})

    times = load_times()
    sess_lines, cross_pairs, within_case = session_analysis(times)
    (OUT / "timestamp_sessions.txt").write_text(
        "\n".join(sess_lines), encoding="utf-8")

    rows = fingerprint_analysis(stems)
    same = sorted((r for r in rows if r["same_case"]),
                  key=lambda r: -r["corr"])
    diff = sorted((r for r in rows if not r["same_case"]),
                  key=lambda r: -r["corr"])
    diff_flip = sorted((r for r in rows if not r["same_case"]),
                       key=lambda r: -r["corr_hflip"])

    with open(OUT / "pairwise_fingerprint_top.txt", "w") as f:
        f.write("TOP WITHIN-CASE (PictureID repeats; sanity check, expect ~1)\n")
        for r in same[:40]:
            f.write(f"  {r['corr']:+.4f}  {r['a']}  {r['b']}\n")
        sc = [r["corr"] for r in same]
        f.write(f"within-case n={len(sc)} min={min(sc):+.4f} "
                f"median={float(np.median(sc)):+.4f}\n\n")
        f.write("TOP CROSS-CASE direct (same orientation)\n")
        for r in diff[:60]:
            f.write(f"  {r['corr']:+.4f}  {r['a']}  {r['b']}\n")
        f.write("\nTOP CROSS-CASE horizontal-flip (fellow-eye hypothesis)\n")
        for r in diff_flip[:60]:
            f.write(f"  {r['corr_hflip']:+.4f}  {r['a']}  {r['b']}\n")
        dc = [r["corr"] for r in diff]
        f.write(f"\ncross-case n={len(dc)} median={float(np.median(dc)):+.4f} "
                f"p99={float(np.quantile(dc, .99)):+.4f}\n")

    # ---------- C. candidate pairs vs V2 splits ----------
    split_of = {}
    import csv as _csv
    for s in ("train", "val", "test"):
        with open(REPO / "data" / "splits" / "v2" / f"{s}.csv") as fh:
            for row in _csv.DictReader(fh):
                split_of[row["name"]] = s

    # cross-case timestamp pairs within 15 min = candidate fellow-eye pairs
    cand_time = {p: g for p, g in cross_pairs.items() if g <= 900}
    # cross-case fingerprint pairs above within-case floor
    floor = min(r["corr"] for r in same) if same else 1.0
    cand_img = {(parse(r["a"])["case"], parse(r["b"])["case"]): r["corr"]
                for r in diff if r["corr"] >= 0.90}
    cand_img = {tuple(sorted(k)): v for k, v in cand_img.items()}

    def pair_splits(pair):
        out = {}
        for case in pair:
            vs = [s for s in stems if parse(s)["case"] == case]
            out[case] = sorted({split_of[v] for v in vs})
        return out

    report = {
        "grammar": {"eye_id_digits_in_release": eye_digits,
                    "picture_id_digits_in_release": pic_digits},
        "timestamp_candidate_pairs_gap<=900s": {
            f"{a}|{b}": {"min_gap_s": g, "v2_splits": pair_splits((a, b))}
            for (a, b), g in sorted(cand_time.items(),
                                    key=lambda kv: kv[1])},
        "fingerprint_within_case_floor": floor,
        "fingerprint_crosscase>=0.90": {
            f"{a}|{b}": {"corr": c, "v2_splits": pair_splits((a, b))}
            for (a, b), c in sorted(cand_img.items(),
                                    key=lambda kv: -kv[1])},
        "within_case_repeat_gaps_s": {k: v for k, v in
                                      sorted(within_case.items())},
    }
    with open(OUT / "candidate_pairs.json", "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

"""V2.1 Phase-1 audit: verify V2 grouping claims and build patient-grouped
5-fold CV assignment on pooled train+val (160 volumes).

READ-ONLY on the frozen oct-drl tree. Reads ONLY data/splits/v2/train.csv and
val.csv for the fold construction; test.csv is read solely for the overlap
audit (identity columns: name/case_id/eye_id), never used in the assignment.

Determinism: master seed 20261024 (V2 seed family), CV sub-seed 202610244.
Grouping key: case key = disease prefix + first two digits of the case number
(eye-level key; the finest unit the release supports).
"""

# COPIED from v21_research/data/build_cv_folds_v21.py @ a046f819b279d83eddf74c3cdcf9c0a8e424888f into v21_finalization
# for the bounded M4 experiment (sealed pre-registration
# reports/V21_FINALIZATION_PREREGISTRATION.md section 9). The
# v21_research original is READ-ONLY; edit only this copy.
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

OCT = Path(r"C:/Users/you/Desktop/Drlkimi/workspace/workspace/oct-drl")
OUT = Path(r"C:/Users/you/Desktop/Drlkimi/v21_research")
SPLITS = OCT / "data/splits/v2"
SEED = 202610244
N_FOLDS = 5


def case_key(row):
    """Eye-level case key: disease + 2-digit case number.

    Labeled:   case_id = 'AMD37', eye_id in {01,02,03} -> key 'AMD37'
    Unlabeled: case_id = 'AMD4502_unlabeled' -> key 'AMD45'
    """
    cid = row["case_id"]
    disease = row["disease"]
    digits = "".join(ch for ch in cid if ch.isdigit())
    return f"{disease}{digits[:2]}"


def load(name):
    with open(SPLITS / name, newline="") as f:
        return list(csv.DictReader(f))


train, val, test = load("train.csv"), load("val.csv"), load("test.csv")
allrows = train + val + test
audit = {}

# ---------- Task 1: grouping hierarchy over the full 192-volume release ----
keys = defaultdict(list)
for r in allrows:
    keys[case_key(r)].append(r)
audit["n_volumes"] = len(allrows)
audit["n_unique_names"] = len({r["name"] for r in allrows})
audit["n_case_keys"] = len(keys)
vols_per_key = sorted(len(v) for v in keys.values())
audit["key_multiplicity"] = {
    "keys_x1": sum(1 for v in vols_per_key if v == 1),
    "keys_x2": sum(1 for v in vols_per_key if v == 2),
    "keys_x3": sum(1 for v in vols_per_key if v == 3),
}
by_dis_lab = defaultdict(lambda: {"keys": 0, "vols": 0})
for k, v in keys.items():
    d = v[0]["disease"]
    lab = v[0]["labeled"]
    assert all(r["disease"] == d and r["labeled"] == lab for r in v)
    by_dis_lab[f"{d}|labeled={lab}"]["keys"] += 1
    by_dis_lab[f"{d}|labeled={lab}"]["vols"] += len(v)
audit["strata_full_release"] = dict(by_dis_lab)

# labeled-pool eye/patient reconciliation (paper counts via v2_provenance.md §4)
lab_keys = {k: v for k, v in keys.items() if v[0]["labeled"] == "True"}
audit["labeled_keys"] = len(lab_keys)
audit["labeled_vols"] = sum(len(v) for v in lab_keys.values())
audit["labeled_patient_count_paper"] = {"AMD": 36, "DME": 33, "total": 69}

# ---------- Task 2: straddle audit under each grouping rule ----------------
def split_of(name):
    for s, rows in (("train", train), ("val", val), ("test", test)):
        if any(r["name"] == name for r in rows):
            return s
    raise KeyError(name)

key_splits = defaultdict(set)
naive_cid_splits = defaultdict(set)
pair_splits = defaultdict(set)
for r in allrows:
    s = split_of(r["name"])
    key_splits[case_key(r)].add(s)
    naive_cid_splits[r["case_id"]].add(s)
    pair_splits[(r["case_id"], r["eye_id"])].add(s)

audit["straddling_case_keys"] = sorted(k for k, v in key_splits.items() if len(v) > 1)
audit["straddling_naive_case_ids"] = sorted(k for k, v in naive_cid_splits.items() if len(v) > 1)
audit["straddling_case_eye_pairs"] = sorted(str(k) for k, v in pair_splits.items() if len(v) > 1)
audit["patient_level_straddle"] = (
    "UNIDENTIFIABLE from the release: ~16 fellow-eye pairs exist in the source "
    "dataset (~15 expected among the 135 released keys); expected ~8.3 pairs "
    "(~6.6 labeled) straddle V2 splits (v2_provenance.md §6). No case/patient "
    "manifest, timestamps and image fingerprints are both inconclusive."
)

# ---------- Task 4: grouped stratified 5-fold on pooled train+val ----------
pool = train + val  # 160 volumes; test.csv NOT used below this line
pool_keys = defaultdict(list)
for r in pool:
    pool_keys[case_key(r)].append(r)

folds = [[] for _ in range(N_FOLDS)]           # list of key-lists
fold_vols = [0] * N_FOLDS
strata = defaultdict(list)
for k, v in pool_keys.items():
    strata[(v[0]["disease"], v[0]["labeled"])].append(k)

for i, (stratum, ks) in enumerate(sorted(strata.items())):
    rng = random.Random(SEED + i)
    rng.shuffle(ks)
    # largest keys first, seeded tiebreak via the shuffle
    ks.sort(key=lambda k: -len(pool_keys[k]))
    for k in ks:
        f = min(range(N_FOLDS), key=lambda f: fold_vols[f])
        folds[f].append(k)
        fold_vols[f] += len(pool_keys[k])

key2fold = {k: f for f, ks in enumerate(folds) for k in ks}

rows_out = []
for r in sorted(pool, key=lambda r: r["name"]):
    rows_out.append({
        "name": r["name"],
        "disease": r["disease"],
        "labeled": r["labeled"],
        "grouping_key": case_key(r),
        "fold": key2fold[case_key(r)],
        "v2_split": split_of(r["name"]),
        "n_slices": r["n_slices"],
        "lesion_slices": r["lesion_slices"],
    })

with open(OUT / "data/cv_folds_v21.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
    w.writeheader()
    w.writerows(rows_out)

# per-fold composition
fold_stats = []
for f in range(N_FOLDS):
    fr = [r for r in rows_out if r["fold"] == f]
    st = {"fold": f, "vols": len(fr),
          "keys": len({r["grouping_key"] for r in fr})}
    for d in ("AMD", "DME"):
        for lab in ("True", "False"):
            st[f"{d}_{'lab' if lab == 'True' else 'unlab'}"] = sum(
                1 for r in fr if r["disease"] == d and r["labeled"] == lab)
    fold_stats.append(st)
audit["fold_stats"] = fold_stats

# ---------- sensitivity: expected fellow-eye straddle under this assignment
# For each stratum, given the realized fold assignment of its keys, the
# probability that a (hypothetical, unidentifiable) fellow-eye pair with both
# eyes in this stratum's pooled keys is co-folded is
#   sum_f k_f*(k_f-1) / (K*(K-1)); straddle prob = 1 - that.
# Expected straddling pairs = (#pairs expected in stratum pool) * straddle prob.
# Expected pairs per stratum in pooled train+val (hypergeometric, from
# v2_provenance.md §6 pool counts; labeled pools complete):
#   AMD-lab 7 pairs (all in release), DME-lab 4 (all), AMD-unlab 2, DME-unlab 3
#   scaled by fraction of each pool's eyes present in train+val.
pairs_full = {("AMD", "True"): 7, ("DME", "True"): 4,
              ("AMD", "False"): 2, ("DME", "False"): 3}
eyes_full = {("AMD", "True"): 43, ("DME", "True"): 37,
             ("AMD", "False"): 33, ("DME", "False"): 28}
sens = {}
tot_straddle = 0.0
for stratum, ks in sorted(strata.items()):
    K = len(ks)
    kf = [sum(1 for k in ks if key2fold[k] == f) for f in range(N_FOLDS)]
    p_co = sum(x * (x - 1) for x in kf) / (K * (K - 1))
    frac_pool = K / eyes_full[stratum]
    exp_pairs = pairs_full[stratum] * frac_pool * frac_pool
    exp_straddle = exp_pairs * (1 - p_co)
    sens[f"{stratum[0]}|labeled={stratum[1]}"] = {
        "keys": K, "keys_per_fold": kf, "p_cofold": round(p_co, 4),
        "expected_pairs_in_pool": round(exp_pairs, 2),
        "expected_straddling_pairs": round(exp_straddle, 2),
    }
    tot_straddle += exp_straddle
audit["fellow_eye_sensitivity"] = sens
audit["expected_straddling_pairs_total"] = round(tot_straddle, 2)
audit["seed"] = SEED
audit["n_folds"] = N_FOLDS

with open(OUT / "data/cv_folds_v21_audit.json", "w") as f:
    json.dump(audit, f, indent=2)

print(json.dumps(audit, indent=2))

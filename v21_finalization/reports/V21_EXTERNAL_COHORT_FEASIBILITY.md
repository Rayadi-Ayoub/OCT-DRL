# V2.1 External Cohort Feasibility — RETOUCH, Duke/OCTDL/OLIVES Audit, and NEH Development-Aware Plan

**Prepared:** 2026-10-29. **Scope:** research/documentation only — no model was run
on any external cohort, no dataset was downloaded (link liveness checked via
HTTP HEAD only; no accounts requested). Anything not verifiable from primary
sources is marked **UNKNOWN**. Frozen repo, `neh_external_validation`,
`v21_planning`, and `v21_research` were read-only.

**Binding governance facts (from the frozen record):** V2 TEST and §14A
artifacts are CLOSED forever (`v21_research/reports/V21_PHASE01_PROTOCOL.md`
§3). NEH (148 vols: 48 AMD + 50 DME + 50 Normal) is development-informed and
may only ever be reported as a **"development-aware external"** check
(`v21_planning/V21_DATASET_AND_EVALUATION_PROTOCOL.md` §2.3). A confirmatory
external claim requires a third, untouched cohort (ibid. §2.4).

---

## 1. RETOUCH — availability and access verified, but not usable for classification

### 1.1 Access path (verified 2026-10-29)

- Official page live: [retouch.grand-challenge.org](https://retouch.grand-challenge.org/)
  states verbatim: *"The RETOUCH challenge is still open for submissions!"* —
  participants **register on the website, agree to the challenge rules, and
  sign a data sharing agreement**, then download training and test data and
  submit results. Organizer contact required for questions.
- The [Details page](https://retouch.grand-challenge.org/Details/) documents
  data format (ITK MetaImage `.mhd` + `.raw`), reference standard, and the
  70-train / 42-test split.
- **No official Zenodo (or other) mirror exists.** A targeted search found no
  RETOUCH deposition; the only sanctioned route is the Grand Challenge
  registration + signed data sharing agreement. Unofficial third-party copies
  circulate (referenced in blog posts) but cannot be used — provenance and
  license would be unverifiable, violating this project's acquisition rules.
- **License:** governed by the challenge's data sharing agreement; the
  agreement text is not publicly displayed on the site, so exact terms are
  **UNKNOWN** until registration. Research-use-only terms are the norm for
  this challenge family. Registration does not commit us to downloading.
- **Download size:** not published. Estimate from documented voxel dimensions
  (Cirrus 128×512×1024, Spectralis 49×512×496, Topcon 128×512×885/650, uint8,
  plus an equal-size reference mask per volume): ~3 GB images + ~3 GB masks
  uncompressed for the 70 training volumes → roughly 1.5–3 GB compressed.
  **Exact figure UNKNOWN** (estimate only).

### 1.2 Content (verified against the TMI paper, not secondary sources)

Authoritative source: Bogunović et al., *RETOUCH — The Retinal OCT Fluid
Detection and Segmentation Benchmark and Challenge*, IEEE TMI 38(8):1858–1874,
2019 ([preprint PDF, MUV](https://optima.meduniwien.ac.at/wp-content/uploads/2021/12/2019_HBogunovic_RETOUCH_IEEETransactions_preprint.pdf)).

- **112 macula-centered volumes, 11,334 B-scans**, from Medical University of
  Vienna and Erasmus MC; training 70 (24 Cirrus / 24 Spectralis / 22 Topcon),
  test 42 (14 per vendor). Vendors: Zeiss **Cirrus** HD-OCT, Heidelberg
  **Spectralis**, **Topcon** T-1000/T-2000 (not "Triton" — that is a
  secondary-source error).
- **Labels:** voxel-wise IRF / SRF / PED masks (training: single-center
  annotation; test: dual-center consensus). No scan-level or volume-level
  clinical-relevance flags beyond fluid presence.
- **CRITICAL CORRECTION to the task brief:** RETOUCH's diseases are **macular
  edema secondary to AMD and secondary to RVO — half and half. There is NO DME
  in RETOUCH.** Direct quote from §IV-A: *"Half of the patients had macular
  edema secondary to AMD and half of them had edema secondary to RVO."* The
  brief's "AMD/DME/RVO" characterization is wrong (secondary sources like the
  OCTDL paper repeat a looser description; the TMI paper is authoritative).
  Exact per-set per-disease counts are shown only in Fig. 3 of the paper
  (image): approximately half AMD / half RVO within each vendor block; exact
  numbers **UNKNOWN** from text.
- **Disease labels are not public:** *"The device vendor was made known but
  the underlying retinal disease was not revealed to the [participants]."*

### 1.3 Consequence for V2.1

Even if access were granted, RETOUCH **cannot** support an AMD-vs-DME
classification endpoint: it contains no DME volumes at all, and its per-volume
disease labels were never publicly released. Its only legitimate role for
V2.1 is the one the brief allows: **lesion-selection / coverage evaluation**
(are the policy's selected B-scans enriched for IRF/SRF/PED mass?) on the 70
labeled training volumes. Note however that this cohort is itself
fluid-positive-only (all volumes have edema) — it cannot provide
normal-vs-disease or AMD-vs-DME signal of any kind.

**Access feasibility verdict:** path verified and open (registration + signed
agreement, no fee indicated); realistic within a thesis timeline **if** the
coverage-evaluation role is wanted; useless for the classification endpoint.

---

## 2. Other volumetric AMD/DME datasets — access feasibility audit

Screened against the 2024 systematic review of public retinal OCT datasets
(Rozhyna et al., *Diagnostics* 2024, [PMC11312046](https://pmc.ncbi.nlm.nih.gov/articles/PMC11312046/)),
the MIRAGE benchmark supplement ([arXiv:2506.08900](https://arxiv.org/html/2506.08900v3)),
and targeted searches for 2023–2026 releases.

| Dataset | Volumetric? | AMD vs DME labels? | Access | Verdict for V2.1 classification endpoint |
|---|---|---|---|---|
| **Duke Srinivasan 2014** ([page](https://people.duke.edu/~sf59/Srinivasan_BOE_2014_dataset.htm)) | Yes — 45 volumes (15 Normal / 15 dry AMD / 15 DME), Spectralis SD-OCT | Yes (AMD vs DME vs Normal) | **Direct zip download, live 2026-10-29** (HTTP 200, 626,449,114 B ≈ 597 MB, verified via HEAD). No registration. Terms on page: de-identified, research/educational use, commercialization/redistribution prohibited, citation required | Only accessible volumetric AMD-vs-DME cohort found — but **n = 30 binary volumes** (Wilson 95% half-width ≈ ±18pp); can be an auxiliary consistency check, never a powered confirmatory endpoint. Also same-vendor (Spectralis) as NEH |
| **Duke iAMD / Farsiu Ophthalmology 2014** ([page](https://people.duke.edu/~sf59/RPEDC_Ophth_2013_dataset.htm)) | Yes — 384 subjects (269 iAMD / 115 control), Bioptigen, 100 B-scans/vol, ~20 GB MATLAB | **No DME** — iAMD vs control only | Direct download page live; research/educational, no redistribution | Not usable (wrong classes). Note: no DME arm exists anywhere in the Duke public releases |
| **OCTDL** (Kulyabin et al., *Sci Data* 2024, [arXiv](https://arxiv.org/abs/2312.08255), Mendeley DOI 10.17632/sncdhf53xc) | **No** — 2,064 individual 2D B-scans (fovea-centered), Optovue Avanti RTVue XR | Yes, per-B-scan (AMD, DME, RVO, RAO, VID, ERM) | Open access, Mendeley | Not usable: no volumes → cannot evaluate volumetric navigation; B-scan-level classification only |
| **OLIVES** (Prabhushankar et al., NeurIPS D&B 2022, [Zenodo 7105232](https://zenodo.org/records/7105232)) | Yes — 1268 visits × 49-scan volumes, Spectralis | **No AMD** — disease diagnosis is DR or DME only; labels are biomarkers + clinical | Open access (Zenodo, CC license; exact variant per Zenodo page) | Not usable for AMD-vs-DME (no AMD class) |
| **RETOUCH** | Yes — 70+42 vols | **No DME; disease labels withheld** | Registration + signed data sharing agreement (§1) | Not usable for classification (see §1.3) |
| Duke Chiu 2015 (DME segmentation) | 10 DME patients, 110 B-scans | DME only | Open (Duke page) | Too small, single class |
| SERI DME (32 vols, 16 DME/16 normal) | Yes | No AMD | Private (not public) | Not accessible |
| Kermany 2018 / OCTID / Zhang-lab derivatives | No (2D B-scans) | Yes | Open | Not usable: not volumetric |
| Huang 2026 (TowardPi, 224 vols) | Yes | Yes | Open (figshare) | **This IS the V2/V2.1 training corpus** — cannot be external |
| NEH/Rabbani (148 vols) | Yes | Yes | Obtained | Development-informed only (governance §2.3) |
| MARIO AMD-progression challenge (2025), AIROGS, GOALS, OCTA-500, OIMHS, Harvard Glaucoma | various | No AMD-vs-DME | various | Wrong task (progression/glaucoma/OCTA/myopia) |

**Search coverage note:** no 2023–2026 public release of a volumetric (3D)
AMD+DME classification cohort was found. The large multi-thousand-volume
AMD/DME/RVO collections reported in the literature (e.g. the 1,200-volume
nAMD/DME/RVO set in Koseoglu et al.'s 2023 review, [PMC10441995](https://pmc.ncbi.nlm.nih.gov/articles/PMC10441995/))
are private clinical datasets with no public access route.

---

## 3. Conclusion — no independent classification endpoint exists today

**No accessible cohort can serve as an independent (untouched) AMD-vs-DME
classification endpoint for V2.1 now.** The gap statement for the final
report:

> **Gap statement.** A confirmatory external evaluation of V2.1's AMD-vs-DME
> volumetric classification requires a cohort that is (i) volumetric (full
> macular B-scan stacks, not isolated B-scans), (ii) labeled AMD vs DME at
> volume level, (iii) n ≥ 100 volumes (§2.4 of the V2.1 dataset protocol),
> (iv) from a site/vendor/technology not identical to training, and (v) not
> observed during any V2/V2.1 design decision. As of 2026-10-29 no public
> dataset satisfies (i)+(ii)+(v) simultaneously: every public volumetric
> AMD-vs-DME source is either the training corpus itself (Huang/TowardPi),
> already development-informed (NEH), DME-free (RETOUCH, Duke iAMD, OLIVES,
> Chiu-2015), non-volumetric (OCTDL, Kermany, OCTID), or too small to carry
> inferential weight (Duke Srinivasan 2014, n = 30 binary). V2.1's external
> claims are therefore capped — as pre-registered — at **internal CV-level
> evidence (selection-bias-acknowledged)** and a **development-aware external
> consistency check on NEH**, plus optionally a **small-n auxiliary check on
> Duke Srinivasan 2014 (n = 30)** and a **lesion-coverage check on RETOUCH**
> (if its agreement is executed). What is missing: a prospectively sealed,
> untouched volumetric AMD/DME cohort of ≥ 100 volumes — obtainable only by
> new data acquisition or a data-use agreement with a clinical partner, not
> from any current public repository.

---

## 4. NEH development-aware evaluation plan for the frozen V2.1 model (PLAN ONLY)

Execution is **not authorized** by this document; it requires a separate,
sealed protocol commit before any run. This plan assumes the final V2.1 model
is the fractional-action arm selected under the M4 finalization
(`v21_finalization/reports/V21_FINALIZATION_PREREGISTRATION.md`), with full
validity masking and selection state.

### 4.1 Why the design differs from the V2-on-NEH study

The V2-on-NEH primary arm needed depth-resampling to 512 because absolute
jumps (±1/±8/±32) and the 64-step budget carried 512-era semantics; the
native arm collapsed to chance-level selection value. The V2.1 fractional
action space ({±1/16, ±1/64, ±1 scan, SELECT, STOP}) is depth-relative by
construction, so **the primary arm is strict native-depth execution on the
actual N ∈ [17, 73] with no resampling and no adapter** — this is exactly the
V2 failure mode the fractional design was built to remove, and it is what
this evaluation must demonstrate. A resampled-512 arm is demoted to a
**continuity/sensitivity arm** (comparability with the V2-on-NEH primary
numbers), reported in full regardless of outcome.

Known structural caveat to pre-register: on the shortest NEH volumes
(N ≈ 17–25), the ±1/64 fractional move rounds to zero scans and is masked;
the effective action set shrinks to {±1/16 (≈ ±1–2 scans), ±1, SELECT, STOP}.
This is a reportable behavior property, not a defect to fix post-hoc.

### 4.2 Cohorts (unchanged from the V2-on-NEH protocol)

1. **Binary cohort (primary):** all 98 obtainable NEH volumes (48 AMD, 50
   DME); labels AMD=0 / DME=1 matching the probe convention.
2. **OOD cohort (secondary, clearly separated):** all 50 Normal volumes;
   forced-choice confidence/entropy and navigation behavior only — never
   reported as accuracy; the system is never presented as 3-class.

No volume silently excluded; unprocessable volumes listed by name with reason
(V2-on-NEH precedent: none).

### 4.3 Frozen artifacts and preprocessing

- Hash-pinned: final V2.1 agent checkpoint(s) (all selected seeds — no seed
  selection), the probe used by the final model (the M4 finalization's
  fold-pooled/probe artifact — exact artifact pinned at seal time),
  embedding manifest, evaluator code hash. Mismatch ⇒ STOP.
- Preprocessing: identical to the replicated V2 chain already applied to NEH
  (percentile(1,99) robust min-max → uint8 → bilinear 224×224 → float/255;
  `neh_external_validation/reports/NEH_EXTERNAL_VALIDATION_REPORT.md` §B.2).
  NEH processed data and embeddings for both arms already exist; V2.1
  embeddings must be re-extracted **only** if the V2.1 encoder differs from
  the frozen V2 encoder (fold-specific probes imply it does — record this).
- Environment: greedy masked argmax; γ and reward coefficients inert at
  inference; max_steps and fractional-action semantics exactly as frozen;
  3 restarts/volume via the frozen schedule construction.

### 4.4 Arms

- **A1 (primary):** native-depth execution, N = actual per-volume depth
  (17–73), no resampling.
- **A2 (continuity/sensitivity):** resampled-512 representation identical to
  the V2-on-NEH primary arm, for like-for-like comparison against the V2
  numbers.
- Both arms fully reported regardless of outcome; no arm is dropped.

### 4.5 Baselines (same representation, same encoder+probe)

Full-volume (ceiling), Central-1, Uniform-K and Random-K (K ∈ {1,2,4,8,16},
1000 draws, BASELINE_SEED=42), Matched-K random (per-volume K = DRL unique
selection count, seed 42), and the suspicious-scan relevance contrast (NEH
%100 reference, %100∪%50 sensitivity — descriptive, not localization
evidence). Native arm: baselines computed at native N.

### 4.6 Metrics (volume = statistical unit; conventions from the V2.1 protocol §4)

- Diagnostic: accuracy, balanced accuracy, per-class recall, macro-F1,
  ROC-AUC, ECE₁₀, Brier; Wilson 95% CIs; clustered bootstrap 10,000 draws
  seed 44.
- Navigation: STOP/truncation/invalid-STOP/premature-STOP rates,
  n_unique_visited, n_selected, InspectionRatio and SelectionRatio **against
  native N**, episode length, revisits, oscillation index, per-class
  breakdowns, per-volume variance of n_selected and STOP step (case
  dependence). Episode-level pooled stats descriptive only.
- Depth-transfer evidence (the V2.1-specific claim): A1 selection value vs
  matched-K random per seed; comparison of the A1-vs-A2 accuracy gap against
  the V2 native-arm collapse (V2: native arm lost ≈ 8 points and all
  selection value; hypothesis — the fractional policy does not).
- OOD: forced-choice AMD-probability distribution and entropy on 50 Normal
  (not accuracy).
- Compute: per-episode latency decomposition, hardware recorded.

### 4.7 Honest labeling requirements (binding)

- Every table, figure caption, and claim carries the label:
  **"development-aware external evaluation — this cohort informed the design
  of the system under test; results are consistency checks, not confirmatory
  external validation"** (TRIPOD+AI / PROBAST risk-of-bias disclosure).
- NEH results may be compared with the V2-on-NEH numbers (same cohort, same
  arms) as a *before/after* narrative; such comparisons are labeled as
  same-cohort design-motivated contrasts, not independent evidence.
- Any analysis conceived after seeing results is labeled POST-HOC.

### 4.8 What this evaluation can and cannot show

**Can show:** (i) whether the fractional-action policy executes at native
NEH depths without the V2 native-arm collapse — the direct test of the
depth-independence design goal; (ii) zero-shot diagnostic signal of the final
model on a compound-shift cohort, as a consistency check; (iii) navigation
behavior and failure-mode profile under domain shift; (iv) OOD forced-choice
behavior of the final probe.

**Cannot show:** independent/confirmatory external generalization (NEH
results motivated the V2.1 change list — the guarantee is spent);
superiority over V2 (same-cohort comparison, not powered, design-motivated);
anything about Normal-vs-disease or 3-class use; anything about vendors
beyond TowardPi↔Spectralis compound shift; clinical utility.

### 4.9 Governance (V2 pattern, per V2.1 protocol §7)

Append-only NEH re-evaluation access log entry before any run (date UTC,
operator, purpose, artifact hashes, authorizing section); protocol committed
before access; refusal-to-rerun guards on the evaluator; decision freeze
after the run — no coefficient, checkpoint, seed, or threshold changes in
response to the outcome; all seeds and both arms reported regardless of
outcome.

---

## Appendix — verification log (2026-10-29)

| Item | Method | Result |
|---|---|---|
| RETOUCH challenge live & open | Fetch of grand-challenge.org pages | Live; "still open for submissions"; register + sign data sharing agreement |
| RETOUCH contents/diseases | TMI 2019 preprint (MUV host) | AMD and RVO only; disease labels withheld; 70 train / 42 test; Cirrus/Spectralis/Topcon |
| RETOUCH Zenodo mirror | Targeted web search | None found — none exists officially |
| Duke Srinivasan 2014 zip | HTTP HEAD following redirects | HTTP 200, 626,449,114 bytes, application/zip — live, direct download |
| Duke iAMD page | Fetch | Live; iAMD vs control only; ~20 GB MATLAB |
| OCTDL structure | arXiv abstract + review table | 2D B-scans only; open on Mendeley |
| OLIVES classes | NeurIPS paper/Zenodo record | DR or DME only; no AMD; open on Zenodo |
| New 2023–2026 volumetric AMD+DME cohorts | Web/literature search | None public found |

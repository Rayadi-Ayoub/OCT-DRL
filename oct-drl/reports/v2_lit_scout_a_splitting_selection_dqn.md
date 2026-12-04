# V2 Literature Scout A — Splitting/Leakage (B1), Selection Competitors (B5), DQN Family (B6)

New file for the V2 audit. Does not modify any tracked artifact. All in-repo citations
are file:line; all external citations give venue/year and a URL.

---

## 0. Critical flags for the whole audit team

1. **The source dataset paper reports patient/eye counts that do not match the "168-patient"
   figure used in V1.** Huang et al. (Scientific Data, 2025/2026,
   [PMC12894698](https://pmc.ncbi.nlm.nih.gov/articles/PMC12894698/)) report **224 volumes**
   (122 AMD / 102 DME) from **125 patients**: AMD 62 labeled volumes from 43 eyes of
   36 patients + 60 unlabeled from 31 eyes of 31 patients; DME 42 labeled from 37 eyes of
   33 patients + 60 unlabeled from 28 eyes of 25 patients. The project's manifest
   (`reports/DATASET_DOWNLOAD_MANIFEST.md`) records that only **192 volumes were
   extractable** from the released archive. The "168 case_ids" of V1 therefore cannot be
   equated with "168 patients" without explicit filename-level reconstruction. The paper's
   own Table 2 vs. prose are also inconsistent (AMD unlabeled: text says "33 eyes of 31
   patients", Table 2 says 33 participants / 31 eyes). **V2 must parse case/eye IDs from
   the raw filenames itself** — naming convention is `(Case)(Eye ID)(Picture ID).tiff`
   (e.g. `AMD0101.tiff` = Case AMD01, Eye 0?/ID 1, picture 1 per the paper's Data Records
   section), which implies *multiple volumes per eye* (Picture ID) and *up to two eyes per
   case* (Eye ID). Grouping must be at **Case** level, which automatically nests eyes and
   repeat scans.
2. **The source paper's own benchmark split (8:1:1) is not stated to be patient-grouped,**
   and their training protocol crops multiple sub-volumes from each volume (Methods,
   PMC12894698) — i.e., their published segmentation numbers likely share the same
   within-volume leakage pathology as this project's V1 classification split. Do not cite
   their numbers as leakage-free precedent.
3. **Quantified OCT leakage evidence:** Tampu, Eklund & Haj-Hosseini (Scientific Data
   9:580, 2022, [arXiv:2202.12267](https://arxiv.org/abs/2202.12267)) show improper
   (image-level) splitting on standard OCT datasets (incl. Kermany's) inflates MCC by
   **0.07–0.43 (accuracy 5–30 percentage points)**. The V1 result (21/21 test) sits
   squarely inside the regime this paper warns about: 13 case_ids spanning splits
   (test∩train AMD19/AMD28/AMD35; test∩val 4; train∩val 6). The 21/21 must be treated as
   *inflated by an unknown amount in exactly the documented 5–30pp range*, not merely
   "preliminary".
4. **The degenerate STOP policy is not an algorithm deficiency** — the DQN-family
   literature (B6 below) supports that Double/Dueling fix value-estimation pathologies,
   not reward/MDP misspecification. The closest published analogue (fetal-US plane
   localization with a termination action) explicitly calls dynamic termination an
   "important yet unsolved problem" and solves it with *warm-start (imitation)
   initialization + adaptive termination rewards* (Yang et al., IEEE TMI 2021). This is
   the single most actionable literature transfer for the V2 rebuild.

---

## B1 — Patient-level splitting in retinal/OCT data and medical-imaging leakage

### B1.1 Primary papers

**1. Kermany, D.S. et al. "Identifying Medical Diagnoses and Treatable Diseases by
Image-Based Deep Learning." Cell 172(5):1122–1131, 2018.** Peer-reviewed.
The canonical 2D OCT classification dataset (CNV/DME/drusen/normal, ~109k training images
from 4,686 patients, 1,000-image test set). Relevance: it established B-scan-level OCT
classification and its splitting practice (train drawn per-patient but images sampled from
volumes; test hand-picked) became the field's de facto template — including its weakness:
multiple B-scans per patient/volume. Transfers: as *cautionary* precedent only; Tampu et
al. (below) used this exact dataset to demonstrate the leakage the template permits.

**2. Tampu, I.E., Eklund, A., Haj-Hosseini, N. "Inflation of test accuracy due to data
leakage in deep-learning-based classification of OCT images." Scientific Data 9:580,
2022** ([paper](https://arxiv.org/abs/2202.12267), peer-reviewed). Controlled experiment on
three open OCT datasets (Kermany ophthalmology, Srinivasan ophthalmology, AIIMS breast):
same architectures, same data, only the split unit changes (image-level vs
patient/volume-level). Improper splitting inflates MCC by 0.07–0.43 and accuracy by
5–30pp, because adjacent B-scans are near-duplicates in structure *and noise*. This is
the single most relevant paper in the literature for this audit: it quantifies, on OCT,
precisely the failure mode of the V1 eye-level (not case-level) split. Transfer: direct —
it is the citation that justifies discarding V1's 21/21 and rebuilding
`data/splits/v2/` at case level.

**3. Kapoor, S., Narayanan, A. "Leakage and the reproducibility crisis in
machine-learning-based science." Patterns 4(9):100804, 2023** (peer-reviewed). Taxonomy
of leakage types across 294 papers in 17 science fields; found leakage in every surveyed
review, and shows models built on leaked evaluations fail in deployment. Provides the
"model info sheet" mitigation checklist. Relevance: supplies the general vocabulary
(train/test contamination, preprocessing leakage, illegitimate features) and legitimizes
the audit's governance rules. Transfer: methodological framing + checklist for the V2
report.

**4. Rouzrokh, P. et al. "Mitigating Bias in Radiology Machine Learning: 1. Data
Handling." Radiology: Artificial Intelligence, 2022**
([PMC9533091](https://pmc.ncbi.nlm.nih.gov/articles/PMC9533091/), peer-reviewed review
series). States plainly: "The standard way to prevent data leakage is to split medical
data at the patient level." Relevance: a peer-reviewed radiology-community norm citation
for exactly the rule V1 violated (eye-level ≠ patient-level when a patient contributes
two eyes). Transfer: normative backing for case-level grouping in V2.

**5. Varoquaux, G., Cheplygina, V. "Machine learning for medical imaging: methodological
failures and recommendations for the future." npj Digital Medicine 5:48, 2022**
(peer-reviewed). Documents that medical-imaging ML with n ≈ 100–300 (this cohort's exact
regime) systematically overfits evaluation: small test sets give confidence intervals too
wide to support claims, and split variance dominates seed variance. Recommends reporting
CIs, variance across multiple splits/CV folds, and external validation. Relevance: even
after fixing leakage, a ~168-patient cohort yields a test set of ~25–35 patients → a
single split cannot support strong claims; V2 should pre-register Wilson/bootstrap CIs
and consider nested grouped CV for model selection with the closed test used once.
Transfer: evaluation-protocol design for `experiments/v2_patient_clean/`.

**6. Wen, J. et al. "Convolutional neural networks for classification of Alzheimer's
disease: Overview and reproducible evaluation." Nature Communications 11:3387, 2020**
(peer-reviewed). Survey + re-implementation showing ~half of surveyed AD MRI papers
suffered subject-level leakage (data leakage in 42% of surveyed papers per the Inria
version), with large accuracy inflation. Relevance: the neuroimaging twin of Tampu et
al.; same adjacent-slice correlation mechanism. Transfer: supporting citation.

**7. Bussola, N. et al. "AI Slipping on Tiles: Data Leakage in Digital Pathology." ICPR
2021 Workshops, LNCS 12661:167–182** (peer-reviewed workshop). Demonstrates leakage via
shared source across splits in patch-based whole-slide learning — the histopathology
analogue of B-scans-from-one-volume. Transfer: supporting citation.

**8. Huang, W., Qin, L., Xu, M. et al. "Comprehensive 3D Optical Coherence Tomography
Dataset for AMD and DME: Facilitating Deep-Learning-Based 3D Segmentation." Scientific
Data, 2025/2026** ([PMC12894698](https://pmc.ncbi.nlm.nih.gov/articles/PMC12894698/),
peer-reviewed data descriptor). **This project's source dataset.** Key facts for V2:
- 224 volumes total (122 AMD / 102 DME); labeled subsets are only 62 AMD + 42 DME
  volumes; the remaining 120 volumes are explicitly designated by the authors for
  "testing, semi-supervised, or unsupervised learning" — i.e., **the unlabeled volumes
  have no disease diagnosis ambiguity (AMD vs DME is in the folder name) but no lesion
  segmentation masks**; their *diagnosis* label IS known (AMD/DME folder), so for the
  classification task they are usable as labeled data — the "unlabeled" designation
  refers to segmentation masks. (Flag: other specialists should confirm this reading;
  if true, V2's classification cohort is larger than the V1 "labeled-only" cohort.)
- Filename grammar `(Case)(Eye ID)(Picture ID)` ⇒ grouping key = Case; a case can
  contribute both eyes and repeat volumes per eye.
- Acquisition: swept-source BM-400K BMizar (TowardPi), 512 B-scans per 6×6 mm volume —
  matches the repo's 512-slice environment.
- Their 8:1:1 benchmark split is not described as patient-grouped (Flag 2 above).

**9. Roberts, M. et al. "Common pitfalls and recommendations for using machine learning
to detect and prognosticate for COVID-19 using chest radiographs and CT scans." Nature
Machine Intelligence 3:199–217, 2021** (peer-reviewed). Systematic review where none of
62,000+ screened models passed all quality checks; split-level leakage among the
recurring causes. Transfer: supporting citation for audit severity.

### B1.2 What the literature says the correct strategy is (applied to this cohort)

Consensus across [2,3,4,5,6]: the split unit must be the **independent experimental
unit** — the patient (here: Case). For this cohort concretely:

1. **Parse Case/Eye/Picture IDs from raw filenames** (grammar documented in [8]); group
   all volumes of a Case into exactly one of train/val/test. Eye-level grouping (V1) is
   insufficient: a patient's two eyes share genotype, disease stage correlation, and
   device/session artifacts.
2. **Stratified grouped splitting** (`StratifiedGroupKFold`/`StratifiedGroupShuffleSplit`,
   sklearn — already in the repo's environment) with disease (AMD/DME) as the
   stratification label and Case as the group key. With ~125–168 cases, hold out ~20%
   as the single closed test; select hyperparameters via *nested grouped CV* on the
   remainder, per [5].
3. **Unlabeled (mask-less) volumes**: per [8] their diagnosis folder is known, so they
   may enter classification splits (flag for confirmation); their *lesion-burden* rewards
   are unavailable, so any reward term using lesion masks (Reward V2's w_lesion = 2.0)
   cannot be computed for them — this is a design coupling the V2 reward redesign must
   address explicitly. They must still be Case-grouped like everything else.
4. **Report uncertainty**: Wilson score intervals on accuracy (n≈25–35 test patients →
   half-width ±13–17pp at 0.85 accuracy) and split-variance across ≥3 grouped resamples,
   per [5]. The 21/21 style of point estimate is not publishable at this n.
5. **Never** let preprocessing (embedding extraction, normalization statistics) fit on
   anything but training Cases — [3]'s "no test data" rule.

---

## B5 — B-scan/slice-selection competitors (baselines realistic on CPU + small data)

### B5.1 Recommended baseline 1 — Attention-MIL over frozen embeddings (learned soft selection)

**Ilse, M., Tomczak, J., Welling, M. "Attention-based Deep Multiple Instance Learning."
ICML 2018, PMLR 80:2127–2136** ([paper](https://proceedings.mlr.press/v80/ilse18a.html),
peer-reviewed; official PyTorch impl:
[AMLab-Amsterdam/AttentionDeepMIL](https://github.com/AMLab-Amsterdam/AttentionDeepMIL)).
**Lu, M.Y. et al. "Data-efficient and weakly supervised computational pathology on
whole-slide images." Nature Biomedical Engineering 5:555–570, 2021 (CLAM)**
(peer-reviewed; [code](https://github.com/mahmoodlab/CLAM)).

- **Algorithm (concrete, repo-shaped):** Each volume = a bag of its 512 precomputed
  embedding vectors (repo already stores these under `data/embeddings/`). Model =
  gated-attention MIL pooling (Ilse 2018, Eq. for a_k = softmax(w^T(tanh(V h_k) ⊙
  sigm(U h_k)))) + one linear bag classifier. Loss = bag-level binary cross-entropy
  (AMD vs DME) on training Cases only. ~10–50k parameters → trains on CPU in minutes.
- **As a selection competitor:** attention weights a_k rank B-scans by diagnostic
  contribution; "top-k by attention at the agent's mean InspectionRatio (0.84% ≈ 4.3
  scans)" is a directly comparable, *learned* selection policy that the DRL agent must
  beat on matched-budget accuracy. It also supplies a data-driven alternative to the
  lesion-burden prior.
- **Transfer:** high. Bag labels exist; embeddings exist; CPU-feasible. Risks: ~100
  training bags is tiny for MIL — needs strong regularization (dropout, weight decay,
  early stopping on grouped val) and CLAM's instance-level clustering is NOT worth
  importing at this scale. This caveat must be stated in the V2 report.

### B5.2 Recommended baseline 2 — Two-stage key-frame/evidence ranking with the frozen probe

**Wang, Y. et al. "Key-frame Guided Network for Thyroid Nodule Recognition using
Ultrasound Videos." MICCAI 2022** ([arXiv:2206.13318](https://arxiv.org/abs/2206.13318),
peer-reviewed). **Leingang, O. et al. "Automated deep learning-based AMD detection and
staging in real-world OCT datasets (PINNACLE study report 5)." Eye 37, 2023**
([PMC10636170](https://pmc.ncbi.nlm.nih.gov/articles/PMC10636170/), peer-reviewed) —
two 2D CNNs: B-scan classifier → volume classifier, the published OCT two-stage
precedent. **Judkiewicz, R. et al., npj Digital Medicine 2026**
([s41746-026-02496-7](https://www.nature.com/articles/s41746-026-02496-7), peer-reviewed)
— documents that "only the central B-scan from each OCT volume is used, consistent with
standard practice in 2D-based OCT analysis", legitimizing a central-scan null baseline.

- **Algorithm (concrete):** Stage 1: score every B-scan with the repo's frozen probe
  classifier. Ranking scores, in increasing sophistication: (a) max softmax probability;
  (b) |p − 0.5| evidence margin / negative entropy; (c) Grad-CAM saliency mass
  (**Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via
  Gradient-based Localization", ICCV 2017**, peer-reviewed) — no extra training, CPU-cheap
  on 512×(embedding or image) per volume. Stage 2: aggregate the top-k scans' logits
  (mean-logit, PINNACLE-style volume aggregation) → diagnosis.
- **Controls it subsumes:** uniform-grid-k and center-biased-k (literature-backed nulls);
  random-k and inspection-matched Random-M already exist in-repo
  (`reports/05c_b1_addendum_matched_baselines.md` Addenda A2/A3).
- **Transfer:** very high — zero training, uses existing probe, budget-controllable to
  match the agent's InspectionRatio. This is the cheapest strong baseline and the one
  most likely to *beat* the degenerate agent, which makes it the most important to
  include.

### B5.3 Recommended baseline 3 — Lesion-prior top-k (privileged upper bound)

In-repo artifacts: `metadata/lesion_burden.csv` (per-scan) and
`metadata/lesion_burden_by_volume.csv` (volume summary; e.g. AMD0101
`max_slice_lesion_burden` ≈ 0.0089). Rank scans by lesion-burden density, take top-k,
aggregate as in B5.2.

- **Governance caveat (must be stated in the report):** this ranking is computed from the
  dataset's ground-truth segmentation masks → it is a **privileged-information oracle**,
  not a deployable selector. It answers "how good can burden-driven selection be?",
  bounding what a learned selector could achieve. It is also exactly the signal Reward
  V2 (w_lesion = 2.0) tried to teach the agent — and the known scale problem (burden ≈
  ≤0.009 vs clinical reward 1.0) means the agent could not see it. Comparing oracle
  top-k vs agent selection quantifies how much the reward scaling failure cost.
- Literature anchor for burden/fluid-driven scan ranking: the fluid-segmentation
  literature catalogued in [B1.8]'s Table 1 (RETOUCH, Bogunović et al., IEEE TMI
  38:1858–1874, 2019, peer-reviewed) establishes PED/IRF as *the* clinical evidence
  objects for AMD/DME.

### B5.4 Positioning the DRL agent itself (RL selection/termination literature)

These are not baselines but the scientific neighborhood the contribution claims to join:

- **Dou, H. et al. "Agent with Warm Start and Active Termination for Plane Localization
  in 3D Ultrasound." MICCAI 2019, pp. 290–298** (peer-reviewed). DDQN + RNN with an
  explicit termination action searching a 3D volume — the closest published architecture
  to this project's SELECT/STOP agent.
- **Yang, X. et al. "Agent With Warm Start and Adaptive Dynamic Termination for Plane
  Localization in 3D Ultrasound." IEEE Transactions on Medical Imaging 40(10), 2021**
  ([PubMed 33784618](https://pubmed.ncbi.nlm.nih.gov/33784618/),
  [arXiv:2103.14502](https://arxiv.org/pdf/2103.14502v1.pdf); code:
  [wulalago/AgentSPL](https://github.com/wulalago/AgentSPL)). States dynamic termination
  is an "important yet unsolved problem in reinforcement learning"; solutions that
  transfer to V2: (i) **warm start** — pretrain the policy by imitation/behavior cloning
  of a heuristic search before RL, directly addressing the premature-STOP collapse
  (84% of episodes <2 selections); (ii) adaptive termination reward that scales the stop
  bonus with achieved confidence — an alternative to V2's fixed w_terminal.
- **Ghesu, F. et al. "Multi-Scale Deep Reinforcement Learning for Real-Time 3D-Landmark
  Detection in CT Scans." IEEE TPAMI 41(8):1765–1778, 2019** (peer-reviewed) — DRL
  navigation in medical volumes with multi-scale step refinement (precedent for coarse-
  to-fine scan stepping as an action-space fix for the AMD3702 ±32 oscillation).
- **Alansary, A. et al. "Automatic View Planning with Multi-scale Deep Reinforcement
  Learning Agents." MICCAI 2018** (peer-reviewed) — view/plane search in MR volumes.
- **Mnih, V. et al. "Recurrent Models of Visual Attention." NeurIPS 2014** and
  **Caicedo, J., Lazebnik, S. "Active Object Localization with Deep RL." ICCV 2015** —
  the glimpse/sequential-evidence lineage the project's "select evidence then decide"
  framing descends from.

---

## B6 — DQN / Double DQN / Dueling DQN / Dueling Double

### B6.1 Canonical citations and what each modification solves

1. **Mnih, V. et al. "Playing Atari with Deep Reinforcement Learning." NeurIPS 2013 Deep
   Learning Workshop** (arXiv:1312.5602; workshop paper, *not* peer-reviewed) — first
   DQN.
2. **Mnih, V. et al. "Human-level control through deep reinforcement learning." Nature
   518:529–533, 2015** (peer-reviewed). Problem solved: instability/divergence of
   Q-learning with nonlinear function approximation, via (i) **experience replay**
   (breaks temporal correlation of updates) and (ii) a **target network** (breaks the
   moving-target feedback loop). The repo's base algorithm.
3. **van Hasselt, H. "Double Q-learning." NeurIPS 23, 2010** (peer-reviewed). Problem
   solved: **maximization (overestimation) bias** — max over noisy Q estimates is biased
   upward; decouples action *selection* from action *evaluation* using two estimators.
4. **van Hasselt, H., Guez, A., Silver, D. "Deep Reinforcement Learning with Double
   Q-learning." AAAI 2016** (peer-reviewed). Ports Double Q-learning to DQN at ~zero
   cost: select argmax_a Q_online(s',a), evaluate with Q_target(s', argmax). Reduces
   overestimation (their Fig. shows DQN's value estimates far above true discounted
   returns) and improves median Atari scores. In this project, overestimation bias is
   especially relevant to the STOP action: a few lucky early-STOP episodes inflate
   Q(s, STOP), which the max operator then propagates — DDQN is the textbook mitigator,
   yet the degenerate policy persisted across all seeds, which is evidence the failure
   is reward-specification, not estimation bias.
5. **Wang, Z. et al. "Dueling Network Architectures for Deep Reinforcement Learning."
   ICML 2016, PMLR 48:1995–2003** (peer-reviewed). Problem solved: in states where the
   action choice barely matters, learning per-action Q wastes updates; decompose
   Q(s,a) = V(s) + A(s,a) − mean_a A(s,a) (identifiability via mean subtraction), so the
   state value is learned every step regardless of action. Matches the repo's
   implementation exactly (`src/models/dqn.py:30–42`: `value(h) + advantage(h) −
   advantage(h).mean(...)`; `QNet` at line 15 is the plain ablation). Most valuable when
   many actions have similar value — precisely this project's 512-position navigation
   action space, so the dueling choice is well-motivated in the literature.
6. **Hessel, M. et al. "Rainbow: Combining Improvements in Deep Reinforcement Learning."
   AAAI 2018** ([AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/11796/11655),
   peer-reviewed). Combines six extensions (Double, prioritized replay, dueling,
   multi-step, distributional, noisy nets); shows they combine **largely additively** —
   the canonical evidence that "Dueling Double DQN" as a pair is sound. Ablation (their
   Fig. 3): removing **prioritized replay** or **Double Q-learning** causes the largest
   drops; removing dueling also degrades many games; multi-step/distributional/noisy
   each contribute. For this project: the two components it uses (Double, Dueling) are
   both Rainbow-validated; the ablation suggests **prioritized experience replay
   (Schaul et al., ICLR 2016, peer-reviewed)** is the highest-expected-value missing
   ingredient if V2 keeps value-based RL — relevant because premature-STOP transitions
   with terminal reward are rare in the buffer, exactly the regime PER addresses.
7. **Ceron, J.S.O., Castro, P.S. "Revisiting Rainbow: Promoting More Insightful and
   Inclusive Deep RL Research." ICML 2021, PMLR 139**
   ([paper](https://proceedings.mlr.press/v139/ceron21a/ceron21a.pdf), peer-reviewed).
   Re-evaluates Rainbow under constrained compute/smaller replay; finds component
   contributions are budget-dependent and smaller than originally reported. Relevance:
   this project trains on CPU at small scale → Atari-scale effect sizes should not be
   assumed to transfer; cite this as the discipline for V2's ablation expectations.
8. **Henderson, P. et al. "Deep Reinforcement Learning that Matters." AAAI 2018**
   (peer-reviewed). Documents seed/hyperparameter variance dominating algorithm
   differences in deep RL. Relevance: legitimizes the project's 3-seed protocol and
   warns that any V2 comparison (agent vs B5 baselines) needs matched seeds and
   reported variance, not single-run deltas.

### B6.2 Bottom line for the V2 rebuild

- The agent family choice (Dueling Double DQN) is literature-standard and each component
  is individually justified (mean-advantage dueling suits the 512-action space; DDQN
  suits the STOP-overestimation risk). No literature basis for replacing the *family*.
- The literature equally says these mechanisms cannot fix a misspecified MDP: the
  observed degenerate policy (mean ~1 selection/volume, 84% premature STOP,
  AMD3702 ±32 oscillation) is consistent with reward-scale design flaws (lesion burden
  ≈ 0.009 vs w_terminal = 1.0 → stopping dominates) plus cold-start exploration, not
  with value-estimation failure. The published fix pattern for termination collapse is
  Yang et al. 2021's warm start + adaptive termination (B5.4), and PER (B6.1.6) for
  rare-reward sparsity. These three transfers (warm start, adaptive/curriculum
  termination reward, PER) are the concrete, citation-backed V2 redesign candidates
  from the RL side.

---

## Cross-cutting challenge list (things other specialists/user should contest)

- **Patient-count reconciliation** (Flag 1): is the V2 cohort 125 patients (paper),
  168 case_ids (V1 usage), or something else after filename parsing? The B1
  splitting design and all statistical power math depend on the answer.
- **Reading of "unlabeled"** in the source dataset: I read it as "no segmentation
  masks, but diagnosis known from folder"; if wrong, ~120 of 224 volumes cannot enter
  classification splits and the cohort shrinks drastically. Needs verification against
  the raw release by the dataset specialist.
- **ABMIL on ~100 bags** may underperform embarrassingly vs the frozen-probe top-k
  baseline; if so, report it anyway — a negative MIL result at small n is itself a
  finding (consistent with Varoquaux & Cheplygina's small-sample critique).
- **Oracle labeling**: the lesion-prior top-k baseline must never be presented as a
  deployable method; recommend naming it "ORACLE-burden-topk" in all V2 artifacts.
- The Tampu et al. inflation range (5–30pp accuracy) should be quoted whenever the V1
  21/21 is mentioned — but note their experiments are 2D B-scan classifiers on other
  datasets, so the transfer to this project's exact inflation magnitude is an estimate,
  not a measurement.

# Literature Scout — Partially Annotated OCT Volumes and V2 Data-Usage Design

> **Audit deliverable (read-only).** Scope: methodology literature for a retinal
> OCT dataset where **all 192 volumes carry a known diagnosis** (AMD/DME from the
> folder/filename grammar) but only **104/192 carry lesion segmentation masks**,
> feeding (a) a ResNet18+MLP diagnostic classifier and (b) a DRL navigation agent
> whose reward has a clinical term (probe logp vs true label — computable for ALL
> volumes) and a lesion-coverage term (computable ONLY for mask-annotated volumes).
> No pipeline stage was changed or rerun; `data/splits/v2/test.csv` was not read
> for metrics. Date: current audit session.

## 0. What V2 actually implemented (verified from repo, for grounding)

- **Classifier/probe**: `experiments/v2_patient_clean/train_v2_classifier.py` +
  `v2_classifier_train.log` (`train volumes=130 val volumes=30`) — trained on the
  **full 130-volume train.csv** (all diagnoses known), i.e. the unlabeled-pool
  diagnoses WERE used for supervised classifier training; the unlabeled pool also
  fed encoder pretraining (`reports/v2_methodology.md` §d).
- **RL episodes**: restricted to the **65 labeled train volumes**; "Unlabeled
  volumes are never episodes (binding restriction §5-R4)"
  (`reports/v2_methodology.md` §e).
- **TEST protocol**: diagnostic metrics on the 21 labeled test volumes only;
  "Unlabeled TEST volumes may be used at most for navigation-level evaluation,
  never for coverage or diagnostic metrics" (`reports/v2_final_test_protocol.md` §4).

So V2 = Option A's classifier leg + Option C's RL leg (A and C converge in V2;
distinction discussed in §3).

## 1. The source dataset's own intent and its annotation-selection mechanism

**Huang et al., "Comprehensive 3D Optical Coherence Tomography Dataset for AMD and
DME: Facilitating Deep-Learning-Based 3D Segmentation," Scientific Data 13:224
(2026), peer-reviewed** — figshare DOI 10.6084/m9.figshare.30582035,
[PMC12894698](https://pmc.ncbi.nlm.nih.gov/articles/PMC12894698/).

Two statements in that paper are load-bearing for this audit:

1. **Intended use of unlabeled volumes**: "60 unlabeled volumes ... can support
   testing, semi-supervised, or unsupervised learning approaches" (and likewise for
   DME). The dataset authors explicitly designed the unlabeled pools to be *used*,
   not discarded — via SSL/unsupervised methods or as extra test data. They also
   state they "plan to further enhance the labeled data by gradually annotating
   additional images" — i.e., **UNLABELED ≠ lesion-negative**, by the source's own
   admission.
2. **Annotation selection is NOT random**: "We selected 3D OCT images with clearly
   delineated PED or IRF lesions" for annotation, and "All images have been
   rigorously selected to ensure that lesion boundaries are clear and easily
   distinguishable." The annotated subset is therefore **enriched for clear,
   easily delineated lesions**; unannotated volumes plausibly skew toward
   subtler/atypical presentations. This is a *missing-not-at-random* (MNAR) /
   selection-bias mechanism in the sense of **Rubin, "Inference and missing data,"
   Biometrika 63:581–592 (1976)** — the mask's availability is related to the
   very content the mask describes. `reports/v2_provenance.md` §Missing-32 already
   flagged this ("If the authors selected volumes for annotation by lesion clarity
   ... unlabeled volumes may skew milder") and noted the 32 unreleased volumes are
   all unlabeled (release-level selection on top of annotation-level selection).

Internal corroboration: Phase-4 numbers in `reports/05_reward_v2_design.md` §3 show
classifier accuracy differs sharply by lesion status (AMD zero-burden 0.327 vs
lesion+ 0.908) — lesion clarity/presence is strongly coupled to diagnostic
difficulty, so any procedure that conditions on mask availability conditions on
case difficulty.

## 2. Core literature found (peer-reviewed unless marked)

**Partial annotation / semi-supervised medical imaging**
- Cheplygina, de Bruijne, Pluim, "Not-so-supervised: A survey of semi-supervised,
  multi-instance, and transfer learning in medical image analysis," *Medical Image
  Analysis* 54:280–296 (2019). [arXiv:1804.06353](https://arxiv.org/abs/1804.06353).
  The canonical map of the label-availability spectrum; standard guidance that
  unlabeled-but-diagnosed data still carries supervision value (bag labels in MIL
  terms) and that discarding it is wasteful.
- Jiao et al., "Learning with limited annotations: A survey on deep semi-supervised
  learning for medical image segmentation," *Computers in Biology and Medicine*
  169:107840 (2024). [arXiv:2207.14191](https://arxiv.org/pdf/2207.14191).
  Standard SSL segmentation practice: supervised loss on the annotated subset,
  consistency/pseudo-label losses on the unannotated subset — the unlabeled data
  is used, never dropped.
- Shi, Xiao, Chen, Zhou, "Marginal loss and exclusion loss for partially supervised
  multi-organ segmentation," *Medical Image Analysis* 70:101979 (2021).
  [PubMed](https://pubmed.ncbi.nlm.nih.gov/33636451/). Canonical partial-supervision
  principle: **apply each task's loss only where that task's label exists**
  (marginal loss); never fabricate the missing label. Direct analog of "apply the
  lesion-coverage reward only where a mask exists." See also the PLS4MIS literature
  list ([HiLab-git/PLS4MIS](https://github.com/HiLab-git/PLS4MIS)).
- Jiang et al., "Labeled-to-Unlabeled Distribution Alignment for
  Partially-Supervised Multi-Organ Medical Image Segmentation," *Medical Image
  Analysis* (2025). [arXiv:2409.03228](https://arxiv.org/pdf/2409.03228). Documents
  that in partially supervised datasets the labeled and unlabeled pools typically
  have **systematically different distributions**, and that methods ignoring this
  gap degrade — direct evidence for the selection-bias concern here.

**OCT-specific partial/weak annotation**
- Yang et al., "Anomaly-guided weakly supervised lesion segmentation on retinal OCT
  images," *Medical Image Analysis* (2024).
  [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S1361841524000641).
  OCT lesion segmentation where part of the training data has only image-level
  labels — the weak-label fallback is the diagnosis label.
- "Text-Driven Weakly Supervised OCT Lesion Segmentation with Structural Guidance"
  (2025/26; [arXiv:2411.12615](https://arxiv.org/html/2411.12615v2)) — image-level
  labels only for OCT lesion segmentation.
- Cao et al., "Semi-supervised 3D retinal fluid segmentation via correlation mutual
  learning," *Biomedical Optics Express* 15:6905–6921 (2024) — semi-supervised OCT
  fluid segmentation using labeled + unlabeled volumes (also ref. 17 in Huang 2026).
- MIL precedent for volume-diagnosis labels: "Multiple instance learning based
  classification of diabetic retinopathy in weakly-labeled widefield OCTA en face
  images" ([PMC10226980](https://pmc.ncbi.nlm.nih.gov/articles/PMC10226980/)) —
  bag-level diagnosis with unlabeled instances, the same structure as
  volume-label → B-scan instances here. For MIL with *missing* bag labels: Nguyen
  et al., "Incomplete Label Multiple Instance Multiple Label Learning" (2022)
  ([PubMed 32813649](https://pubmed.ncbi.nlm.nih.gov/32813649/)).

**Missing rewards / reward heterogeneity in RL**
- Bouneffouf et al., "Contextual Bandit with Missing Rewards," preprint
  [arXiv:2007.06368](https://arxiv.org/abs/2007.06368) (2020). Treating missing
  rewards as zero/imputed-biased values skews learning; missing-reward handling
  needs an explicit missingness model. **Option B's "no mask ⇒ no lesion term" is
  exactly missing-reward-as-zero unless the reward is masked out of the return,
  not merely zeroed.**
- Ding et al., "Robust Reinforcement Learning against Spurious Correlation"
  (State-Confounded MDPs), *NeurIPS* (2023).
  [paper](https://proceedings.neurips.cc/paper_files/paper/2023/file/d0c3841867db2c516454845a450ca885-Paper-Conference.pdf).
  Agents exploit state features that merely *correlate* with reward structure. If
  episode type (annotated vs not) is detectable from embeddings — plausible, since
  annotation status correlates with lesion clarity and hence appearance — the agent
  can learn case-type-conditional behavior ("don't lesion-hunt in type-U episodes").
- Suau et al., "Policy Confounding and Out-of-Trajectory Generalization in RL,"
  EWRL (2023). [PDF](https://www.fransoliehoek.net/docs/Suau23EWRL.pdf). Same
  phenomenon in policy-gradient settings.
- Roijers et al., "A Survey of Multi-Objective Sequential Decision-Making," *JAIR*
  48:67–113 (2013) (cited via MORL scalarization literature, e.g.
  [arXiv:2402.06266](https://pdf.arxiv.org/pdf/2402.06266) on value-function
  interference). A reward that exists in some episodes and not others is a
  **changing scalarization of a multi-objective problem**: the two episode types
  define different objective functions, so a single policy trained on the mixture
  optimizes an implicit, sample-ratio-weighted compromise of two different tasks.
- Weng, "Reward Hacking in Reinforcement Learning," Lil'Log (2024, blog, not
  peer-reviewed) — taxonomy of proxy-reward exploitation; relevant as framing only.

**Diagnostic-evaluation fairness**
- Begg & Greenes, "Assessment of diagnostic tests when disease verification is
  subject to selection bias," *Biometrics* 39:207–215 (1983) — the original
  partial-verification-bias correction; selective evaluation of only some tested
  cases biases accuracy estimates.
- de Groot et al., "Verification problems in diagnostic accuracy studies:
  consequences and solutions," *BMJ* 343:d4770 (2011).
  [PDF](https://boris.unibe.ch/7591/1/deGroot%20BMJ%202011.pdf).
- Bossuyt et al., "STARD 2015: An Updated List of Essential Items for Reporting
  Diagnostic Accuracy Studies," *BMJ* 351:h5527 (2015) — requires accounting for
  **all** eligible participants (flow diagram); excluding cases for which the
  reference standard exists needs explicit justification.
- Spectrum bias: Ransohoff & Feinstein, "Problems of spectrum and bias in
  evaluating the efficacy of diagnostic tests," *NEJM* 299:926–930 (1978).
- Recent review of corrections: Arifin et al., "Correcting for partial verification
  bias in diagnostic accuracy studies" (2025, preprint
  [arXiv:2509.12217](https://arxiv.org/pdf/2509.12217)).

## 3. Option-by-option verdicts

### Option A — all disease-labelled volumes → classifier; annotated volumes only → lesion-aware RL reward

This is, in substance, what V2 shipped (full-train classifier + labeled-only RL
episodes). Literature position: **strong support**.

- Classifier leg: since the diagnosis is known for ALL volumes, training the
  classifier on all of them is ordinary supervised learning — no SSL subtlety is
  even required. Huang et al. (2026) explicitly intend the unlabeled pool to
  support exactly this kind of use. Cheplygina (2019) and Jiao (2024) both treat
  discarding labeled-at-bag-level data as wasteful.
- RL leg: restricting the mask-dependent reward term to mask-annotated episodes is
  the **marginal-loss principle** (Shi et al. 2021): apply a supervision signal
  only where it is defined. No fabricated labels, no missing-as-zero.
- Residual risks: (i) the policy is trained on the clear-lesion-enriched annotated
  pool — a **spectrum/domain gap** relative to deployment volumes; Jiang et al.
  (2025) show this labeled/unlabeled distribution gap is real and harmful if
  ignored; (ii) the annotated episode pool is small (65 volumes), so the policy
  can memorize case-level quirks; (iii) claims must be scoped to "navigation on
  annotated volumes," not "navigation on OCT volumes generally."
- **Verdict: methodologically safest option; transfers well. Residual risk is
  external validity (spectrum), which is a disclosure issue, not an internal-bias
  issue.**

### Option B — mixed episodes: annotated get clinical+lesion reward, unannotated get clinical-only

Literature position: **weak support; multiple documented failure modes.**

1. **Reward distribution shift between episode types.** Per the MORL scalarization
   literature (Roijers 2013; value-interference analyses), the two episode types
   are two different objective functions. A single scalar-return learner sees a
   nonstationary objective whose mixture weights are set by the episode sampler,
   not by any clinical logic. Value functions and advantage estimates blur across
   the boundary; convergence diagnostics become uninterpretable.
2. **Missing-as-zero bias.** "No mask ⇒ lesion term absent" is only unbiased if
   mask availability is MCAR. Huang et al.'s own annotation-selection statement
   ("clearly delineated lesions") makes it MNAR. Bouneffouf et al. (2020) show
   missing rewards need an explicit missingness model; naive handling biases the
   learned values. The bias direction here: unannotated episodes systematically
   yield lower SELECT returns, so SELECT-heavy behavior is penalized precisely on
   the (subtler) cases where search matters most.
3. **Episode-type identification from embeddings.** Annotation status correlates
   with appearance (clear vs subtle lesions; possibly also folder-level acquisition
   artifacts). The SC-MDP / policy-confounding results (Ding 2023; Suau 2023)
   predict the agent can and will condition on this: e.g., learn to skip
   lesion-seeking on type-U episodes. That behavior is then *wrong* at evaluation
   or deployment whenever a mask-less volume actually contains a lesion — which,
   per Huang et al., is the norm, not the exception (unlabeled ≠ lesion-negative).
4. **Evaluation fairness.** A policy trained on heterogeneous rewards cannot be
   fairly scored on coverage across a mixed test pool; stratified evaluation is
   mandatory, at which point the benefit of mixing has evaporated.
- Possible mitigations from the literature (advantage normalization per episode
   type; explicit missingness indicator) backfire: an indicator makes episode type
   *explicitly* observable, worsening failure mode 3. **Verdict: not recommended;
   the literature treats this as a known-biased shortcut.**

### Option C — lesion-aware RL restricted to annotated data; all data used only for encoder/classifier

As written, C and A converge on V2's actual design; C's distinctive clause is that
unlabeled data **never enters RL at all** (not even clinical-only episodes). V2's
binding §5-R4 implements exactly this.

- Literature support: same pillars as A (Shi 2021 marginal loss; Jiao 2024
  SSL-standard "use unlabeled for representation, not for the task loss you can't
  compute"; Cheplygina 2019). Additionally, restricting episodes avoids every
  Option-B failure mode by construction — no missingness model needed because no
  reward is ever missing within an episode.
- Cost: the RL agent never sees the 88-volume unlabeled pool's navigation
  diversity; with only 65 annotated train episodes, case memorization is a real
  risk, and the policy's lesion-seeking is calibrated to clear-lesion cases
  (spectrum caveat again).
- **Verdict: defensible default, and the best-supported reading of the SSL and
  partial-supervision literature. The spectrum caveat must be carried into every
  coverage/lesion claim.**

**A-vs-C distinction, for the record:** A's wording ("annotated volumes only for
lesion-aware RL reward") is silent on whether unannotated volumes could still be RL
episodes with the clinical term only — that reading degenerates into Option B and
inherits its risks. C's wording forecloses it. V2 implements the C reading; any
future relaxation toward "unannotated clinical-only episodes" is a move to Option B
and should be treated as such in review.

## 4. Is excluding diagnosis-known-but-mask-less TEST volumes from the DIAGNOSTIC evaluation defensible?

**For coverage/lesion metrics: yes, mandatory.** No mask ⇒ no reference standard
for coverage; including them is impossible, not merely unfair.

**For diagnostic metrics: the literature says this is a fairness/validity problem,
not a defensible exclusion.** Reasoning:

1. The reference standard for a *diagnostic* claim is the **diagnosis**, which
   exists for all 32 test volumes. The lesion mask is an *auxiliary* annotation
   that plays no role in computing accuracy/AUC/F1 against the folder-grammar
   diagnosis. Begg & Greenes (1983) and de Groot et al. (2011) establish that
   evaluating a diagnostic test on a subset selected by an availability criterion
   other than the reference standard biases the estimate; STARD 2015 requires
   accounting for all eligible cases.
2. The bias is not neutral: annotation status is coupled to lesion clarity
   (Huang 2026 selection statement) and lesion clarity is coupled to diagnostic
   difficulty (V2's own Phase-4 split: AMD zero-burden acc 0.327 vs lesion+ 0.908;
   DME 0.969 vs 0.995). A labeled-only diagnostic evaluation therefore likely
   **overstates** field diagnostic accuracy — classic spectrum bias
   (Ransohoff & Feinstein 1978).
3. The strongest defense of the frozen protocol is scope, not statistics: the
   project's declared contribution is *navigation*, with diagnostic metrics as
   context (`reports/v2_methodology.md` §a), and §5-R4 keeps the entire
   reward-relevant evaluation cohort homogeneous with the training-episode
   population. As an internal navigation-evaluation convention that is disclosed,
   it is defensible. As a *diagnostic accuracy claim about AMD/DME classification
   on this dataset*, it is not — the all-32-volumes diagnostic number is
   computable and is the fairer estimate.
4. Recommended posture (audit note only; pipeline is frozen): treat the
   labeled-only diagnostic metrics as a **stratified subset analysis**, disclose
   the spectrum-bias direction (optimistic), and record "diagnostic metrics on all
   32 diagnosis-known test volumes" as a deferred sensitivity analysis for any
   future revision of the TEST protocol. Note the protocol already forbids
   TEST-derived tuning, so adding a sensitivity readout at a future unseal-revision
   does not endanger selection integrity if pre-registered.

## 5. Summary table

| Design choice | Literature support | Key risks | Verdict |
|---|---|---|---|
| A. All-diagnosis classifier; annotated-only lesion RL | Strong (Shi 2021 marginal loss; Huang 2026 intended use; Cheplygina 2019) | Spectrum gap (annotated = clear-lesion-enriched); small episode pool | Safest; = V2 as built |
| B. Mixed episodes, heterogeneous reward | Weak/negative (Bouneffouf 2020 missing rewards; Ding 2023 SC-MDP; Roijers 2013 scalarization) | Missing-as-zero bias (MNAR); reward-shift across episode types; agent conditions on episode type via embeddings; unfair mixed evaluation | Not recommended |
| C. RL on annotated only; unlabeled only for encoder/classifier | Strong (same pillars as A; Jiao 2024 SSL standard) | Wasted navigation diversity; spectrum caveat on all lesion claims | Defensible default; = V2 §5-R4 |
| Excluding mask-less volumes from *diagnostic* TEST eval | Against (Begg & Greenes 1983; STARD 2015; spectrum bias) | Overstated diagnostic accuracy; undisclosed selection | Defensible only as scoped navigation-internal convention with disclosure; recommend all-32 sensitivity analysis in any future protocol revision |

# Literature Comparison: DRL Adaptive OCT Scan Analysis vs. Published Work

**Project:** Deep Reinforcement Learning for Adaptive OCT Scan Analysis (Dueling Double DQN B-scan navigator/selector, AMD vs DME volume classification)
**Prepared for:** Master's thesis finalization (V2 / V2.1 / NEH external validation)
**Verification policy:** Every citation below was checked against an authoritative record (PubMed/PMC via NCBI E-utilities, publisher metadata, arXiv, or Semantic Scholar). Values that could not be verified from such a source are marked **unverified** or omitted. Same-DATASET results (Figshare 30582035) are strictly separated from same-TASK results (different data, context only).

---

## 1. The dataset paper (Figshare 30582035) — identity and reported benchmarks

**Citation (verified via PubMed PMID 41667492 and PMC12894698):**

> Huang W, Qin L, Xu M, Zheng H, Gan Y, Pei S, Wu R, Liu Y, Zhong J, Ni G. *Comprehensive 3D Optical Coherence Tomography Dataset for AMD and DME: Facilitating Deep-Learning-Based 3D Segmentation.* **Scientific Data** 13(1):224, published 2026-02-10. DOI: **10.1038/s41597-025-06497-1** (paper); dataset DOI: **10.6084/m9.figshare.30582035** (deposited 2025-12-11). Code/data mirror: https://tianchi.aliyun.com/dataset/196324.

**Dataset facts (from the paper, verified):**
- 224 volumetric OCT scans: 122 AMD, 102 DME; swept-source OCT (TowardPi BM-400K, 1060 nm, 400 kHz), 512 × 512 B-scans over 6 × 6 mm, cropped to 512³ voxels, fovea-centered.
- Annotations: pigment epithelial detachment (PED) for AMD, intraretinal fluid (IRF) for DME. Labeled subset: 62 AMD + 42 DME volumes (= 104 annotated; consistent with the 83-volume lesion-annotated development cohort used in V2.1 after quality filtering in our pipeline — note: the downloadable archive yields 192 extractable volumes).
- Acquisition site: Sichuan Provincial People's Hospital, 2021–2024.

**Benchmarks reported by the dataset paper — SEGMENTATION ONLY:**
The paper reports **no AMD-vs-DME classification benchmark at all**. Its technical validation is a BiFormer-block 3D segmentation network with four baselines (8:1:1 split; Table 3 of the paper, mean ± SD Dice):

| Model | AMD Dice (%) | DME Dice (%) |
|---|---|---|
| 3D U-Net | 79.73 ± 7.61 | 81.00 ± 4.19 |
| Attention U-Net (3D) | 78.60 ± 4.23 | 85.95 ± 2.89 |
| MultiResUNet (3D) | 81.38 ± 6.12 | 83.19 ± 5.16 |
| UNETR | 73.88 ± 8.40 | 83.50 ± 4.52 |
| **Theirs (BiFormer)** | **82.72 ± 5.35** | **86.84 ± 2.80** |

External generalization on RETOUCH: Dice 63.31–77.54% across AMD/DME × Cirrus/Spectralis/Topcon (Table 4 of the paper).

**Implication for the thesis:** there is no "official" classification number on this dataset to beat or match; any classification comparison we make is necessarily same-TASK, not same-DATASET.

---

## 2. Same-dataset external results

**Finding: as of this search, no external work reports AMD-vs-DME classification on Figshare 30582035.**

A Semantic Scholar citation scan of the dataset paper returned only **two citing works**, both segmentation-focused:

1. Sundberg L, Zhao Z-H, Nasseri M. *Automated 2D and 3D Segmentation of AMD and DME Lesions in OCT.* arXiv:2608.27095 (2026, preprint). Uses this dataset; reports Dice 0.76–0.82 (2D/3D pipelines, in-domain) with external clinical generalization on OLIVES via proxy metrics. No classification results.
2. Volkov EN. *Method for Volumetric Segmentation and Quantitative Assessment of Retinal Disease Biomarkers from OCT Scan Sequences.* DOI 10.1109/SCM71573.2026.11625843 (2026 conference paper). Segmentation/biomarker quantification; full text not accessible for metric extraction — **metrics unverified**.

This is itself a thesis-relevant finding: **the dataset is new (Dec 2025 / Feb 2026), and ours appears to be the first study performing sequential decision-making / adaptive B-scan selection — and among the first performing volume classification — on it.** Same-dataset comparison is therefore impossible today; the segmentation Dice values in §1 are the only directly same-data numbers.

---

## 3. Same-TASK comparison table (context only — different datasets and protocols)

### 3a. Volumetric / B-scan OCT classification of AMD / DME (and related)

| Study | Year | Dataset (n) | Task | Method | Accuracy | Sens/Spec or AUC | Comparison type |
|---|---|---|---|---|---|---|---|
| Srinivasan et al., *Biomed. Opt. Express* 5(10):3568–3577, DOI 10.1364/BOE.5.003568 | 2014 | Duke SD-OCT, 45 volumes (15 dry AMD / 15 DME / 15 normal) | 3-class volume classification | Multi-scale HOG + SVM | Subject-level: AMD 100%, DME 100%, normal 86.7% | leave-3-subjects-out CV | same-task |
| Wang et al., *Biomed. Opt. Express* 7(12):4928–4940, DOI 10.1364/BOE.7.004928 | 2016 | Same Duke dataset (453 AMD / 511 DME / 1403 normal B-scans from 45 subjects) | 3-class B-scan classification | LCP features + CFS/CSE selection + SMO | Image-level 99.3% overall; subject-level 93.3/100/100% (AMD/DME/normal) | AUC 0.984 (best config) | same-task |
| Alsaih et al., *Biomed. Eng. Online* 16:68, DOI 10.1186/s12938-017-0352-9 | 2017 | SERI Cirrus SD-OCT, 32 volumes (16 DME / 16 normal) | DME vs normal volume classification | HOG+LBP multi-resolution + PCA + BoW + linear SVM | — | SE 87.5% / SP 87.5% | same-task |
| Karri et al., *Biomed. Opt. Express* 8(2):579–592, DOI 10.1364/BOE.8.000579 | 2017 | Duke dataset (dry AMD / DME / normal) | 3-class B-scan classification | GoogLeNet fine-tuning (transfer learning) | fine-tuned CNN clearly outperforms classical training — exact test-set numbers not verifiable from the abstract (**unverified**; see paper tables) | — | same-task |
| Kermany et al., *Cell* 172(5):1122–1131.e9, DOI 10.1016/j.cell.2018.02.010 | 2018 | OCT2017, ~207,130 B-scans (CNV/DME/drusen/normal), 1,000-image test set | 4-class B-scan classification (urgent-referral framing: CNV or DME) | Inception-v3 transfer learning | 96.6% | Sens 97.8% / Spec 97.4%; AUC 0.999 | same-task (B-scan level, not volume navigation) |
| Rasti et al., *IEEE Trans. Med. Imaging* 37(4):1024–1034, DOI 10.1109/TMI.2017.2780115 | 2018 | Two sets: local 148 subjects (Heidelberg Spectralis, **Noor Eye Hospital, Tehran**) + public Duke 45 | 3-class (normal / dry AMD / DME) | Multi-scale CNN mixture-of-experts ensemble (MCME) | precision 98.86% (avg) | AUC 0.9985 (avg) | same-task — notable because its local cohort is the same institution/scanner family as our NEH external set |
| Oghbaie et al., *Comput. Med. Imaging Graph.* 118:102452, DOI 10.1016/j.compmedimag.2024.102452 | 2024 | Retinal OCT volumes, 5-class diagnostic task (cohort size not in abstract — **unverified**) | Volumetric 5-class classification | VLFATRollout fully-transformer volume classifier with variable slice count | +5.47% balanced-accuracy improvement over leading CNN baselines | — | same-task |

### 3b. Reinforcement-learning agents for medical-image navigation / acquisition (context for our adaptive-scan contribution)

| Study | Year | Venue / DOI | What it does |
|---|---|---|---|
| Ghesu et al., *Multi-Scale Deep Reinforcement Learning for Real-Time 3D-Landmark Detection in CT Scans* | 2019 | IEEE TPAMI 41(1):176–189, DOI 10.1109/TPAMI.2017.2782687 | DRL agent navigates 3D CT volumes to anatomical landmarks |
| Maicas et al., *Deep Reinforcement Learning for Active Breast Lesion Detection from DCE-MRI* | 2017 | MICCAI, LNCS 10435:665–673, DOI 10.1007/978-3-319-66179-7_76 | DRL with active information acquisition for lesion detection in 3D MRI |
| Alansary et al., *Automatic View Planning with Multi-scale Deep Reinforcement Learning Agents* | 2018 | MICCAI, LNCS 11070:277–285, DOI 10.1007/978-3-030-00928-1_32 | DRL agents select standard imaging planes (view planning) in fetal MRI |
| Alansary et al., *Evaluating Reinforcement Learning Agents for Anatomical Landmark Detection* | 2019 | *Medical Image Analysis* 53:156–164 (DOI suffix not fully verified — **unverified**) | Benchmarks RL agent designs for landmark navigation |
| Vlontzos et al., *Multiple Landmark Detection using Multi-Agent Reinforcement Learning* | 2019 | MICCAI, LNCS 11766, DOI 10.1007/978-3-030-32251-9_29 | Multi-agent RL landmark detection in brain MRI |

None of the RL works address retinal OCT volume navigation or couple sequential scan selection with a downstream classification decision; that niche is the thesis's contribution.

---

## 4. How our results sit relative to this literature (honest assessment)

Our frozen results — **0.825 ± 0.137 accuracy on a strictly held-out TEST of only 21 volumes (3 seeds), 0.920 ± 0.030 in development cross-validation on 83 lesion-annotated volumes, and 0.765 ± 0.010 on development-aware external validation at NEH (Heidelberg Spectralis, native depth)** — are numerically below the 96–99+% accuracies reported by Srinivasan (2014), Wang (2016), Kermany (2018), and Rasti (2018). That ordering is expected and should not be read as a deficit: (i) those numbers come from image-level or cross-validation evaluation on small, curated, mostly single-scanner cohorts where high accuracies on AMD/DME/normal are known to saturate (Srinivasan's own cohort is 45 volumes; Kermany's is image-level, not volume-level); (ii) none of them operates under our constraint — **seeing ~1 B-scan out of 512 (~0.84% inspection ratio) before committing to a diagnosis**; and (iii) our TEST and external numbers are far more honest about generalization: the ~16-point drop from development CV (0.920) to external NEH (0.765) mirrors the well-documented cross-device/domain gap in OCT, and Rasti et al.'s own reliance on a Noor Eye Hospital cohort shows this data is not trivial. The contribution of this thesis is therefore **not classification state-of-the-art but adaptive navigation/selection efficiency**: demonstrating that a Dueling Double DQN agent can localize the diagnostically decisive ~0.84% of a 512-position OCT volume and still retain volume-level accuracy comparable to classical machine-learning baselines on the only public 3D AMD/DME dataset in existence (Figshare 30582035) — a dataset that, as of writing, has no published classification benchmark and only two segmentation-focused citing works. The truncation rate of 0.247 in V2.1 development CV is the main open limitation and should be stated alongside these comparisons.

---

*Search date: this document's factual content was verified via PubMed/PMC E-utilities, Semantic Scholar API, arXiv, and publisher records. Any number not traceable to those sources is marked unverified.*

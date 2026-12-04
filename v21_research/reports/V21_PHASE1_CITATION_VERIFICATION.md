# V2.1 Phase 1 — Independent Citation Verification of V21_LITERATURE_REVIEW.md

Compiled by the Literature Verification Specialist (subagent), independent of the review's author.
Scope: only the citations that Phase 1 decisions rely on (the 10 items in the task brief).
Sources: publisher/arXiv/PMC/PubMed pages and full-text reads where accessible. Nothing below is invented; anything not checkable against an authoritative source is marked **UNKNOWN**.

---

## 1. Ghesu et al. — Multi-Scale Deep RL for 3D Landmark Detection

**Verified record.** Ghesu F-C, Georgescu B, Zheng Y, Grbic S, Maier A, Hornegger J, Comaniciu D. *Multi-Scale Deep Reinforcement Learning for Real-Time 3D-Landmark Detection in CT Scans.* **IEEE TPAMI 41(1):176–189, 2019** (issue date Jan 2019; published online Dec 2017, which is why the DOI and some citing papers say 2017). DOI: 10.1109/TPAMI.2017.2782687. PubMed 29990011. Confirmed via Semantic Scholar API record for the DOI and multiple independent citing reference lists.
Conference precursor: Ghesu et al., *An Artificial Agent for Anatomical Landmark Detection in Medical Images*, MICCAI 2016, LNCS 9902:229–237 — confirmed (cited in the MICCAI 2017 full text's own reference list).

**Review's bibliographic claim: ACCURATE** (TPAMI 2019, 41(1):176–189, DOI correct).

**Method claim (does multi-scale stepping use RELATIVE step sizes?): NO — needs a nuance correction.**
The TPAMI full text is closed-access (Semantic Scholar: openAccessPdf status CLOSED), so the method was verified via the same authors' MICCAI 2017 companion paper (*Robust Multi-Scale Anatomical Landmark Detection in Incomplete 3D-CT Data*, full PDF at uni-erlangen), which implements the identical multi-scale navigation scheme the TPAMI abstract describes, and via Alansary et al.'s description of Ghesu's method:
- Actions are 6 fixed moves of **±1 voxel per axis at the current scale's resolution** ("actions allowing the agent to navigate voxel-wise within the environment (±1 voxels in each direction)").
- The state is a **fixed-size 25×25×25-voxel box** sampled at the current scale (scales at isotropic 2/4/8/16 mm). Spatial coverage per step therefore grows with the pyramid level — the *physical* step magnitude is scale-dependent, which is what the review's "coarse long jumps, fine refinement" correctly captures.
- But the step size is **not** a fraction of the volume extent; it is fixed in voxels per scale level. A scale pyramid decouples step size from *image resolution*, not from *volume extent/depth*. The review's proposed fraction-of-volume-length actions (±1/64, ±1/16, ±1/4) are the review's own design idea — **no verified source shows Ghesu or Alansary using fraction-of-extent steps**.
- Ghesu trains **M independent per-scale networks** (not one shared net); convergence at a scale = center of gravity of the oscillatory cycle; then the next finer scale starts from that point.

**Corrections needed:** keep the citation; reword the mechanism claim to "fixed voxel steps at each scale of an image pyramid (physical step magnitude scales with the current scale level)" and drop the implication that this equals fraction-of-volume relative actions. Note the cross-depth-transfer claim remains unproven in the literature (review already flags this correctly).

## 2. Alansary et al. — RL landmark detection evaluation (MICCAI 2018 / MedIA 2019)

**Verified records.**
- Alansary A, Le Folgoc L, Vaillant G, Oktay O, Li Y, Bai W, et al. *Automatic View Planning with Multi-Scale Deep Reinforcement Learning Agents.* MICCAI 2018, pp. 277–285. arXiv:1806.03228 (v1 Jun 2018). Confirmed via arXiv abstract page.
- Alansary A, Oktay O, Li Y, Le Folgoc L, Hou B, Vaillant G, Kamnitsas K, Vlontzos A, Glocker B, Kainz B, Rueckert D. *Evaluating Reinforcement Learning Agents for Anatomical Landmark Detection.* **Medical Image Analysis 53:156–164, 2019.** PMC7610752 (full text read).

**ERROR FOUND — DOI.** The review cites DOI 10.1016/j.media.2019.02.005 (flagged by its author as "partially verified"). The correct DOI is **10.1016/j.media.2019.02.007**, confirmed by three independent citing sources (PMC9924115, Springer s41365-026-01894-6, arXiv:2207.10784). Fix the DOI.

**Action space / termination (from the MedIA 2019 full text):**
- Action space: exactly **6 actions {±ax, ±ay, ±az}, fixed step size in mm** per move.
- Multi-scale variant: hierarchical action steps, coarse-to-fine — e.g. 9 steps/iteration at the coarsest level, dividing by 3 per level, with grid spacing 3 mm → 1 mm; **one shared DQN across levels** (unlike Ghesu's per-scale networks). Steps are fixed in mm per level, not fractions of image size.
- Termination: **no explicit terminal action.** Terminal state in *training* = distance ≤ 1 mm to the landmark. At *test* time they adopt **oscillation-based termination** using Q-values (Q-values are lower near the target), citing Riedmiller 1998; they explicitly considered and rejected a learned "trigger action" (Caicedo & Lazebnik 2015; Maicas et al. 2017) because it enlarges the action space and can slow testing.
- Algorithms benchmarked: **DQN, Double DQN, Dueling DQN, Dueling DDQN only.** Full text contains no PPO or any policy-gradient method.

**ERROR FOUND — PPO.** The review claims twice (Family 1 evidence strength, and Family 6: "they benchmarked DQN, Double DQN, Dueling, and PPO for landmark detection") that Alansary 2019 includes PPO. **It does not.** Correct to: "benchmarked DQN, DDQN, Dueling DQN, and Dueling DDQN" — still the rare head-to-head on a medical navigation task, and notably *no* policy-gradient comparison exists there.

## 3. Ng, Harada & Russell 1999 — potential-based shaping

**Verified record.** Ng AY, Harada D, Russell S. *Policy Invariance Under Reward Transformations: Theory and Application to Reward Shaping.* **ICML 1999, pp. 278–287.** Canonical PDF: ai.stanford.edu/~ang/papers/shaping-icml99.pdf (fetched; font-encoding prevented text extraction, so the theorem statement was verified via quoting secondary literature, notably arXiv:2502.01307 §3.2).

**Exact statement (verified via quoting sources):** shaping of the form **F(s,a,s′) = γΦ(s′) − Φ(s)** is sufficient — and (as the paper's main theorem) effectively necessary — for guaranteeing that the shaped MDP M′ = (S,A,T,R+F,γ) has the **same optimal policy** (indeed the same policy ordering by return) as M. The review's statement "provably preserves the optimal policy" is **ACCURATE**.

**Assumptions/limits:**
- Formulated for **discounted** MDPs; the guarantee is about the *optimal policy*, not about learning speed — a poorly chosen Φ can still slow learning (review correctly notes this).
- **Terminal/episodic states:** for episodic tasks the potential must be **zero on terminal states** (Φ(s_terminal)=0), otherwise the shaped return is biased and the optimal policy can change — consistency condition present in Ng et al.'s treatment of goal states, and made explicit for episodic MDPs by Grześ 2017. This includes the state preceding step-limit **truncation** — directly relevant to V2.1's 40%-truncation regime.
- **Later correction/complement (verified):** Wiewiora E. *Potential-Based Shaping and Q-Value Initialization are Equivalent.* **JAIR 19:205–208, 2003.** DOI 10.1613/jair.1190. Potential-based shaping with F = γΦ(s′)−Φ(s) is equivalent to initializing Q(s,a) with Φ(s) and learning with the original reward. (A separate Wiewiora, Cottrell & Elkan ICML 2003 paper on potential-based *advice* exists but was not deep-verified in this pass — mark **details UNKNOWN** if cited.)
- Also worth knowing for the reward audit: Devlin & Kudenko 2012 — dynamic (time-varying) potentials still preserve policy invariance but break the Q-initialization equivalence (verified via arXiv:2502.01307 related work).

## 4. Altman 1999 — Constrained MDPs

**Verified record.** Altman E. *Constrained Markov Decision Processes.* **Chapman & Hall/CRC, Boca Raton, 1999** (Stochastic Modeling series). ISBN 0849303826. Author-archived PDF exists at INRIA (www-sop.inria.fr/members/Eitan.Altman). Confirmed via multiple independent bibliographic records (Cambridge Core and SIAM reference lists, library catalogues).
**Relevance claim: ACCURATE** — it is the canonical CMDP monograph (expected-cost constraints, Lagrangian and LP formulations); appropriate foundation for hard scan-budget constraints. The review marks it "not re-fetched"; this pass confirms existence and bibliographic details.

## 5. Invalid action masking — Huang & Ontañón

**Verified record.** Huang S, Ontañón S. *A Closer Look at Invalid Action Masking in Policy Gradient Algorithms.* **arXiv:2006.14171 (v1 Jun 2020); journal version: The International FLAIRS Conference Proceedings, vol. 35, 2022, DOI 10.32473/flairs.v35i.130584.** Confirmed via arXiv abstract page, dblp (conf/flairs/HuangO22), and multiple citing papers.
**Core finding (from the abstract):** (1) theoretical justification for masking invalid actions in policy-gradient algorithms (the masked policy gradient is a valid corrected gradient); (2) empirical importance grows as the invalid action space grows; (3) masking can be removed after training with limited harm. **Review's characterization: ACCURATE.**
**DQN-target masking guidance:** the paper is explicitly about policy-gradient methods. No canonical, venue-verified reference analyzing invalid-action masking inside DQN target computation (masking the max in the Bellman target) was found in this pass either. The review's "folklore-grade / engineering practice" assessment stands — **accurate and appropriately hedged**. Practical guidance exists only as applied convention (mask both ε-greedy action selection and the target max over valid next actions); no citable analysis — mark **no canonical reference (UNKNOWN by absence, not by error)**.

## 6. Double DQN and Dueling DQN

**Verified records.**
- van Hasselt H, Guez A, Silver D. *Deep Reinforcement Learning with Double Q-Learning.* **AAAI 2016** (Proc. 30th AAAI Conf. on Artificial Intelligence). arXiv:1509.06461. Confirmed via multiple citing reference lists. Canonical update: y = r + γ Q_target(s′, argmax_a Q_online(s′,a)) — decouples action selection from evaluation to counter overestimation.
- Wang Z, Schaul T, Hessel M, van Hasselt H, Lanctot M, de Freitas N. *Dueling Network Architectures for Deep Reinforcement Learning.* **ICML 2016** (PMLR 48; commonly listed pp. 1995–2003 — page range itself not re-fetched this pass). arXiv:1511.06581, confirmed via citing sources. Canonical detail: V(s) and A(s,a) streams combined as Q = V + (A − mean_a A).
Both match how the review deploys them ("already in V2"). **ACCURATE.**

## 7. Pineda et al. 2020 and Shen et al. "Learning to Scan"

**Verified records.**
- Pineda L, Basu S, Romero A, Calandra R, Drozdzal M. *Active MR k-space Sampling with Reinforcement Learning.* **MICCAI 2020, Proceedings Part II, LNCS 12262, pp. 23–33.** DOI 10.1007/978-3-030-59713-9_3. arXiv:2007.10469 (Jul 2020). Confirmed via ACM DL, Springer citing works, and the arXiv abstract page (which states "MICCAI 2020"). The claimed code repo (github.com/facebookresearch/active-mri-acquisition) was **not re-fetched in this pass — mark repo link UNKNOWN** (bibliographic record itself is solid).
- Shen Z, Wang Y, Wu D, Yang X, Dong B. *Learning to Scan: A Deep Reinforcement Learning Approach for Personalized Scanning in CT Imaging.* **Inverse Problems and Imaging 16(1):179–195, 2022.** DOI 10.3934/ipi.2021045. arXiv:2006.02420 (v1 Jun 2020). Confirmed via the AIMS publisher page and the NSF public-access copy (which shows "Volume 16, No. 1 (2022), 179–195").

**The prior agent's correction is CORRECT:** "PLOS ONE 2021" was wrong; the published venue is Inverse Problems & Imaging, 2022. **One residual error:** the review gives "16(1):179" — the page range is **16(1):179–195**. Fix.
**Baseline claim verified** directly from the arXiv abstract: "traditional methods such as compressed sensing usually randomly select the angles and equally distribute the allowed dose" — matches the review's description of the random-angle/equal-dose baselines.

## 8. Lakshminarayanan 2017 (deep ensembles) and Liu 2020 (energy OOD)

**Verified records.**
- Lakshminarayanan B, Pritzel A, Blundell C. *Simple and Scalable Predictive Uncertainty Estimation Using Deep Ensembles.* **NeurIPS 30 (2017), pp. 6402–6413.** arXiv:1612.01474. Confirmed via multiple independent citing reference lists giving exactly this page range. (Note: the Curran printed proceedings list 6405–6416; the 6402–6413 range in the review matches the most widely used citation form.) Method: ensembles of NNs with adversarial training, scoring-rule training, treating ensemble variance as uncertainty. **ACCURATE.**
- Liu W, Wang X, Owens J, Li Y. *Energy-Based Out-of-Distribution Detection.* **NeurIPS 2020.** arXiv:2010.03759 (v1 Oct 2020). Confirmed via arXiv abstract page. Core claim verified from the abstract: energy score from logits beats softmax-confidence OOD scoring (avg FPR@TPR95 reduced by 18.03% on CIFAR-10 pretrained WideResNet); usable post-hoc on any pretrained classifier ("cheap OOD score from logits" — **ACCURATE**).

## 9. Nado et al. 2020 — prediction-time batch normalization

**Verified record.** Nado Z, Padhy S, Sculley D, D'Amour A, Lakshminarayanan B, Snoek J. *Evaluating Prediction-Time Batch Normalization for Robustness under Covariate Shift.* **arXiv:2006.10963** (v1 Jun 2020; v3 Jan 2021). **arXiv-only — no peer-reviewed venue** (the review cites it as arXiv: correct).
**Claim check (from the abstract, fetched):** prediction-time BN (recomputing BN statistics on small unlabeled batches of shifted data just before prediction) "significantly improves model accuracy and calibration under covariate shift" (ImageNet-C mCE 60.28%, SOTA at the time) — **but** "the method has mixed results when used alongside pre-training, and does not seem to perform as well under more natural types of dataset shift." The method intrinsically requires *batches*, so batch composition sensitivity is inherent.
**Review's characterization ("can help or badly hurt depending on batch composition/shift type"; "strong evidence of fragility"): DIRECTIONALLY ACCURATE but slightly sharpened.** Nado et al. themselves report strong *positive* results on synthetic corruption shift and mixed/negative results for natural shift and pre-training; the "badly hurt depending on batch composition" framing is more associated with the follow-up TTA literature. Recommendation: keep the citation, soften the wording to "Nado et al. show prediction-time BN helps on corruption shift but degrades under natural shift and with pre-training, and requires representative batches" — the cautionary use for V2.1 (small, shift-heavy NEH batches) remains justified.

## 10. OCT-specific RL navigation/slice selection

**Review's claim: no published RL slice-selection/navigation-in-OCT-volumes paper exists. VERIFIED as accurate (by structured search).** Searches for RL + retinal OCT B-scan slice selection/navigation returned no such paper. The nearest OCT-RL work found is **Xu et al. 2025, *Deep reinforcement learning for automatic defocus correction using OCT image intensity* (PMC12532345)** — DRL for axial-motion/focus stabilization *during acquisition*, not slice selection; does not fill the slot. The novelty claim and the "no OCT-validated RL recipe" warning in the review both stand.
Runner-up citation check: *Deep Reinforcement Learning for L3 Slice Localization in Sarcopenia Assessment* — verified as **Laousy O, Chassagnon G, Oyallon E, Paragios N, Revel M-P, Vakalopoulou M, MLMI 2021 (MICCAI workshop), LNCS 12966, pp. 317–326, DOI 10.1007/978-3-030-87589-3_33** (arXiv:2107.12800). The review's DOI is correct; naming the workshop **MLMI 2021** would make it more precise.

---

## Consolidated error/fix list for V21_LITERATURE_REVIEW.md

| # | Location | Problem | Fix |
|---|----------|---------|-----|
| 1 | §1 key refs (Alansary MedIA 2019) | DOI 10.1016/j.media.2019.02.005 wrong | Use **10.1016/j.media.2019.02.007** |
| 2 | §1 "Problem solved" + shortlist item 1 | Implies Ghesu's multi-scale stepping is fraction-of-volume relative | Reword: fixed ±1-voxel steps per pyramid level; physical step scales with scale resolution, not volume extent |
| 3 | §1 evidence + §6 key refs | Claims Alansary 2019 benchmarks PPO | They benchmark **DQN, DDQN, Duel-DQN, Duel-DDQN only**; no policy-gradient method |
| 4 | §2 (Shen) | "16(1):179, 2022" | Page range **179–195**; add DOI 10.3934/ipi.2021045 |
| 5 | §5 (Ng) | Theorem statement fine; add terminal-state condition | Note Φ(terminal)=0 required for episodic MDPs (incl. truncation states); add Wiewiora 2003 JAIR 19:205–208, DOI 10.1613/jair.1190 |
| 6 | §7 (Nado) | "badly hurt depending on batch composition" slightly overstates Nado itself | Soften per §9 above; Nado is arXiv-only |
| 7 | §2 (Pineda) | Repo link not independently verified this pass | Verify github.com/facebookresearch/active-mri-acquisition before thesis citation |
| 8 | §5 (Carrara) | Review already marks venue UNKNOWN | Confirmed still UNKNOWN in this pass (not checked — out of brief); leave flagged |

## Items verified clean (no change needed)

Ghesu TPAMI 2019 bibliographic record; Alansary MICCAI 2018; Alansary MedIA 2019 venue/volume/pages; Ng et al. ICML 1999 venue/pages/theorem; Altman 1999 book; Huang & Ontañón arXiv+FLAIRS and the "no canonical Q-learning masking reference" assessment; van Hasselt AAAI 2016; Wang ICML 2016; Pineda MICCAI 2020 record; Shen IPI 2022 venue correction; Lakshminarayanan NeurIPS 2017; Liu NeurIPS 2020; Nado arXiv id/authors; "no OCT slice-selection RL precedent" claim; Laousy MLMI 2021 DOI.

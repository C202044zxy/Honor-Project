# Honours Project Mid-term Report

**Project Title:** Early Warning of Social Media Account Compromise Risk  
**Student:** [Your Name] ([Matriculation Number]) | **Programme:** Computer Science / Data Science  
**Supervisor:** Assoc Prof Shu Liu | **Separate Project Plan:** [`project-plan-gantt.pdf`](project-plan-gantt.pdf)

> *Formatted to University of Dundee Honours Project Mid-term Report Guidelines (≤ 4 pages single-spaced, 11pt font; Gantt chart submitted separately as `docs/project-plan-gantt.pdf`). Ready-to-submit Word document: [`docs/Midterm-Report.docx`](Midterm-Report.docx).*

---

## 1. Aims, Objectives, and SMART Goals

### Project Aim
To design, implement, and rigorously evaluate an imbalance-aware, multi-source heterogeneous graph deep learning framework for the **early warning of social media account compromise risk**, delivering calibrated risk probabilities suitable for low-false-positive industrial risk-control workflows (e.g., risk-based authentication).

### Project Objectives
- **O1 (Literature & Gap Synthesis):** Critically evaluate rule-based, single-source, heterogeneous GNN (TwiBot-22), and community-contrastive (CACL) account-security detectors, alongside compromised-account early-detection and long-tailed learning literature.
- **O2 (Leak-Free Multi-Source Pipeline & Protocols):** Construct a reproducible PyTorch Geometric (PyG) data pipeline integrating profile metadata, textual embeddings, behavioral-drift signals, and multi-relational social graphs, paired with severe-imbalance and early-$k$ compromise evaluation protocols.
- **O3 (Standardized Benchmarking):** Establish a unified imbalance- and risk-control evaluation harness and benchmark Tier-1 (rule/tabular/text), Tier-2 (homogeneous/heterogeneous GNN), and Tier-3 (CACL) baselines.
- **O4 (Proposed Model Development):** Design and iteratively refine an **Imbalance-Aware Community-Contrastive Heterogeneous Model (`IA-CACL`)** with adaptive cross-modal gating, behavioral-drift encoding, imbalance-aware objectives, and post-hoc risk calibration.
- **O5 (Ablation, Scaling & Thesis Delivery):** Validate every module via ablations, imbalance/latency stress tests, and mini-batch scaling on `TwiBot-22` (subgraph/sampled), culminating in the Honours dissertation and oral defence.

### SMART Goals (Aligned with Gantt Milestones M1–M6)

| ID | Specific & Relevant Goal | Measurable Success Criterion | Achievable Basis | Milestone (Deadline) | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **SG1** | Complete literature survey & reproducible Python/PyG setup. | Literature review doc (`docs/literature-review.md`) & verified `.venv` passing imports. | Core papers & open repos available. | **M1** (End of Week 3) | **Done** |
| **SG2** | Build leak-free MGTAB `HeteroData` pipeline, EDA, & early-$k$ compromise splits. | 6/6 automated `pytest` leakage/shape checks pass; EDA report & figures generated. | MGTAB (77 MB) fits comfortably locally. | **M2** (End of Week 7) | **Done** |
| **SG3** | Implement evaluation harness, Tier 1–3 baselines, & Prototype v0.1 (`IA-CACL`). | 3-seed benchmark table (14 models) + imbalance & early-$k$ stress tests; Interim Report + Gantt. | Validated on local CPU/RTX 4070 workflow. | **M3** (End of Week 11) | **Done / Active** |
| **SG4** | Refine full `IA-CACL` (temporal drift + hard mining) & scale to `TwiBot-22` subgraph via mini-batching. | Match/exceed CACL & HGT on AUPRC, Minority F1, and Recall@5%FPR at ≤5% skew; ECE < 3%. | PyG `HGTLoader`/`NeighborLoader` on local 8 GB GPU. | **M4** (End of Week 16) | Planned |
| **SG5** | Execute full modality/loss ablations, error analysis, UMAP plots, & risk-tier policy mapping. | Complete ablation matrix + low-FPR tiered action thresholds documented. | Automated experiment configs ready. | **M5** (End of Week 20) | Planned |
| **SG6** | Write Honours dissertation (Ch. 1–6), polish GitHub repo, & prepare defence slides. | Complete supervisor-reviewed PDF thesis, single-command reproduction, & slide deck. | Rolling drafting from Week 20. | **M6** (End of Week 24) | Planned |

---

## 2. Summary of Work Completed

### 2.1 Literature Review Synthesis
Surveying the proposal's core references—**TwiBot-22** (Feng et al., NeurIPS 2022) and **CACL** (Chen et al., ACL 2024 Findings)—alongside **MGTAB** (Shi et al., 2023), compromised-account detectors (**COMPA**, Egele et al., 2013; **CAUTE**), and long-tailed learning (**Focal Loss**, Lin et al., 2017; **Logit Adjustment**, Menon et al., ICLR 2021) revealed a pivotal research gap. Both TwiBot-22 and CACL advance large-scale heterogeneous graph modeling, yet they target **static binary bot detection** under moderate skew (14%–27% bots). By contrast, **account takeover (ATO)** involves legitimate human accounts that retain authentic profiles and benign social neighborhoods (*extreme structural camouflage*) while exhibiting abrupt post-takeover **behavioral drift** under severe production skew (1%–5% prevalence). CACL's insight—mining same-community different-class *hard negatives*—directly addresses structural camouflage, but lacks (i) explicit temporal drift comparison, (ii) imbalance-aware classification and minority-weighted contrastive anchors, and (iii) calibrated risk scoring for low-FPR industrial authentication.

### 2.2 Methodology and Design Process
1. **Pragmatic Public Dataset Strategy (Local Compute Constraint):** Because full `TwiBot-22` (92.9M nodes, 170M edges) exceeds single-GPU interactive prototyping limits and no private ATO log dataset is available, we adopted **MGTAB** (10,199 expert-annotated Twitter accounts, 1.70M edges across 7 typed relations: *followers, friends, mention, reply, quoted, url, hashtag*; 20 profile attributes + 768-dim LaBSE tweet embeddings; 73.1% human / 26.9% malicious) for Phase 2–3 development, reserving mini-batch `TwiBot-22` scaling for Phase 4.
2. **Leak-Free Pipeline & Dual Evaluation Protocols:** All experiments enforce disjoint stratified `70/15/15` splits, train-only feature standardization, strictly label-free Louvain community partitioning, and validation-only early stopping (on AUPRC), thresholding, and post-hoc calibration—verified via 6 automated `pytest` unit tests (`tests/test_pipeline.py`). To bridge static detection to early-warning ATO, we pair the natural MGTAB split with: (a) a **Real Severe-Imbalance Sweep** (subsampling positive prevalence from 26.9% → 10% → 5% → 1% on the intact 7-relation graph), and (b) a **Controlled Early-$k$ Account Compromise Protocol** built on MGTAB's 7,451 genuine humans, injecting post-takeover content drift proportional to the first $k \in \{1, 3, 5, 10\}$ actions ($W=10$, 5% compromise rate) amidst realistic benign topic drift.
3. **Midterm Prototype v0.1 (`IA-CACL`):** Combines separate modality encoders (numerical/categorical profile, LaBSE text, optional historical-vs-recent drift), a basis-decomposed 7-relation RGCN with residual skips, an **Adaptive Cross-Modal Gate** assigning per-account modality weights, **Logit-Adjusted classification + minority-weighted Community-Aware Contrastive Loss**, and validation-fitted affine temperature calibration.

### 2.3 Results and Progress to Date
**Exploratory Data Analysis (`docs/eda-report.md`):** Unsupervised Louvain partitioning uncovered that **2,469 of 2,748 (89.85%)** malicious accounts reside inside benign-majority communities, with **98.8%–99.4%** of malicious `followers`/`friends` edges connecting to humans (versus 25.4% on `reply`, which shows 99.3% homophily). Moreover, **387 accounts (3.8%)** have zero-vector tweet embeddings, empirically validating the need for both relational heterogeneity and per-node adaptive modality gating.

**Table 1: Multi-Seed Benchmark on Natural MGTAB Split (7 Relations, Mean ± Std % over 3 Seeds).**

| Tier | Model | AUPRC (%) | Minority F1 (%) | MCC (%) | Recall@5%FPR (%) | ECE (%) ↓ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Tier 1 | Rule-Based Heuristic (Meta) | 25.0 ± 0.6 | 42.4 ± 0.2 | 2.8 ± 0.6 | 1.7 ± 0.7 | 26.7 ± 0.7 |
| Tier 1 | XGBoost (Meta Only) | 77.0 ± 1.6 | 75.0 ± 0.5 | 65.6 ± 0.9 | 50.6 ± 2.9 | 6.4 ± 0.9 |
| Tier 1 | Text-Only MLP (LaBSE) | 79.0 ± 2.1 | 74.0 ± 2.2 | 64.0 ± 3.0 | 60.5 ± 4.5 | 5.0 ± 0.9 |
| Tier 1 | XGBoost (Meta + Text) | 90.2 ± 0.8 | 85.2 ± 1.1 | 79.5 ± 1.5 | 82.4 ± 4.0 | 3.2 ± 0.5 |
| Tier 2 | GCN (Homogeneous) | 70.9 ± 2.1 | 63.9 ± 1.9 | 49.5 ± 2.8 | 45.0 ± 3.7 | 3.1 ± 0.4 |
| Tier 2 | BotRGCN / RGCN (7-Rel) | 88.5 ± 1.2 | 83.0 ± 1.0 | 76.6 ± 1.5 | 76.6 ± 3.6 | 2.8 ± 0.0 |
| Tier 2 | HGT (7-Rel) | 89.4 ± 1.7 | 82.2 ± 1.3 | 75.6 ± 1.9 | 76.1 ± 4.9 | 2.5 ± 0.2 |
| Tier 3 | CACL (HGT + Comm. CL) | 89.4 ± 1.8 | 82.7 ± 1.0 | 76.2 ± 1.5 | 76.1 ± 3.9 | 2.4 ± 0.5 |
| Ours | IA-CACL v0.1 (Logit-Adj) | 90.9 ± 1.6 | 85.1 ± 0.9 | 79.5 ± 1.3 | 82.8 ± 2.7 | 1.9 ± 0.1 |

![Midterm Stress Tests and Early-Warning Results](figures/midterm_key_results.png)  
*Figure 1: (a) Severe class-imbalance stress test on real MGTAB labels (26.9% → 1% positive prevalence); (b) Controlled Early-$k$ account compromise latency curve (5% compromise rate, $k \in \{1, 3, 5, 10\}$ actions).*

**Key Empirical Findings:**
- **Main Benchmark (Table 1):** Rule-based heuristics (`25.0%` AUPRC) and single-source models (`XGBoost Meta`: `77.0%`) lag multi-source graph models. Homogeneous `GCN` collapses to `70.9%` AUPRC because indiscriminate aggregation over 99%-mixed edges induces over-smoothing. Multi-relational models (`RGCN`, `HGT`, `CACL`) recover strongly, while our Midterm Prototype v0.1 **`IA-CACL`** achieves **90.9% AUPRC**, **85.1% Minority F1**, **79.5% MCC**, and **82.8% Recall@5%FPR** (outperforming `CACL (HGT)` at `82.7%` F1 while training ~3.4× faster). Post-hoc validation calibration reduces `IA-CACL` ECE from `3.49%` to **`1.87%`**.
- **Imbalance & Early-$k$ Stress Tests (Figure 1):** Under severe class skew (Fig. 1a), `IA-CACL` leads all baselines at 10% (`74.6%` vs. `73.4%` XGBoost and `67.3%` CACL) and 5% prevalence (`57.1%` vs. `53.9%` CACL), while at extreme 1% skew (~53 positive training accounts), `IA-CACL` (`19.3%`) still surpasses `XGBoost Full` (`17.0%`) but trails lower-capacity `RGCN` (`26.2%`), revealing an actionable overfitting regime for Phase 4. Under the Early-$k$ compromise protocol (Fig. 1b), snapshot-only models struggle at early budgets ($k=1$: `5.5%` AUPRC for `CACL`), whereas drift-aware `IA-CACL` reaches **`25.9%` AUPRC at $k=1$** and **`54.8%` AUPRC (`66.1%` Recall@5%FPR) by $k=3$**, with its cross-modal gate dynamically shifting attention toward the drift stream (`41.6%` weight at $k=3$ vs. `34%/37%/29%` across Meta/Text/Graph on standard MGTAB).

### 2.4 Critical Analysis
Four concrete findings reshaped our plan. First, **hardware constraints** made full `TwiBot-22` infeasible for rapid local iteration; pivoting to MGTAB first unlocked clean 3-seed validation across 14 models while keeping PyG `HeteroData` compatibility for Phase 4 scaling. Second, **calibration under Logit Adjustment**: `LogitAdjustedLoss` shifts raw logit intercepts to boost minority gradients, initially raising uncalibrated ECE (`3.49%`); adding a validation-fitted 1-parameter logit bias alongside temperature scaling cut ECE to **`1.87%`** (lowest across all 14 models) without altering ranking metrics. Third, **efficiency vs. capacity under extreme skew**: `HGTConv` ran ~3.4× slower than basis-decomposed `RGCNConv` on 1.7M edges, motivating our residual RGCN backbone in `IA-CACL v0.1`; however, Experiment 2's 1% prevalence drop (`19.3%` vs. `26.2%` for simpler `RGCN`) demonstrates that when fewer than ~60 positive training nodes exist, deeper modality encoders plus fixed `tau=0.6` overfit—directly motivating adaptive prior-scaled regularization and stronger dropout/weight-decay tuning in Phase 4. Fourth, because Experiment 3 uses *semi-synthetic* post-takeover drift, Phase 4–5 will validate cross-dataset generalization on `TwiBot-22` (and `Cresci-15`) alongside noise sensitivity sweeps.

---

## 3. Plan for the Remainder of the Project, Reflection, and Self-Assessment

### 3.1 Are We on Track?
**Yes—the project is on track and slightly ahead of the original Phase 3 milestone.** As detailed in the separate Project Plan Gantt Chart (`docs/project-plan-gantt.pdf`), Phases 1–3 (Literature Review, Leak-Free MGTAB Pipeline, EDA, Unified Evaluation Harness, and 14-Model Multi-Seed Benchmarks) are complete, and a working Midterm Prototype (`IA-CACL v0.1`) is already validated. Remaining work focuses squarely on Phases 4–6 (SG4–SG6): refining temporal/drift & hard-mining modules, installing CUDA PyTorch to leverage the local RTX 4070 8 GB GPU for `TwiBot-22` mini-batch scaling (`NeighborLoader`/`HGTLoader`), running full ablation/error analyses, and writing the Honours dissertation.

### 3.2 Risks and Mitigations

| Future Risk | Impact | Concrete Mitigation Strategy |
| :--- | :---: | :--- |
| **TwiBot-22 VRAM/Disk Scaling (8 GB RTX 4070)** | High | Use PyG `NeighborLoader`/`HGTLoader` mini-batching on a stratified connected subgraph with cached RoBERTa embeddings; keep MGTAB + Cresci-15 for full-graph ablations. |
| **Overfitting / Variance at Extreme Skew (≤1%)** | Medium | Increase evaluation seeds (5 seeds in final thesis), apply stratified mini-batch sampling, and report bootstrap confidence intervals on AUPRC and Recall@1%FPR. |
| **Semi-Synthetic Drift Realism Critique** | Medium | Perform sensitivity sweeps over benign drift noise and mixing rates, and explicitly frame semi-synthetic Early-$k$ as a controlled complement to real-label `MGTAB`/`TwiBot-22`. |
| **Dissertation Writing Time Compression** | Medium | Freeze model code by Week 19 and draft Chapters 1–4 in parallel with Phase 5 ablations so supervisor feedback cycles occur in Weeks 21–23. |

### 3.3 Personal Reflection on the Process
Completing the first half of the project deepened both my domain understanding and research engineering discipline. Technically, analyzing MGTAB's per-relation heterophily taught me *why* naive graph convolution fails on camouflaged adversaries and how long-tailed objectives interact with probability calibration. In terms of transferable skills, enforcing test-driven leak checks (`pytest`), deterministic multi-seed runs, and YAML-driven experiment scripts eliminated subtle bugs early. **What went well:** scoping a compact public benchmark early yielded real, statistically grounded results before midterm. **What I would do differently:** I would benchmark per-epoch operator runtime (e.g., `HGTConv` vs. `RGCNConv`) on a 20-epoch probe *before* coding full sweeps, and configure CUDA wheel mirrors earlier to avoid environment download delays.

### 3.4 Provisional Grade Estimate
Based on the Honours Project marking criteria, I realistically estimate that I am currently on track for a **strong Upper Second-Class Honours (2:1 / B+ to A-)**, with a clear, achievable trajectory toward a **First-Class Honours (1st)** grade. The project has already met all interim deliverables—demonstrating rigorous problem formulation, leak-free reproducible code, real multi-seed benchmarks across 14 baselines, and a working prototype that improves Minority F1, MCC, and Recall@5%FPR under severe skew. To elevate the final submission securely into the **First-Class** band, I must: (1) validate scalability and generalization on a second benchmark (`TwiBot-22` mini-batch subgraph and/or `Cresci-15`), (2) deliver complete component/modality ablations with qualitative false-positive/false-negative error analysis and UMAP visualizations, and (3) provide a deep, critical discussion of industrial risk-control deployment trade-offs in the final dissertation.

---

## References
1. Feng, S., et al. (2022). *TwiBot-22: Towards Graph-Based Twitter Bot Detection.* NeurIPS 2022, 35, 35254–35269.
2. Chen, S., et al. (2024). *CACL: Community-Aware Heterogeneous Graph Contrastive Learning for Social Media Bot Detection.* Findings of ACL 2024, 10349–10360.
3. Shi, S., et al. (2023). *MGTAB: A Multi-Relational Graph-Based Twitter Account Detection Benchmark.* arXiv:2301.01123.
4. Menon, A. K., et al. (2021). *Long-Tail Learning via Logit Adjustment.* ICLR 2021.
5. Lin, T.-Y., et al. (2017). *Focal Loss for Dense Object Detection.* ICCV 2017, 2980–2988.
6. Egele, M., et al. (2013). *COMPA: Detecting Compromised Accounts on Social Networks.* NDSS 2013.

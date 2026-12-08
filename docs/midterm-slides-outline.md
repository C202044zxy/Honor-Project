# Midterm Presentation Slide Outline (8–10 Minutes)

> **Project:** Early Warning of Social Media Account Compromise Risk  
> **Supervisor:** Assoc Prof Shu Liu  
> **Aligned Report:** [`docs/Midterm-Report.docx`](Midterm-Report.docx) | **Gantt Chart:** [`docs/project-plan-gantt.pdf`](project-plan-gantt.pdf)

---

## Slide-by-Slide Plan (10 Slides)

1. **Title & Motivation (0.5 min)**
   - Problem: Social media account takeover (ATO) causes identity fraud and disinformation; legacy rule engines and single-source classifiers suffer high false positives and slow adaptation.
   - Aim: Imbalance-aware, multi-source heterogeneous graph deep learning for **early-warning compromise risk scoring** with calibrated low-FPR operating points.

2. **Literature Synthesis & Research Gap (1.0 min)**
   - Core anchors: **TwiBot-22** (NeurIPS 2022, heterogeneous graph benchmark) and **CACL** (ACL 2024, community-aware hard-negative contrastive learning).
   - **Key Gap:** Both address *static binary bot detection* (14%–27% skew). Compromised accounts start as genuine humans embedded in benign communities (*extreme structural camouflage*), exhibit sudden *behavioral drift* over few actions, and occur at *1%–5% prevalence*.

3. **Dataset Strategy & MGTAB EDA Findings (1.0 min)**
   - Visual: [`docs/figures/eda_overview.png`](figures/eda_overview.png)
   - Pragmatic local-GPU workflow: **MGTAB** (10,199 accounts, 7 typed relations, 1.70M edges, 20 profile attributes + 768-dim LaBSE embeddings) for Phase 2–3 development before mini-batch `TwiBot-22` scaling in Phase 4.
   - Headline EDA discovery: **89.85%** of malicious accounts reside inside benign-majority Louvain communities; **98.8%–99.4%** of malicious follow/friend edges link to humans (vs. 25.4% on `reply`); **387 users (3.8%)** have zero-vector text embeddings.

4. **Leak-Free Evaluation Protocols & Metrics (1.0 min)**
   - Zero-leakage guarantees verified by 6 `pytest` checks (disjoint 70/15/15 stratified splits, train-only z-scoring, label-free Louvain communities, validation-only AUPRC early stopping / calibration / thresholding).
   - Risk-control metrics: `AUPRC`, `Minority F1`, `MCC`, `Recall@1%/5%FPR`, `ECE`.
   - Dual stress tests: (a) Real Imbalance Sweep (`26.9% -> 10% -> 5% -> 1%`); (b) Controlled Early-$k$ Account Compromise Protocol ($k \in \{1, 3, 5, 10\}$ on 7,451 genuine humans at 5% ATO rate).

5. **Midterm Prototype Architecture: `IA-CACL v0.1` (1.0 min)**
   - Diagram from [`docs/roadmap.md`](roadmap.md): Separate modality encoders (profile num/cat, text, optional drift) + residual basis-decomposed 7-relation RGCN + **Adaptive Cross-Modal Gate** + **Logit-Adjusted Loss** + **Minority-Weighted Community Contrastive Loss** + validation-fitted affine temperature calibration.

6. **Experiment 1: Main 14-Model Multi-Seed Benchmark (1.0 min)**
   - Visual: [`docs/figures/benchmark_main_comparison.png`](figures/benchmark_main_comparison.png)
   - Takeaways: Homogeneous `GCN`/`GAT` collapse (~71% AUPRC) due to 99% adversarial mixing; 7-relation models recover (~89%); **`IA-CACL v0.1`** achieves top **90.89% AUPRC**, **85.15% Minority F1**, **82.85% Recall@5%FPR**, and lowest **1.87% ECE** at 3.4× lower runtime than HGT.

7. **Experiments 2 & 3: Severe Imbalance & Early-$k$ Warning (1.5 min)**
   - Visual: [`docs/figures/midterm_key_results.png`](figures/midterm_key_results.png)
   - Imbalance sweep: `IA-CACL` leads at `26.9%`, `10%` (74.6%), and `5%` (57.1%); honest diagnosis of 1% skew (~53 training positives) where deeper encoders mildly overfit vs. simpler RGCN (19.3% vs. 26.2%).
   - Early-$k$ warning: Drift-aware `IA-CACL` reaches **25.9% AUPRC at $k=1$** (4.7× snapshot CACL) and **54.8% AUPRC / 66.1% Recall@5%FPR by $k=3$**.

8. **Calibration & Adaptive Cross-Modal Interpretability (0.5 min)**
   - Visual: [`docs/figures/calibration_and_fusion.png`](figures/calibration_and_fusion.png)
   - Affine temperature scaling cuts `IA-CACL` ECE from **3.49% → 1.87%** without altering ranking metrics.
   - Gate weights shift automatically from balanced (`33.7% / 37.1% / 29.2%` Meta/Text/Graph) on MGTAB to **41.6% Behavioral Drift** at $k=3$.

9. **Challenges, Risks & Post-Midterm Plan (1.0 min)**
   - Visual: [`docs/project-plan-gantt.pdf`](project-plan-gantt.pdf)
   - Status: On track (Phases 1–3 + Prototype v0.1 complete).
   - Next (Phases 4–6): Regularization & adaptive $\tau$ for $\le 1\%$ skew, CUDA mini-batch scaling on `TwiBot-22` (`NeighborLoader`/`HGTLoader`) + `Cresci-15`, full ablations/UMAP error analysis, and Honours dissertation.

10. **Summary & Anticipated Q&A Crib Sheet (0.5 min + Q&A)**
    - *Q1: Why MGTAB instead of TwiBot-22 right now?* -> MGTAB provides 7 real heterogeneous relations + LaBSE embeddings in 77 MB, enabling rigorous 3-seed validation across 14 models on local hardware while preserving PyG `HeteroData` compatibility for Phase 4 mini-batch TwiBot-22 scaling.
    - *Q2: Isn't Experiment 3 semi-synthetic?* -> Yes—and explicitly framed as a controlled complement (grounded in CAUTE/CADET) to our real-label MGTAB + real-label imbalance sweep, since platforms do not release private production ATO telemetry.
    - *Q3: Why did IA-CACL dip below RGCN at 1% skew?* -> At 1% skew on MGTAB, only ~53 positive accounts remain in training; IA-CACL's extra modality/gating parameters plus fixed `tau=0.6` mildly overfit. Addressing this via adaptive prior-scaled $\tau$, stronger regularization, and larger graphs (`TwiBot-22`) is our explicit Phase 4 priority.
    - *Q4: How does Logit Adjustment affect probability calibration?* -> It shifts raw class intercepts during training (raising raw ECE to 3.49%), which our validation-fitted temperature + scalar logit bias corrects cleanly to 1.87% ECE without changing AUPRC or Recall@FPR.

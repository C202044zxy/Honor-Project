# Honour Project Roadmap

> **Project Title:** Early Warning of Social Media Account Compromise Risk  
> **Supervisor:** Assoc Prof Shu Liu  
> **Related Documents:** [Project Proposal](S.Liu-Early%20Warning%20of%20Social%20Media%20Account%20Compromise%20Risk.md) | [Literature Review & Reference Survey](literature-review.md)

---

## 1. Project Goals & Success Criteria

### Primary Objectives
1. **Multi-Source Heterogeneous Modeling:** Build an end-to-end deep learning pipeline that integrates profile metadata, textual/content embeddings, temporal behavioral signals, and multi-relational social graph topology.
2. **Imbalance-Aware Representation Learning:** Design and evaluate learning objectives (combining community-aware contrastive learning with imbalance-aware losses) that maintain high minority-class recall without inflating false-positive rates under realistic class skew.
3. **Early-Warning Risk Scoring:** Formulate and evaluate early-stage compromise detection (detecting risk from limited recent observations / behavioral drift) with calibrated risk scores suitable for industrial risk-control scenarios (e.g., risk-based authentication).
4. **Reproducible Research & Thesis Delivery:** Deliver a clean, reproducible PyTorch / PyG codebase, thorough ablation and stress-test results, and a well-structured Honour Project dissertation and defence presentation.

### Quantitative Success Targets
- Outperform rule-based / tabular ML baselines (XGBoost, Random Forest) and single-source deep models (text-only / metadata-only) on **AUPRC**, **Minority F1**, **Macro-F1**, and **MCC**.
- Outperform or match standard heterogeneous GNN baselines (**RGCN**, **HGT**, and reproduced **CACL**) particularly under **severe class imbalance (1%–10% minority ratio)** and **early-observation settings (first $k$ actions)**.
- Demonstrate strong low-FPR operating performance (e.g., **Recall@1%FPR** and **Recall@5%FPR**) and probability calibration (**ECE**).

---

## 2. Proposed System Architecture Blueprint

```mermaid
flowchart LR
    subgraph S1["1. Multi-Source Data Ingestion"]
        A1["Profile Metadata<br/>(Numerical & Categorical)"]
        A2["User Content & Activity<br/>(Historical vs. Recent Window)"]
        A3["Social Interactions<br/>(Multi-Relational Edges)"]
    end

    subgraph S2["2. Heterogeneous Feature & Graph Encoding"]
        B1["Tabular MLP Encoder"]
        B2["PLM Encoder + Temporal Drift<br/>(RoBERTa / LaBSE + Window Diff)"]
        B3["Heterogeneous GNN Backbone<br/>(RGCN / HGT + Community Structure)"]
        B4["Adaptive Cross-Modal<br/>Feature Fusion"]
    end

    subgraph S3["3. Imbalance-Aware Learning Objectives"]
        C1["Community-Aware Supervised<br/>Contrastive Loss (Hard Mining)"]
        C2["Imbalance-Aware Classification<br/>(Focal / Logit-Adjusted / LDAM)"]
    end

    subgraph S4["4. Early Warning & Evaluation"]
        D1["Calibrated Compromise<br/>Risk Score (0 to 1)"]
        D2["Metrics: AUPRC, F1, MCC,<br/>Recall@Low-FPR, Early-k"]
    end

    A1 --> B1 --> B4
    A2 --> B2 --> B4
    A3 --> B3 --> B4
    B4 --> C1
    B4 --> C2
    C1 --> D1
    C2 --> D1
    D1 --> D2
```

---

## 3. Phased Execution Timeline (24-Week Honour Project Plan)

> *Note: Adjust week numbers to align with your university's official Interim Report, Final Thesis, and Oral Defence deadlines.*

```mermaid
flowchart LR
    P1["Phase 1 (W1-W3)<br/>Scoping & Setup"] --> P2["Phase 2 (W4-W6)<br/>Data & Graph Pipeline"]
    P2 --> P3["Phase 3 (W7-W10)<br/>Baselines & Metrics"]
    P3 --> P4["Phase 4 (W11-W16)<br/>Core Model & Losses"]
    P4 --> P5["Phase 5 (W17-W20)<br/>Ablations & Stress Tests"]
    P5 --> P6["Phase 6 (W21-W24)<br/>Thesis & Defence"]
```

### Phase 1 (Weeks 1–3): Literature Review, Problem Scoping & Environment Setup
**Objective:** Align expectations with supervisor, master the two core papers, and establish a reproducible development environment.

- **Tasks:**
  1. Complete deep reading of **TwiBot-22** (NeurIPS 2022) and **CACL** (ACL 2024 Findings), plus 4–6 supporting papers on heterogeneous GNNs (RGCN/HGT), imbalanced graph learning (Focal/LDAM/Logit Adjustment/GraphSMOTE), and compromised account detection (COMPA/CAUTE).
  2. Hold kickoff meeting with **Assoc Prof Shu Liu** to lock down dataset access, compute resources, and exact problem formulation (see [Section 6](#6-supervisor-kickoff-checklist)).
  3. Set up reproducible Python environment (`PyTorch`, `PyTorch Geometric`, `Transformers`, `scikit-learn`, `XGBoost`, `Weights & Biases` or `TensorBoard`, deterministic seeding).
  4. Clone and inspect official reference implementations (`LuoUndergradXJTU/TwiBot-22` and `SirryChen/CACL`) to understand data formats and training scripts.
- **Deliverables:**
  - Confirmed project scope & milestone schedule signed off by supervisor.
  - Working GPU/CPU environment with `environment.yml` / `pyproject.toml`.
  - Updated `docs/literature-review.md` incorporating supervisor feedback.

---

### Phase 2 (Weeks 4–6): Data Acquisition, Preprocessing & Heterogeneous Graph Pipeline
**Objective:** Build a clean, leak-free data pipeline supporting both standard heterogeneous benchmarks and early-warning compromise evaluation.

- **Tasks:**
  1. Acquire and inspect primary datasets:
     - **Fast-iteration benchmarks:** `TwiBot-20` and/or `MGTAB` (compact multi-relational heterogeneous graph with 7 edge types).
     - **Large-scale benchmark:** `TwiBot-22` (full graph via mini-batch neighborhood sampling `HGTLoader`/`NeighborLoader`, or a well-defined connected subgraph if GPU/storage is bounded).
  2. Construct a **controlled Early-Warning / Compromise Evaluation Split**:
     - Design time-windowed / early-$k$-post feature extraction (restricting post-takeover observations to the first $k \in \{1, 3, 5, 10\}$ actions).
     - If no real labeled ATO dataset is supplied by the lab, implement a principled **behavioral-drift / account-takeover simulation benchmark** (following CAUTE/CADET protocols) with configurable severe class imbalance (e.g., 1%, 5%, 10% compromised accounts).
  3. Implement modular feature extraction & caching:
     - Profile metadata cleaning, missing-value handling, normalization, and log scaling.
     - Pre-computed PLM embeddings (e.g., RoBERTa / DeBERTa / LaBSE) for user bios and tweet windows.
     - Heterogeneous `HeteroData` graph construction in PyG, verifying zero data leakage between train/val/test splits.
  4. Perform Exploratory Data Analysis (EDA): class ratios, degree distributions, homophily vs. heterophily ratios across edge types, and missing-modality statistics.
- **Deliverables:**
  - Automated preprocessing & PyG `HeteroData` builder scripts (`src/data/`).
  - EDA report (`docs/eda-report.md`) documenting dataset statistics and split integrity.

---

### Phase 3 (Weeks 7–10): Evaluation Harness & Baseline Reproduction
**Objective:** Establish a rigorous, standardized benchmark suite to quantify the limitations of rule-based, single-source, and standard GNN approaches.

- **Tasks:**
  1. Build a unified evaluation harness reporting:
     - **Imbalance-sensitive metrics:** AUPRC (PR-AUC), Minority-class Precision/Recall/F1, Macro-F1, MCC, AUROC.
     - **Risk-control metrics:** Recall@1%FPR, Recall@5%FPR, Expected Calibration Error (ECE).
     - **Early-warning metrics:** Detection performance across observation budgets $k \in \{1, 3, 5, 10\}$.
  2. Implement and benchmark **Tier-1 (Single-Source & Tabular) Baselines**:
     - Heuristic/rule-based risk baseline + `Random Forest` and `XGBoost` on metadata features.
     - Text-only MLP / Transformer classifier on tweet embeddings.
  3. Implement and benchmark **Tier-2 (Graph) Baselines**:
     - Homogeneous GNNs: `GCN`, `GAT`, `GraphSAGE`.
     - Heterogeneous GNNs: `RGCN`, `HGT` (or `HAN`).
  4. Reproduce **Tier-3 (State-of-the-Art Reference) Baseline**:
     - Reproduce **CACL** (community detection + hard positive/negative mining + supervised contrastive learning) on the project's data splits and log multi-seed mean ± std results.
- **Deliverables:**
  - Standardized benchmark table (`docs/baseline-results.md`) across all baseline tiers.
  - Draft **Interim / Progress Report** (if required mid-project).

---

### Phase 4 (Weeks 11–16): Core Model Design & Imbalance-Aware Early Warning
**Objective:** Design, implement, and iteratively refine the proposed deep learning model addressing the project's three core technical challenges.

- **Module A — Multi-Source Heterogeneous Feature Fusion (Weeks 11–12):**
  - Replace naive concatenation with an **adaptive modality fusion layer** (e.g., gated cross-modal attention) over profile metadata, content/behavioral embeddings, and heterogeneous graph representations.
  - Add **behavioral-drift encoding** (comparing recent activity window embeddings against historical account baseline embeddings) to directly capture account compromise signals.
- **Module B — Imbalance-Aware Learning Objectives (Weeks 13–14):**
  - Systematically evaluate and combine learning objectives tailored to skewed cybersecurity datasets:
    1. Standard Cross-Entropy vs. **Class-Weighted CE** vs. **Focal Loss** vs. **Logit-Adjusted / LDAM Loss**.
    2. **Imbalance-Aware Community Contrastive Learning:** Extend CACL's hard-sample mining with class-balanced / minority-emphasized contrastive weighting so rare compromised accounts form compact, separable representations even inside benign communities.
- **Module C — Early-Warning Risk Calibration & Efficiency (Weeks 15–16):**
  - Apply post-hoc probability calibration (e.g., temperature scaling on validation set) to output interpretable compromise risk scores.
  - Optimize mini-batch heterogeneous sampling (`NeighborLoader` / `HGTLoader`) so the pipeline scales cleanly to large graphs (`TwiBot-22`).
- **Deliverables:**
  - Full proposed model implementation (`src/models/`) with clean configuration files (`configs/`).
  - Multi-seed experimental logs comparing proposed method against all baselines.

---

### Phase 5 (Weeks 17–20): Ablation Studies, Robustness & Error Analysis
**Objective:** Validate every design decision scientifically and analyze practical deployment trade-offs.

- **Tasks:**
  1. **Modality Ablation:** Profile-only vs. Text-only vs. Graph-only vs. Pairwise combinations vs. Full multi-source fusion.
  2. **Component & Loss Ablation:** Remove/swap behavioral-drift encoder, community hard-sample mining, and imbalance-aware loss variants; measure impact on AUPRC, Minority F1, and MCC.
  3. **Class Imbalance Stress Test:** Sweep minority ratios (e.g., 15%, 10%, 5%, 2%, 1%) to prove graceful degradation relative to baselines.
  4. **Early-Warning Latency Analysis:** Plot AUPRC / Recall@5%FPR vs. observation window $k$ (how early can compromise be flagged?).
  5. **Qualitative & Industrial Risk-Control Analysis:**
     - Inspect false positives and false negatives (e.g., legitimate users with sudden topic changes vs. stealthy compromised accounts).
     - Visualize learned user embeddings (t-SNE / UMAP) before and after community-aware contrastive learning.
     - Map calibrated risk thresholds to tiered industrial actions (e.g., Low: allow, Medium: MFA challenge, High: freeze & alert).
- **Deliverables:**
  - Complete publication-quality plots and tables (`docs/experiments-summary.md`).
  - Finalized experiment archive with reproducible scripts.

---

### Phase 6 (Weeks 21–24): Dissertation Writing, Code Polish & Oral Defence
**Objective:** Synthesize findings into a rigorous Honour Project thesis and polished engineering deliverables.

- **Tasks:**
  1. Draft thesis chapters:
     - *Chapter 1: Introduction* (motivation, industrial relevance, problem statement, contributions).
     - *Chapter 2: Background & Literature Review* (rule-based/single-source methods, heterogeneous GNNs, TwiBot-22, CACL, compromised account early detection, imbalanced graph learning).
     - *Chapter 3: Methodology* (problem formulation, heterogeneous graph & drift representation, fusion architecture, imbalance-aware contrastive objective, risk calibration).
     - *Chapter 4: Experimental Setup* (datasets, early-warning protocol, baselines, metrics, implementation details).
     - *Chapter 5: Results & Analysis* (main comparison, ablations, imbalance & early-warning stress tests, case studies & visualizations).
     - *Chapter 6: Conclusion, Limitations & Future Work*.
  2. Polish repository (`README.md`, single-command reproduction scripts, cleaned configs, dependency lockfile).
  3. Incorporate supervisor feedback through 1–2 full revision cycles.
  4. Prepare defence slides and Q&A crib sheet (anticipating questions on dataset realism, leakage prevention, scalability, and false-positive cost).
- **Deliverables:**
  - Final Honour Project Dissertation (PDF/LaTeX).
  - Clean, documented GitHub repository (`C202044zxy/Honor-Project`).
  - Defence slide deck and optional lightweight risk-scoring visualization demo.

---

## 4. Proposed Repository Structure

As implementation progresses, organize the repository cleanly as follows:

```text
Honor-Project/
├── docs/                          # English project documentation, literature notes, roadmap, reports
│   ├── S.Liu-Early Warning of Social Media Account Compromise Risk.md
│   ├── literature-review.md
│   └── roadmap.md
├── configs/                       # YAML experiment configs (datasets, models, losses, seeds)
├── data/                          # Git-ignored raw & processed PyG datasets + cached PLM embeddings
├── scripts/                       # Data download, preprocessing, and reproducible run scripts
├── src/
│   ├── data/                      # Dataset loaders, HeteroData builders, early-warning splitters
│   ├── models/                    # Baselines (XGBoost, RGCN, HGT, CACL) & proposed model
│   ├── losses/                    # Focal, LDAM, Logit-Adjusted, Community-Aware Contrastive losses
│   ├── evaluation/                # Metrics (AUPRC, F1, MCC, Recall@FPR, ECE) & calibration
│   └── utils/                     # Seeding, logging, graph community detection helpers
├── notebooks/                     # EDA, embedding visualizations (t-SNE/UMAP), error analysis
├── tests/                         # Unit tests for data splits (leakage checks), losses, forward pass
├── .gitignore
└── README.md
```

---

## 5. Risk Register & Mitigation Plan

| Risk | Likelihood | Impact | Mitigation Strategy |
| :--- | :---: | :---: | :--- |
| **TwiBot-22 storage/compute bottleneck** (92.9M nodes, 170M edges) | High | High | Prototype and iterate on `TwiBot-20` and `MGTAB` first; use mini-batch sampling (`HGTLoader`/`NeighborLoader`) or a well-documented subgraph for TwiBot-22. |
| **No real labeled ATO/compromise dataset available** | High | Medium | Confirm with supervisor early; pair standard heterogeneous benchmarks (`TwiBot-22`, `MGTAB`) with a well-justified semi-synthetic behavioral-drift / early-$k$ compromise evaluation protocol (grounded in CAUTE/CADET). |
| **Model collapse under extreme class imbalance (<2% minority)** | Medium | High | Use stratified batch sampling, warm-up schedules, Logit Adjustment / Focal Loss, and track AUPRC/MCC rather than Accuracy for early stopping. |
| **Data leakage in graph preprocessing** | Medium | High | Fit scalers, community partitions, and thresholds strictly on training/transductive-safe views; write automated unit tests verifying no label leakage across splits. |
| **Scope creep (trying too many architectures)** | Medium | Medium | Freeze baseline list by Week 10; focus depth on 2–3 well-motivated technical contributions with thorough ablations rather than sprawling ad-hoc tweaks. |

---

## 6. Supervisor Kickoff Checklist (Assoc Prof Shu Liu)

Before starting Phase 2, confirm the following 5 questions with your supervisor:

1. **Dataset & Access:** Will the lab provide an internal/pre-processed dataset (e.g., pre-extracted TwiBot-22 embeddings or real/anonymized account compromise logs), or should we work exclusively with public datasets (`TwiBot-20`, `MGTAB`, `TwiBot-22`)?
2. **Task Formulation:** Should the primary evaluation focus on (a) heterogeneous bot/malicious account detection under severe class imbalance, (b) temporal/early-stage compromise risk simulation (behavioral drift), or (c) both?
3. **Compute Resources:** What GPU resources (e.g., lab server, HPC cluster, VRAM limits) and disk quota are available for PLM feature extraction and GNN training?
4. **Target Scope & Deliverables:** Is a lightweight prototype/demo dashboard expected alongside the model & thesis, or is this purely a research/algorithmic dissertation?
5. **Official Schedule:** What are the exact submission dates for the proposal/interim report, thesis draft, final thesis, and oral defence, and what is the preferred meeting cadence (weekly vs. bi-weekly)?

# Early Warning of Social Media Account Compromise Risk

**Honours Project** | **Supervisor:** Assoc Prof Shu Liu

An imbalance-aware, multi-source heterogeneous graph deep learning framework for early-stage detection of compromised social media accounts. Built with PyTorch and PyTorch Geometric (PyG), designed for reproducible local development on compact public benchmarks (`MGTAB`) and scalable mini-batch extension to large-scale benchmarks (`TwiBot-22`).

---

## Midterm Deliverables Index

| Deliverable | Path | Description |
| :--- | :--- | :--- |
| **Mid-term Report (≤ 4 Pages, Word)** | [`docs/Midterm-Report.docx`](docs/Midterm-Report.docx) | Submission-ready report formatted to University of Dundee guidelines (single-spaced, 11pt, embedded Table 1 & Figure 1). |
| **Mid-term Report (Markdown)** | [`docs/midterm-report.md`](docs/midterm-report.md) | Version-controlled Markdown equivalent of the Mid-term Report. |
| **Separate Project Plan (Gantt Chart)** | [`docs/project-plan-gantt.pdf`](docs/project-plan-gantt.pdf) / [PNG](docs/project-plan-gantt.png) | Visual 24-week timeline with phases, task dependencies, and SMART goal milestones (`M1`–`M6`). |
| **Midterm Presentation Outline** | [`docs/midterm-slides-outline.md`](docs/midterm-slides-outline.md) | 10-slide deck structure & examiner Q&A crib sheet. |
| **EDA Report** | [`docs/eda-report.md`](docs/eda-report.md) | MGTAB topology, per-relation homophily, adversarial mixing, and 89.85% structural camouflage analysis. |
| **Full Benchmark Tables & Figures** | [`docs/baseline-results.md`](docs/baseline-results.md) | Complete 14-model multi-seed benchmark, imbalance sweep (26.9% → 1%), and Early-$k$ latency curves. |
| **Literature Review & Roadmap** | [`docs/literature-review.md`](docs/literature-review.md) \| [`docs/roadmap.md`](docs/roadmap.md) | Deep survey of TwiBot-22, CACL, ATO early warning, and 6-phase execution plan. |

---

## Highlights of Midterm Empirical Results (MGTAB, 3 Seeds)

| Tier | Model | AUPRC (%) | Minority F1 (%) | MCC (%) | Recall@5%FPR (%) | ECE (%) ↓ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Tier 1 | Rule-Based Heuristic (Meta) | 24.97 ± 0.62 | 42.40 ± 0.21 | 2.85 ± 0.62 | 1.70 ± 0.71 | 26.68 ± 0.68 |
| Tier 1 | XGBoost (Meta Only) | 77.05 ± 1.65 | 75.04 ± 0.46 | 65.61 ± 0.85 | 50.65 ± 2.89 | 6.38 ± 0.94 |
| Tier 1 | Text-Only MLP (LaBSE) | 79.00 ± 2.07 | 74.03 ± 2.19 | 64.00 ± 2.96 | 60.52 ± 4.52 | 4.96 ± 0.86 |
| Tier 1 | XGBoost (Meta + Text) | 90.16 ± 0.79 | 85.16 ± 1.05 | 79.53 ± 1.47 | 82.36 ± 4.04 | 3.23 ± 0.45 |
| Tier 2 | GCN (Homogeneous) | 70.85 ± 2.14 | 63.86 ± 1.89 | 49.46 ± 2.83 | 44.98 ± 3.72 | 3.06 ± 0.44 |
| Tier 2 | BotRGCN / RGCN (7-Rel) | 88.52 ± 1.15 | 83.04 ± 1.03 | 76.59 ± 1.48 | 76.62 ± 3.60 | 2.76 ± 0.04 |
| Tier 2 | HGT (7-Rel) | 89.37 ± 1.73 | 82.21 ± 1.25 | 75.58 ± 1.93 | 76.05 ± 4.87 | 2.45 ± 0.21 |
| Tier 3 | CACL (HGT + Comm. CL) | 89.38 ± 1.76 | 82.73 ± 1.00 | 76.16 ± 1.47 | 76.13 ± 3.93 | 2.36 ± 0.54 |
| **Ours** | **IA-CACL v0.1 (Logit-Adj)** | **90.89 ± 1.64** | **85.15 ± 0.93** | **79.53 ± 1.32** | **82.85 ± 2.71** | **1.87 ± 0.12** |

- **Severe Imbalance Stress Test:** `IA-CACL v0.1` leads all baselines at `26.9%` (90.9% AUPRC), `10%` (74.6% vs. 73.4% XGBoost, 67.3% CACL), and `5%` (57.1% vs. 55.2% XGBoost, 53.9% CACL).
- **Early-$k$ Account Compromise Warning (5% ATO Rate):** Drift-aware `IA-CACL v0.1` achieves **25.9% AUPRC** at $k=1$ (4.7× snapshot CACL) and **54.8% AUPRC / 66.1% Recall@5%FPR** by $k=3$, automatically shifting **41.6%** adaptive gate weight to behavioral drift.

---

## Repository Structure

```text
Honor-Project/
├── configs/
│   └── midterm_mgtab.yaml         # Reproducible YAML config for all midterm experiments
├── data/                          # Git-ignored raw MGTAB tensors (downloaded via script)
├── docs/
│   ├── Midterm-Report.docx        # <=4-page formatted Mid-term Report (Word)
│   ├── midterm-report.md          # Mid-term Report (Markdown)
│   ├── project-plan-gantt.pdf     # Separate Project Plan Gantt Chart (PDF & PNG)
│   ├── midterm-slides-outline.md  # Oral presentation structure & Q&A prep
│   ├── eda-report.md              # MGTAB Exploratory Data Analysis
│   ├── baseline-results.md        # Complete 14-model & stress-test tables
│   ├── literature-review.md       # Literature survey
│   ├── roadmap.md                 # 24-week roadmap
│   └── figures/                   # High-resolution benchmark & EDA figures
├── outputs/                       # JSON artifacts (eda_summary.json, midterm_results.json)
├── scripts/
│   ├── download_data.py           # Download MGTAB / Cresci-15 public benchmarks
│   ├── run_eda.py                 # Generate EDA summary, plots & docs/eda-report.md
│   ├── run_midterm_benchmarks.py  # Run all 3 midterm experiments & plots
│   ├── generate_gantt.py          # Generate project-plan-gantt.{png,pdf}
│   └── build_midterm_report.py    # Build Midterm-Report.docx & midterm-report.md
├── src/
│   ├── data/                      # MGTAB loader, train-only scalers, splits & Early-k protocol
│   ├── models/                    # Tier-1 tabular/MLP, Tier-2/3 GNNs & CACL, IA-CACL v0.1
│   ├── losses/                    # Focal, Logit-Adjusted & Community-Aware Contrastive losses
│   ├── evaluation/                # AUPRC, F1, MCC, Recall@FPR, ECE & affine temp. scaling
│   ├── utils/                     # Deterministic seeding & label-free Louvain communities
│   └── training.py                # Leak-free training loop with AUPRC early stopping
├── tests/
│   └── test_pipeline.py           # Unit tests for zero leakage, losses, calibration & models
└── pyproject.toml
```

---

## Quickstart & Reproduction

### 1. Environment Setup
```bash
uv venv .venv --python 3.12

# Option A: CUDA GPU (recommended for local RTX 4070 / Phase 4 TwiBot-22 scaling)
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cu124

# Option B: Lightweight CPU install (~200 MB wheel)
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu

# Install project dependencies
uv pip install --python .venv/bin/python torch_geometric scikit-learn xgboost networkx matplotlib seaborn pandas scipy pyyaml pytest tqdm gdown python-docx
```
*(All training scripts automatically detect CUDA via `get_device(prefer_cuda=True)` with zero code changes.)*

### 2. Download Compact Public Dataset (MGTAB, 32 MB Archive)
```bash
.venv/bin/python scripts/download_data.py --dataset mgtab
```

### 3. Run Unit Tests (Zero-Leakage & Forward-Pass Verification)
```bash
.venv/bin/pytest -v
```

### 4. Reproduce All Midterm Artifacts (EDA, Benchmarks, Gantt, Report)
```bash
PYTHONPATH=. .venv/bin/python scripts/run_eda.py
PYTHONPATH=. .venv/bin/python scripts/run_midterm_benchmarks.py
.venv/bin/python scripts/generate_gantt.py
.venv/bin/python scripts/build_midterm_report.py
```

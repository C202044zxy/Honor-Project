#!/usr/bin/env python3
"""Run Exploratory Data Analysis (EDA) on MGTAB and generate report + figures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch

from src.data.mgtab import load_mgtab
from src.utils.community import detect_communities


def compute_relation_homophily(
    edge_index: torch.Tensor, edge_type: torch.Tensor, y: torch.Tensor, rel_id: int
) -> Dict[str, float]:
    """Compute edge count, homophily rate, and human-malicious cross-edge rate per relation."""
    mask = edge_type == rel_id
    ei = edge_index[:, mask]
    num_edges = int(ei.shape[1])
    if num_edges == 0:
        return {"edges": 0, "homophily": 0.0, "heterophily": 0.0, "mal_to_human_frac": 0.0}
    src_y = y[ei[0]]
    dst_y = y[ei[1]]
    same = (src_y == dst_y).float().mean().item()
    # Fraction of edges incident to malicious accounts that connect to benign humans
    mal_edges = (src_y == 1) | (dst_y == 1)
    if mal_edges.any():
        cross_among_mal = ((src_y != dst_y) & mal_edges).float().sum().item() / mal_edges.float().sum().item()
    else:
        cross_among_mal = 0.0
    return {
        "edges": num_edges,
        "homophily": float(same),
        "heterophily": float(1.0 - same),
        "mal_to_human_frac": float(cross_among_mal),
    }


def main() -> None:
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
    fig_dir = Path("docs/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_mgtab("data/raw")
    y = bundle.y
    n_total = bundle.num_nodes
    n_human = int((y == 0).sum().item())
    n_mal = int((y == 1).sum().item())
    pos_rate = n_mal / n_total

    # Per-relation statistics
    rel_stats: List[Dict[str, object]] = []
    for rel_id, rel_name in bundle.relation_names.items():
        st = compute_relation_homophily(bundle.edge_index, bundle.edge_type, y, rel_id)
        rel_stats.append({"id": rel_id, "name": rel_name, **st})

    # Node degree statistics (undirected total degree across all 7 relations)
    deg = torch.bincount(bundle.edge_index[0], minlength=n_total) + torch.bincount(
        bundle.edge_index[1], minlength=n_total
    )
    deg_human = deg[y == 0].numpy()
    deg_mal = deg[y == 1].numpy()

    # Community structure & structural camouflage analysis (Louvain on follow+friend graph)
    follow_mask = (bundle.edge_type == 0) | (bundle.edge_type == 1)
    comms = detect_communities(
        bundle.edge_index[:, follow_mask], n_total, method="louvain", seed=42
    )
    unique_comms, comm_counts = torch.unique(comms, return_counts=True)
    large_comms = unique_comms[comm_counts >= 20]
    mixed_comms = 0
    mal_in_majority_benign = 0
    for cid in unique_comms:
        members = comms == cid
        c_y = y[members]
        c_pos = int((c_y == 1).sum().item())
        c_neg = int((c_y == 0).sum().item())
        if c_pos > 0 and c_neg > 0:
            mixed_comms += 1
            if c_neg > c_pos:
                mal_in_majority_benign += c_pos
    camouflage_rate = mal_in_majority_benign / max(n_mal, 1)

    # Check NaN / Inf / missing values
    n_nan = int(torch.isnan(bundle.x_raw).sum().item())
    n_inf = int(torch.isinf(bundle.x_raw).sum().item())
    zero_text_users = int((bundle.text_emb.abs().sum(dim=1) == 0).sum().item())

    eda_summary = {
        "dataset": bundle.name,
        "num_nodes": n_total,
        "num_human": n_human,
        "num_malicious": n_mal,
        "malicious_ratio": pos_rate,
        "imbalance_ratio_neg_to_pos": n_human / max(n_mal, 1),
        "total_edges": int(bundle.edge_index.shape[1]),
        "num_relations": len(bundle.relation_names),
        "raw_feature_dim": int(bundle.x_raw.shape[1]),
        "meta_num_dim": int(bundle.meta_num.shape[1]),
        "meta_cat_dim": int(bundle.meta_cat.shape[1]),
        "text_emb_dim": int(bundle.text_emb.shape[1]),
        "nan_count": n_nan,
        "inf_count": n_inf,
        "zero_text_users": zero_text_users,
        "median_degree_human": float(np.median(deg_human)),
        "median_degree_malicious": float(np.median(deg_mal)),
        "mean_degree_human": float(np.mean(deg_human)),
        "mean_degree_malicious": float(np.mean(deg_mal)),
        "num_communities": int(len(unique_comms)),
        "num_large_communities_ge20": int(len(large_comms)),
        "num_mixed_communities": int(mixed_comms),
        "malicious_in_benign_majority_communities": int(mal_in_majority_benign),
        "structural_camouflage_rate": float(camouflage_rate),
        "relations": rel_stats,
    }

    with open(out_dir / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2)

    # ---- Plot 1: Multi-panel EDA overview ----
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # Panel A: Edge counts by relation type
    names = [r["name"] for r in rel_stats]
    counts = [r["edges"] / 1e3 for r in rel_stats]
    palette = sns.color_palette("viridis", len(names))
    axes[0].barh(names, counts, color=palette)
    axes[0].set_xlabel("Edge Count (thousands)")
    axes[0].set_xlim(0, max(counts) * 1.18)
    axes[0].set_title("(a) Multi-Relational Graph Scale")
    axes[0].invert_yaxis()
    for i, v in enumerate(counts):
        axes[0].text(v + 5, i, f"{v:.1f}k", va="center", fontsize=9)

    # Panel B: Homophily vs Malicious-to-Human cross-edge rate
    x_pos = np.arange(len(names))
    hom = [r["homophily"] * 100 for r in rel_stats]
    cross = [r["mal_to_human_frac"] * 100 for r in rel_stats]
    w = 0.38
    axes[1].bar(x_pos - w / 2, hom, width=w, label="Edge Homophily (%)", color="#2b6cb0")
    axes[1].bar(
        x_pos + w / 2, cross, width=w, label="Malicious→Human Mixing (%)", color="#e53e3e"
    )
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(names, rotation=35, ha="right")
    axes[1].set_ylabel("Percentage (%)")
    axes[1].set_ylim(0, 105)
    axes[1].set_title("(b) Homophily vs. Adversarial Mixing")
    axes[1].legend(fontsize=8.5, loc="lower right")

    # Panel C: Log-degree distribution (Human vs Malicious)
    axes[2].hist(
        np.log10(deg_human + 1),
        bins=35,
        alpha=0.65,
        density=True,
        label=f"Benign Human (n={n_human:,})",
        color="#3182ce",
    )
    axes[2].hist(
        np.log10(deg_mal + 1),
        bins=35,
        alpha=0.65,
        density=True,
        label=f"Malicious/Bot (n={n_mal:,})",
        color="#dd6b20",
    )
    axes[2].set_xlabel(r"$\log_{10}(\mathrm{Total\ Degree} + 1)$")
    axes[2].set_ylabel("Density")
    axes[2].set_title("(c) Degree Distribution by Class")
    axes[2].legend(fontsize=8.5)

    plt.tight_layout()
    fig.savefig(fig_dir / "eda_overview.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # ---- Write Markdown EDA Report ----
    rel_rows = "\n".join(
        f"| `{r['id']}` | `{r['name']}` | {r['edges']:,} | {r['homophily']*100:.2f}% | "
        f"{r['heterophily']*100:.2f}% | {r['mal_to_human_frac']*100:.2f}% |"
        for r in rel_stats
    )
    report = f"""# Exploratory Data Analysis (EDA) Report — MGTAB Benchmark

> **Project:** Early Warning of Social Media Account Compromise Risk  
> **Dataset:** MGTAB (Multi-Relational Graph-Based Twitter Account Detection Benchmark; Shi et al., 2023)  
> **Generated by:** [`scripts/run_eda.py`](../scripts/run_eda.py)

---

## 1. Dataset Overview & Modality Integrity

To support rapid, fully reproducible local development on an 8 GB VRAM GPU (NVIDIA RTX 4070 Laptop GPU) before scaling to TwiBot-22 in Phases 4–5, our midterm benchmark pipeline uses **MGTAB**—a compact, expert-annotated heterogeneous Twitter graph with multi-source profile metadata, pre-trained LaBSE tweet embeddings, and 7 distinct interaction relations.

| Property | Value |
| :--- | :--- |
| **Total Labeled Accounts** | {n_total:,} |
| **Benign Human Accounts (Class 0)** | {n_human:,} ({(1 - pos_rate)*100:.2f}%) |
| **Malicious / Bot Accounts (Class 1)** | {n_mal:,} ({pos_rate*100:.2f}%) |
| **Natural Imbalance Ratio (Human : Malicious)** | {n_human / max(n_mal, 1):.2f} : 1 |
| **Total Multi-Relational Edges** | {eda_summary['total_edges']:,} across {eda_summary['num_relations']} relation types |
| **Raw Feature Tensor Dimension** | {eda_summary['raw_feature_dim']} (`{eda_summary['meta_num_dim']}` numerical profile + `{eda_summary['meta_cat_dim']}` categorical profile + `{eda_summary['text_emb_dim']}` LaBSE text) |
| **Data Integrity (`NaN` / `Inf` / Zero-Text Users)** | `{n_nan}` NaNs, `{n_inf}` Infs, `{zero_text_users}` zero-text accounts |
| **Median / Mean Total Degree (Human)** | {eda_summary['median_degree_human']:.1f} / {eda_summary['mean_degree_human']:.1f} |
| **Median / Mean Total Degree (Malicious)** | {eda_summary['median_degree_malicious']:.1f} / {eda_summary['mean_degree_malicious']:.1f} |

---

## 2. Multi-Relational Topology & Adversarial Mixing Analysis

![MGTAB Multi-Relational EDA Overview](figures/eda_overview.png)

| Relation ID | Relation Name | Edge Count | Edge Homophily | Edge Heterophily | Malicious→Human Edge Mixing |
| :---: | :--- | ---: | ---: | ---: | ---: |
{rel_rows}

### Key Structural Findings Motivating Our Architecture

1. **Strong Heterogeneity Across Relations:** Interaction types exhibit dramatically different structural homophily and adversarial mixing rates. Treating all edges as a single homogeneous graph (as in GCN/GAT/GraphSAGE) collapses informative relational distinctions between *follow/friend* graphs and interaction/content-sharing graphs (*mention*, *reply*, *quoted*, *url*, *hashtag*).
2. **Substantial Structural Camouflage (Hard Negatives):** Running unsupervised Louvain community detection on the social graph (`followers` + `friends`, strictly label-free) yields **{eda_summary['num_communities']}** communities ({eda_summary['num_large_communities_ge20']} communities with $\\ge 20$ accounts). Crucially, **{eda_summary['malicious_in_benign_majority_communities']:,} out of {n_mal:,} ({camouflage_rate*100:.2f}%)** malicious accounts reside inside **benign-majority communities** ({eda_summary['num_mixed_communities']} mixed-label communities). This directly validates the core hypothesis behind CACL and our proposed model: standard neighborhood aggregation causes over-smoothing across camouflaged adversaries, necessitating **community-aware hard-negative contrastive separation**.
3. **Need for Severe-Imbalance & Early-Warning Evaluation Protocols:** While MGTAB's natural positive ratio ({pos_rate*100:.2f}%) is moderately imbalanced, real-world account takeover (ATO) prevalence is typically **1%–5%** and compromised accounts start from legitimate human profiles. Therefore, our midterm benchmark pairs the natural MGTAB split with:
   - A **Real-Label Severe Imbalance Stress Test** (subsampling positive prevalence from `{pos_rate*100:.1f}%` down to `10%`, `5%`, and `1%` while preserving full graph topology).
   - A **Controlled Early-$k$ Account Compromise (Behavioral-Drift) Protocol** built directly on MGTAB's {n_human:,} genuine human accounts and real malicious tweet embeddings, restricting post-takeover observation budgets to $k \\in \\{{1, 3, 5, 10\\}}$ actions at a 5% compromise rate.

---

## 3. Split Integrity & Zero-Leakage Guarantees

All preprocessing and evaluation routines enforce strict leak prevention, verified by automated unit tests (`tests/test_pipeline.py`):
- **Disjoint Stratified Splits:** `70% Train / 15% Validation / 15% Test`, stratified by class label with zero node overlap.
- **Train-Only Standardization:** Z-score mean and standard deviation are estimated exclusively on `train_mask` nodes.
- **Label-Free Community Partitioning:** Louvain communities are computed solely from graph connectivity (`edge_index`), never accessing node labels.
- **Validation-Only Calibration & Thresholding:** Post-hoc temperature scaling and F1-optimal operating thresholds are fitted strictly on `val_mask` logits/probabilities and applied unchanged to `test_mask`.
"""
    Path("docs/eda-report.md").write_text(report, encoding="utf-8")
    print("EDA complete. Saved docs/eda-report.md, docs/figures/eda_overview.png, outputs/eda_summary.json")
    print(json.dumps(eda_summary, indent=2))


if __name__ == "__main__":
    main()

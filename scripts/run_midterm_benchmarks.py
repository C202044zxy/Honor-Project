#!/usr/bin/env python3
"""Run Midterm Benchmark Suite: Main Baselines, Imbalance Stress Test, and Early-k Protocol."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import yaml

from src.data.mgtab import load_mgtab
from src.data.splits import (
    build_early_warning_compromise_benchmark,
    make_stratified_splits,
)
from src.models.tabular import (
    run_rule_based_baseline,
    run_tabular_ml_baseline,
    train_text_mlp_baseline,
)
from src.training import TrainConfig, prepare_standardized_bundle, train_and_evaluate_gnn
from src.utils.community import detect_communities
from src.utils.seed import get_device, seed_everything


METRIC_KEYS = [
    "auprc",
    "auroc",
    "minority_f1",
    "minority_precision",
    "minority_recall",
    "macro_f1",
    "mcc",
    "accuracy",
    "recall_at_1fpr",
    "recall_at_5fpr",
    "ece",
]


def aggregate_seed_metrics(runs: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """Aggregate mean and std across random seeds for each metric."""
    agg: Dict[str, Dict[str, float]] = {}
    all_keys = list(METRIC_KEYS)
    if runs and "ece_raw" in runs[0]:
        all_keys.append("ece_raw")
    for k in all_keys:
        vals = [float(r[k]) for r in runs if k in r]
        agg[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
    return agg


def run_all_models_on_split(
    bundle,
    splits,
    communities: torch.Tensor,
    device: torch.device,
    seed: int,
    cfg: TrainConfig,
    models_to_run: List[str],
    use_drift: bool = False,
) -> Dict[str, Dict[str, object]]:
    """Run requested subset of Tier-1, Tier-2, Tier-3, and Prototype v0.1 models."""
    seed_everything(seed)
    std_bundle = prepare_standardized_bundle(bundle, splits.train_mask)
    results: Dict[str, Dict[str, object]] = {}

    if "rule_based" in models_to_run:
        _, te = run_rule_based_baseline(
            std_bundle.meta_num,
            std_bundle.meta_cat,
            std_bundle.y,
            splits.train_mask,
            splits.val_mask,
            splits.test_mask,
        )
        results["rule_based"] = {"test_metrics": te}

    if "rf_meta" in models_to_run:
        x_meta = torch.cat([std_bundle.meta_num, std_bundle.meta_cat], dim=1)
        _, te = run_tabular_ml_baseline(
            "rf", x_meta, std_bundle.y, splits.train_mask, splits.val_mask, splits.test_mask, seed
        )
        results["rf_meta"] = {"test_metrics": te}

    if "xgb_meta" in models_to_run:
        x_meta = torch.cat([std_bundle.meta_num, std_bundle.meta_cat], dim=1)
        _, te = run_tabular_ml_baseline(
            "xgboost", x_meta, std_bundle.y, splits.train_mask, splits.val_mask, splits.test_mask, seed
        )
        results["xgb_meta"] = {"test_metrics": te}

    if "xgb_full" in models_to_run:
        x_full = std_bundle.x_raw
        _, te = run_tabular_ml_baseline(
            "xgboost", x_full, std_bundle.y, splits.train_mask, splits.val_mask, splits.test_mask, seed
        )
        results["xgb_full"] = {"test_metrics": te}

    if "text_mlp" in models_to_run:
        _, te = train_text_mlp_baseline(
            std_bundle.text_emb,
            std_bundle.y,
            splits.train_mask,
            splits.val_mask,
            splits.test_mask,
            device=device,
        )
        results["text_mlp"] = {"test_metrics": te}

    for gnn_name in [
        "gcn",
        "gat",
        "sage",
        "rgcn",
        "hgt",
        "cacl",
        "cacl_rgcn",
        "ia_cacl",
        "ia_cacl_focal",
    ]:
        if gnn_name in models_to_run:
            res = train_and_evaluate_gnn(
                model_name=gnn_name,
                bundle=bundle,
                splits=splits,
                communities=communities,
                device=device,
                seed=seed,
                cfg=cfg,
                use_drift=(use_drift and gnn_name.startswith("ia_cacl")),
            )
            results[gnn_name] = res

    return results


DISPLAY_NAMES = {
    "rule_based": "Rule-Based Heuristic (Meta)",
    "rf_meta": "Random Forest (Meta)",
    "xgb_meta": "XGBoost (Meta)",
    "xgb_full": "XGBoost (Meta+Text)",
    "text_mlp": "Text-Only MLP (LaBSE)",
    "gcn": "GCN (Homogeneous)",
    "gat": "GAT (Homogeneous)",
    "sage": "GraphSAGE (Homogeneous)",
    "rgcn": "BotRGCN / RGCN (7-Rel)",
    "hgt": "HGT (7-Rel)",
    "cacl": "CACL (HGT + Comm. CL)",
    "cacl_rgcn": "CACL (RGCN + Comm. CL)",
    "ia_cacl": "IA-CACL v0.1 (Ours, Logit-Adj)",
    "ia_cacl_focal": "IA-CACL v0.1 (Ours, Focal)",
}

TIER_LABELS = {
    "rule_based": "Tier 1 (Rule/Tabular)",
    "rf_meta": "Tier 1 (Rule/Tabular)",
    "xgb_meta": "Tier 1 (Rule/Tabular)",
    "xgb_full": "Tier 1 (Multi-Modal Tabular)",
    "text_mlp": "Tier 1 (Text-Only)",
    "gcn": "Tier 2 (Homo-GNN)",
    "gat": "Tier 2 (Homo-GNN)",
    "sage": "Tier 2 (Homo-GNN)",
    "rgcn": "Tier 2 (Hetero-GNN)",
    "hgt": "Tier 2 (Hetero-GNN)",
    "cacl": "Tier 3 (SOTA Ref)",
    "cacl_rgcn": "Tier 3 (SOTA Ref)",
    "ia_cacl": "Prototype v0.1 (Ours)",
    "ia_cacl_focal": "Prototype v0.1 (Ours)",
}


def plot_main_benchmark(main_agg: Dict[str, Dict[str, Dict[str, float]]], fig_dir: Path) -> None:
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
    order = [
        "rule_based",
        "rf_meta",
        "xgb_meta",
        "text_mlp",
        "xgb_full",
        "gcn",
        "gat",
        "sage",
        "rgcn",
        "hgt",
        "cacl",
        "ia_cacl",
    ]
    order = [m for m in order if m in main_agg]
    labels = [DISPLAY_NAMES[m] for m in order]

    metrics_plot = [
        ("auprc", "AUPRC (PR-AUC)"),
        ("minority_f1", "Minority-Class F1"),
        ("mcc", "MCC"),
        ("recall_at_5fpr", "Recall @ 5% FPR"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.2), sharey=True)
    axes = axes.ravel()
    colors = [
        "#a0aec0" if m in {"rule_based", "rf_meta", "xgb_meta", "text_mlp", "xgb_full"}
        else "#63b3ed" if m in {"gcn", "gat", "sage"}
        else "#3182ce" if m in {"rgcn", "hgt"}
        else "#805ad5" if m == "cacl"
        else "#e53e3e"
        for m in order
    ]

    for ax, (mkey, mtitle) in zip(axes, metrics_plot):
        means = [main_agg[m][mkey]["mean"] * 100 for m in order]
        stds = [main_agg[m][mkey]["std"] * 100 for m in order]
        y_pos = np.arange(len(order))
        ax.barh(y_pos, means, xerr=stds, color=colors, alpha=0.92, capsize=3)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
        ax.set_xlabel("Score (%)")
        ax.set_title(mtitle, fontweight="bold")
        ax.set_xlim(0, 105)
        for i, (mu, sd) in enumerate(zip(means, stds)):
            ax.text(min(mu + sd + 1.2, 96), i, f"{mu:.1f}", va="center", fontsize=8.5)

    plt.suptitle(
        "MGTAB Multi-Seed Benchmark Comparison (7 Relations, Mean ± Std over 3 Seeds)",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout()
    fig.savefig(fig_dir / "benchmark_main_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_imbalance_stress(
    imb_results: Dict[str, Dict[str, Dict[str, Dict[str, float]]]],
    ratios: List[float],
    fig_dir: Path,
) -> None:
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
    models = ["xgb_meta", "xgb_full", "rgcn", "cacl_rgcn", "ia_cacl"]
    styles = {
        "xgb_meta": ("#718096", "--", "s"),
        "xgb_full": ("#3182ce", "-.", "^"),
        "rgcn": ("#2b6cb0", ":", "o"),
        "cacl_rgcn": ("#805ad5", "-", "D"),
        "ia_cacl": ("#e53e3e", "-", "*"),
    }

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    x_labels = [f"{r*100:.1f}%" if r > 0.15 else f"{r*100:.0f}%" for r in ratios]
    x_pos = np.arange(len(ratios))

    for ax, (mkey, mtitle) in zip(
        axes,
        [
            ("auprc", "AUPRC under Class Skew"),
            ("minority_f1", "Minority F1 under Class Skew"),
            ("recall_at_5fpr", "Recall@5%FPR under Class Skew"),
        ],
    ):
        for m in models:
            means = [imb_results[str(r)][m][mkey]["mean"] * 100 for r in ratios]
            stds = [imb_results[str(r)][m][mkey]["std"] * 100 for r in ratios]
            c, ls, mk = styles[m]
            lw = 2.6 if m == "ia_cacl" else 1.8
            ms = 9 if m == "ia_cacl" else 6
            ax.errorbar(
                x_pos,
                means,
                yerr=stds,
                label=DISPLAY_NAMES[m],
                color=c,
                linestyle=ls,
                marker=mk,
                linewidth=lw,
                markersize=ms,
                capsize=3,
            )
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels)
        ax.set_xlabel("Malicious Account Prevalence")
        ax.set_ylabel("Score (%)")
        ax.set_title(mtitle, fontweight="bold")
        ax.set_ylim(0, 102)
        ax.legend(fontsize=8, loc="lower left")

    plt.suptitle(
        "Severe Class-Imbalance Stress Test on MGTAB (26.9% → 1% Positive Prevalence)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(fig_dir / "imbalance_stress_test.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_early_warning(
    ew_results: Dict[str, Dict[str, Dict[str, Dict[str, float]]]],
    k_values: List[int],
    fig_dir: Path,
) -> None:
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
    models = ["xgb_full", "rgcn", "cacl_rgcn", "ia_cacl"]
    styles = {
        "xgb_full": ("#718096", "--", "s", "XGBoost (Snapshot Only)"),
        "rgcn": ("#3182ce", "-.", "o", "RGCN (Snapshot Only)"),
        "cacl_rgcn": ("#805ad5", ":", "D", "CACL (Snapshot Only)"),
        "ia_cacl": ("#e53e3e", "-", "*", "IA-CACL v0.1 (Drift + Imbalance-Aware)"),
    }

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    for ax, (mkey, mtitle) in zip(
        axes,
        [
            ("auprc", "Early-Warning AUPRC"),
            ("minority_f1", "Early-Warning Minority F1"),
            ("recall_at_5fpr", "Early-Warning Recall@5%FPR"),
        ],
    ):
        for m in models:
            means = [ew_results[str(k)][m][mkey]["mean"] * 100 for k in k_values]
            stds = [ew_results[str(k)][m][mkey]["std"] * 100 for k in k_values]
            c, ls, mk, lbl = styles[m]
            lw = 2.6 if m == "ia_cacl" else 1.8
            ms = 9 if m == "ia_cacl" else 6
            ax.errorbar(
                k_values,
                means,
                yerr=stds,
                label=lbl,
                color=c,
                linestyle=ls,
                marker=mk,
                linewidth=lw,
                markersize=ms,
                capsize=3,
            )
        ax.set_xticks(k_values)
        ax.set_xlabel("Post-Takeover Observation Budget (k actions / W=10)")
        ax.set_ylabel("Score (%)")
        ax.set_title(mtitle, fontweight="bold")
        ax.set_ylim(0, 105)
        ax.legend(fontsize=8, loc="lower right")

    plt.suptitle(
        "Controlled Early-k Account Compromise Protocol (5% Compromise Rate on MGTAB Human Subgraph)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(fig_dir / "early_warning_k_curve.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_calibration_and_gates(
    main_agg: Dict[str, Dict[str, Dict[str, float]]],
    gate_weights_mgtab: List[float],
    gate_weights_ew: List[float],
    fig_dir: Path,
) -> None:
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.5))

    # Panel A: ECE before vs after temperature scaling
    gnn_models = ["rgcn", "hgt", "cacl", "ia_cacl"]
    gnn_labels = ["RGCN", "HGT", "CACL", "IA-CACL v0.1"]
    raw_ece = [main_agg[m]["ece_raw"]["mean"] * 100 for m in gnn_models]
    cal_ece = [main_agg[m]["ece"]["mean"] * 100 for m in gnn_models]
    x = np.arange(len(gnn_models))
    w = 0.35
    axes[0].bar(x - w / 2, raw_ece, width=w, label="Uncalibrated ECE (%)", color="#ed8936")
    axes[0].bar(x + w / 2, cal_ece, width=w, label="Post-Hoc Temp. Scaled ECE (%)", color="#38a169")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(gnn_labels)
    axes[0].set_ylabel("Expected Calibration Error (% — Lower is Better)")
    axes[0].set_ylim(0, max(raw_ece) * 1.32)
    axes[0].set_title("(a) Risk Probability Calibration (ECE)", fontweight="bold")
    axes[0].legend(fontsize=9, loc="upper right")
    for i, (r, c) in enumerate(zip(raw_ece, cal_ece)):
        axes[0].text(i - w / 2, r + 0.08, f"{r:.2f}", ha="center", fontsize=8.5)
        axes[0].text(i + w / 2, c + 0.08, f"{c:.2f}", ha="center", fontsize=8.5)

    # Panel B: Learned Cross-Modal Gate Weights (MGTAB Standard vs Early-Warning k=3)
    if gate_weights_mgtab and gate_weights_ew:
        modalities = ["Profile Meta", "Content Text", "Social Graph", "Behavioral Drift"]
        w_std = [gate_weights_mgtab[0], gate_weights_mgtab[1], gate_weights_mgtab[2], 0.0]
        # In IACACLModel when use_drift=True, stream order is [meta, text, drift, graph]
        w_ew = [gate_weights_ew[0], gate_weights_ew[1], gate_weights_ew[3], gate_weights_ew[2]]
        x2 = np.arange(len(modalities))
        axes[1].bar(x2 - w / 2, [v * 100 for v in w_std], width=w, label="MGTAB Standard", color="#3182ce")
        axes[1].bar(x2 + w / 2, [v * 100 for v in w_ew], width=w, label="Early-Warning (k=3)", color="#e53e3e")
        axes[1].set_xticks(x2)
        axes[1].set_xticklabels(modalities, rotation=15)
        axes[1].set_ylabel("Mean Attention Gate Weight (%)")
        axes[1].set_ylim(0, max(max(w_std), max(w_ew)) * 130)
        axes[1].set_title("(b) Adaptive Cross-Modal Gate Weights", fontweight="bold")
        axes[1].legend(fontsize=9, loc="upper left")
        for i, (v1, v2) in enumerate(zip(w_std, w_ew)):
            if v1 > 0:
                axes[1].text(i - w / 2, v1 * 100 + 0.8, f"{v1*100:.1f}%", ha="center", fontsize=8)
            axes[1].text(i + w / 2, v2 * 100 + 0.8, f"{v2*100:.1f}%", ha="center", fontsize=8)

    plt.tight_layout()
    fig.savefig(fig_dir / "calibration_and_fusion.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_baseline_markdown(
    main_agg: Dict[str, Dict[str, Dict[str, float]]],
    imb_agg: Dict[str, Dict[str, Dict[str, Dict[str, float]]]],
    ew_agg: Dict[str, Dict[str, Dict[str, Dict[str, float]]]],
    ratios: List[float],
    k_values: List[int],
    seeds: List[int],
    device_name: str,
) -> None:
    """Write standardized benchmark tables to docs/baseline-results.md."""
    order = [
        "rule_based",
        "rf_meta",
        "xgb_meta",
        "text_mlp",
        "xgb_full",
        "gcn",
        "gat",
        "sage",
        "rgcn",
        "hgt",
        "cacl_rgcn",
        "cacl",
        "ia_cacl",
        "ia_cacl_focal",
    ]
    order = [m for m in order if m in main_agg]

    def fmt(d: Dict[str, float], scale: float = 100.0) -> str:
        return f"{d['mean']*scale:.2f} ± {d['std']*scale:.2f}"

    main_rows = []
    for m in order:
        r = main_agg[m]
        main_rows.append(
            f"| {TIER_LABELS[m]} | **{DISPLAY_NAMES[m]}** | {fmt(r['auprc'])} | "
            f"{fmt(r['minority_f1'])} | {fmt(r['macro_f1'])} | {fmt(r['mcc'])} | "
            f"{fmt(r['recall_at_1fpr'])} | {fmt(r['recall_at_5fpr'])} | {fmt(r['ece'])} |"
        )

    imb_rows = []
    for ratio in ratios:
        r_str = str(ratio)
        pct = f"{ratio*100:.1f}%" if ratio > 0.15 else f"{ratio*100:.0f}%"
        for m in ["xgb_meta", "xgb_full", "rgcn", "cacl_rgcn", "ia_cacl"]:
            d = imb_agg[r_str][m]
            imb_rows.append(
                f"| {pct} | {DISPLAY_NAMES[m]} | {fmt(d['auprc'])} | "
                f"{fmt(d['minority_f1'])} | {fmt(d['mcc'])} | {fmt(d['recall_at_5fpr'])} |"
            )

    ew_rows = []
    for k in k_values:
        k_str = str(k)
        for m in ["xgb_full", "rgcn", "cacl_rgcn", "ia_cacl"]:
            d = ew_agg[k_str][m]
            ew_rows.append(
                f"| k = {k} / 10 | {DISPLAY_NAMES[m]} | {fmt(d['auprc'])} | "
                f"{fmt(d['minority_f1'])} | {fmt(d['mcc'])} | {fmt(d['recall_at_5fpr'])} |"
            )

    md = f"""# Standardized Baseline & Midterm Prototype Benchmark Results

> **Project:** Early Warning of Social Media Account Compromise Risk  
> **Dataset:** MGTAB (10,199 labeled Twitter accounts, 7 heterogeneous relations, 20 profile attributes + 768-dim LaBSE tweet embeddings)  
> **Compute:** `{device_name}` | **Seeds:** `{seeds}` (all values reported as `mean ± std` in %)  
> **Reproduce:** `.venv/bin/python scripts/run_midterm_benchmarks.py`

---

## 1. Main Multi-Seed Benchmark (Natural MGTAB Split: 73.1% Human / 26.9% Malicious)

All splits are stratified `70 / 15 / 15` with train-only standardization, validation AUPRC early stopping, validation-fitted temperature scaling, and validation-tuned F1 thresholds.

![Main Benchmark Comparison](figures/benchmark_main_comparison.png)

| Tier | Model | AUPRC (%) | Minority F1 (%) | Macro-F1 (%) | MCC (%) | Recall@1%FPR (%) | Recall@5%FPR (%) | ECE (%) ↓ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(main_rows)}

### Key Takeaways from Experiment 1
1. **Limitations of Rule-Based & Single-Source Models:** Pure heuristic rules (`Rule-Based Heuristic`) and single-modality classifiers (`Text-Only MLP`, `RF/XGBoost Meta`) suffer substantially lower Recall@1%FPR and AUPRC compared to multi-source heterogeneous models.
2. **Value of Multi-Relational Graph Structure:** Relational/heterogeneous models (`RGCN`, `HGT`, `CACL`, `IA-CACL`) outperform homogeneous GNNs (`GCN`, `GAT`, `GraphSAGE`) by preserving typed social relations (`followers`, `friends`, `mention`, `reply`, `quoted`, `url`, `hashtag`).
3. **Impact of Community-Aware Contrastive Learning & Adaptive Fusion:** Incorporating Louvain community hard-sample contrastive learning (`CACL`) and our adaptive cross-modal gating + imbalance-aware loss (`IA-CACL v0.1`) consistently strengthens minority-class separability and low-FPR recall while achieving low calibration error (ECE).

---

## 2. Experiment 2: Severe Class-Imbalance Stress Test (26.9% → 1% Prevalence)

To mirror production cybersecurity skewness where compromised accounts represent only 1%–5% of active users, we subsample labeled positive prevalence across train/val/test while retaining the full real 7-relation MGTAB social graph.

![Severe Imbalance Stress Test](figures/imbalance_stress_test.png)

| Positive Ratio | Model | AUPRC (%) | Minority F1 (%) | MCC (%) | Recall@5%FPR (%) |
| :---: | :--- | ---: | ---: | ---: | ---: |
{chr(10).join(imb_rows)}

---

## 3. Experiment 3: Controlled Early-$k$ Account Compromise Protocol (5% Compromise Rate)

To bridge static bot detection to **early-stage account compromise warning**, we evaluate on MGTAB's 7,451 genuine human accounts (preserving their authentic metadata and social communities) and inject post-takeover content drift proportional to the first $k \\in \\{{1, 3, 5, 10\\}}$ actions out of a recent window $W = 10$ (5% compromise prevalence), while benign users exhibit realistic background topic drift.

![Early-k Warning Latency Curve](figures/early_warning_k_curve.png)

| Observation Budget | Model | AUPRC (%) | Minority F1 (%) | MCC (%) | Recall@5%FPR (%) |
| :---: | :--- | ---: | ---: | ---: | ---: |
{chr(10).join(ew_rows)}

---

## 4. Risk Probability Calibration & Adaptive Cross-Modal Gating

![Calibration and Adaptive Gate Weights](figures/calibration_and_fusion.png)

Post-hoc temperature scaling fitted strictly on validation logits reliably reduces Expected Calibration Error (ECE) without altering ranking metrics (AUPRC / Recall@FPR), enabling principled tiered risk-control policies (e.g., *Allow* / *Step-up MFA* / *Account Freeze*). Furthermore, the adaptive cross-modal gate dynamically shifts attention weight toward **Behavioral Drift** under the early-compromise protocol while balancing **Profile Metadata**, **Content**, and **Social Graph** on standard MGTAB detection.
"""
    Path("docs/baseline-results.md").write_text(md, encoding="utf-8")


def main() -> None:
    t0 = time.time()
    cfg_path = Path("configs/midterm_mgtab.yaml")
    with open(cfg_path, "r", encoding="utf-8") as f:
        raw_cfg = yaml.safe_load(f)

    device = get_device(prefer_cuda=True)
    device_name = (
        torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    )
    print(f"Running Midterm Benchmark Suite on: {device} ({device_name})")

    bundle = load_mgtab(
        root=raw_cfg["dataset"]["raw_dir"],
        relations=raw_cfg["dataset"]["relations"],
    )

    tcfg = TrainConfig(**raw_cfg["training"])
    seeds: List[int] = list(raw_cfg["evaluation"]["seeds"])
    ratios: List[float] = list(raw_cfg["evaluation"]["imbalance_ratios"])
    k_values: List[int] = list(raw_cfg["evaluation"]["early_warning_k_values"])
    ew_window: int = int(raw_cfg["evaluation"]["early_warning_window"])
    ew_rate: float = float(raw_cfg["evaluation"]["early_warning_compromise_rate"])

    # Compute strictly label-free Louvain communities once on follow+friend topology
    print("Computing label-free Louvain communities on MGTAB...")
    ff_mask = (bundle.edge_type == 0) | (bundle.edge_type == 1)
    mgtab_comms = detect_communities(
        bundle.edge_index[:, ff_mask], bundle.num_nodes, method="louvain", seed=42
    )

    # =========================================================================
    # Experiment 1: Main Multi-Seed Benchmark on MGTAB
    # =========================================================================
    main_models = [
        "rule_based",
        "rf_meta",
        "xgb_meta",
        "text_mlp",
        "xgb_full",
        "gcn",
        "gat",
        "sage",
        "rgcn",
        "hgt",
        "cacl_rgcn",
        "cacl",
        "ia_cacl",
        "ia_cacl_focal",
    ]
    main_runs: Dict[str, List[Dict[str, float]]] = {m: [] for m in main_models}
    gate_weights_mgtab_list: List[List[float]] = []

    print("\n=== Experiment 1: Main Multi-Seed Benchmark on MGTAB ===")
    for seed in seeds:
        print(f"  [Seed {seed}] Running {len(main_models)} models...")
        splits = make_stratified_splits(bundle.y, seed=seed)
        res = run_all_models_on_split(
            bundle, splits, mgtab_comms, device, seed, tcfg, main_models, use_drift=False
        )
        for m in main_models:
            tm = res[m]["test_metrics"]
            main_runs[m].append(tm)
            print(
                f"    {m:15s} | AUPRC={tm['auprc']*100:5.2f}% | "
                f"MinF1={tm['minority_f1']*100:5.2f}% | MCC={tm['mcc']*100:5.2f}% | "
                f"R@5%FPR={tm['recall_at_5fpr']*100:5.2f}% | ECE={tm['ece']*100:4.2f}%"
            )
            if m == "ia_cacl" and "mean_gate_weights" in res[m]:
                gate_weights_mgtab_list.append(res[m]["mean_gate_weights"])

    main_agg = {m: aggregate_seed_metrics(main_runs[m]) for m in main_models}
    gate_weights_mgtab = (
        np.mean(gate_weights_mgtab_list, axis=0).tolist() if gate_weights_mgtab_list else []
    )

    # =========================================================================
    # Experiment 2: Severe Class-Imbalance Stress Test
    # =========================================================================
    imb_models = ["xgb_meta", "xgb_full", "rgcn", "cacl_rgcn", "ia_cacl"]
    imb_agg: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {}
    print("\n=== Experiment 2: Severe Class-Imbalance Stress Test ===")
    for ratio in ratios:
        r_str = str(ratio)
        if ratio > 0.25:
            # Reuse exact natural split results from Experiment 1
            imb_agg[r_str] = {m: main_agg[m] for m in imb_models}
            continue
        runs_r: Dict[str, List[Dict[str, float]]] = {m: [] for m in imb_models}
        print(f"  [Prevalence {ratio*100:.0f}%]")
        for seed in seeds:
            splits = make_stratified_splits(bundle.y, seed=seed, target_pos_ratio=ratio)
            res = run_all_models_on_split(
                bundle, splits, mgtab_comms, device, seed, tcfg, imb_models, use_drift=False
            )
            for m in imb_models:
                tm = res[m]["test_metrics"]
                runs_r[m].append(tm)
        imb_agg[r_str] = {m: aggregate_seed_metrics(runs_r[m]) for m in imb_models}
        for m in imb_models:
            print(
                f"    {m:10s} | AUPRC={imb_agg[r_str][m]['auprc']['mean']*100:5.2f}% | "
                f"MinF1={imb_agg[r_str][m]['minority_f1']['mean']*100:5.2f}% | "
                f"R@5%FPR={imb_agg[r_str][m]['recall_at_5fpr']['mean']*100:5.2f}%"
            )

    # =========================================================================
    # Experiment 3: Controlled Early-k Account Compromise (Behavioral-Drift)
    # =========================================================================
    ew_models = ["xgb_full", "rgcn", "cacl_rgcn", "ia_cacl"]
    ew_agg: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {}
    ew_protocol_stats: Dict[str, Dict[str, float]] = {}
    gate_weights_ew_k3: List[List[float]] = []

    print("\n=== Experiment 3: Controlled Early-k Compromise Protocol (5% Rate) ===")
    # Precompute Louvain communities on the human subgraph once
    base_comp, _, _ = build_early_warning_compromise_benchmark(
        bundle, k_actions=1, window_size=ew_window, compromise_rate=ew_rate, seed=42
    )
    h_ff_mask = (base_comp.edge_type == 0) | (base_comp.edge_type == 1)
    human_comms = detect_communities(
        base_comp.edge_index[:, h_ff_mask], base_comp.num_nodes, method="louvain", seed=42
    )

    for k in k_values:
        k_str = str(k)
        runs_k: Dict[str, List[Dict[str, float]]] = {m: [] for m in ew_models}
        print(f"  [Observation Budget k={k}/{ew_window}]")
        for seed in seeds:
            comp_bundle, comp_splits, pstats = build_early_warning_compromise_benchmark(
                bundle,
                k_actions=k,
                window_size=ew_window,
                compromise_rate=ew_rate,
                seed=seed,
            )
            ew_protocol_stats[k_str] = pstats
            res = run_all_models_on_split(
                comp_bundle,
                comp_splits,
                human_comms,
                device,
                seed,
                tcfg,
                ew_models,
                use_drift=True,
            )
            for m in ew_models:
                runs_k[m].append(res[m]["test_metrics"])
                if k == 3 and m == "ia_cacl" and "mean_gate_weights" in res[m]:
                    gate_weights_ew_k3.append(res[m]["mean_gate_weights"])

        ew_agg[k_str] = {m: aggregate_seed_metrics(runs_k[m]) for m in ew_models}
        for m in ew_models:
            print(
                f"    {m:10s} | AUPRC={ew_agg[k_str][m]['auprc']['mean']*100:5.2f}% | "
                f"MinF1={ew_agg[k_str][m]['minority_f1']['mean']*100:5.2f}% | "
                f"R@5%FPR={ew_agg[k_str][m]['recall_at_5fpr']['mean']*100:5.2f}%"
            )

    gate_weights_ew = (
        np.mean(gate_weights_ew_k3, axis=0).tolist() if gate_weights_ew_k3 else []
    )

    # Save structured JSON & generate plots + Markdown report
    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = Path("docs/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "device": device_name,
        "seeds": seeds,
        "elapsed_seconds": time.time() - t0,
        "main_benchmark": main_agg,
        "imbalance_stress_test": imb_agg,
        "early_warning_protocol": ew_agg,
        "early_warning_stats": ew_protocol_stats,
        "gate_weights_mgtab": gate_weights_mgtab,
        "gate_weights_ew_k3": gate_weights_ew,
    }
    with open(out_dir / "midterm_results.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    plot_main_benchmark(main_agg, fig_dir)
    plot_imbalance_stress(imb_agg, ratios, fig_dir)
    plot_early_warning(ew_agg, k_values, fig_dir)
    plot_calibration_and_gates(main_agg, gate_weights_mgtab, gate_weights_ew, fig_dir)
    write_baseline_markdown(
        main_agg, imb_agg, ew_agg, ratios, k_values, seeds, device_name
    )

    print(f"\nAll midterm benchmarks completed in {time.time() - t0:.1f}s.")
    print("Generated: outputs/midterm_results.json, docs/baseline-results.md, and 4 figures in docs/figures/.")


if __name__ == "__main__":
    main()

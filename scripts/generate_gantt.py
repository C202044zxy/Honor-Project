#!/usr/bin/env python3
"""Generate a clean visual Project Plan Gantt Chart (PNG + PDF) aligned with SMART goals."""

from __future__ import annotations

from pathlib import Path
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    out_dir = Path("docs")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 24-week Honours Project schedule aligned with docs/roadmap.md & SMART goals
    # Format: (Task Label, Phase, Start Week, Duration, Status, Dependency Index or None)
    tasks = [
        # Phase 1
        ("P1.1 Literature Review (TwiBot-22, CACL, ATO)", "Phase 1: Scoping", 1, 3, "Completed", None),
        ("P1.2 Scope Lock & Reproducible Env Setup", "Phase 1: Scoping", 2, 2, "Completed", 0),
        # Phase 2
        ("P2.1 MGTAB Ingestion & HeteroData Pipeline", "Phase 2: Data & EDA", 4, 2, "Completed", 1),
        ("P2.2 EDA, Homophily & Camouflage Analysis", "Phase 2: Data & EDA", 5, 2, "Completed", 2),
        ("P2.3 Leak-Free Splits & Early-k Protocol", "Phase 2: Data & EDA", 6, 2, "Completed", 2),
        # Phase 3
        ("P3.1 Unified Imbalance & Risk-Control Harness", "Phase 3: Baselines", 7, 2, "Completed", 4),
        ("P3.2 Tier 1-3 Baselines (XGB/GNN/HGT/CACL)", "Phase 3: Baselines", 8, 3, "Completed", 5),
        ("P3.3 Prototype v0.1 (IA-CACL) & Midterm Report", "Phase 3: Baselines", 10, 2, "In Progress", 6),
        # Phase 4
        ("P4.1 Full Temporal Drift & Multi-Source Fusion", "Phase 4: Core Model", 12, 3, "Planned", 7),
        ("P4.2 Imbalance Objective & Hard-Mining Tuning", "Phase 4: Core Model", 14, 2, "Planned", 8),
        ("P4.3 TwiBot-22 Subgraph / Mini-Batch Scaling", "Phase 4: Core Model", 15, 2, "Planned", 9),
        # Phase 5
        ("P5.1 Modality, Loss & Architecture Ablations", "Phase 5: Evaluation", 17, 2, "Planned", 10),
        ("P5.2 Stress Tests, Error Analysis & UMAP", "Phase 5: Evaluation", 18, 2, "Planned", 11),
        ("P5.3 Calibrated Risk-Tier Policy Mapping", "Phase 5: Evaluation", 19, 2, "Planned", 12),
        # Phase 6
        ("P6.1 Honours Dissertation Drafting (Ch. 1-6)", "Phase 6: Thesis", 20, 3, "Planned", 13),
        ("P6.2 Code Polish, Revision & Final Defence", "Phase 6: Thesis", 22, 3, "Planned", 14),
    ]

    # Milestones aligned explicitly with SMART Goals (M1..M6)
    # Format: (Week, Row Index, Label)
    milestones = [
        (3.8, 1, "M1 (SG1): Lit Review & Env Done"),
        (7.8, 4, "M2 (SG2): Verified Data & Early-k Pipeline"),
        (11.8, 7, "M3 (SG3): Interim Report & Baselines"),
        (16.8, 10, "M4 (SG4): Full IA-CACL & TwiBot-22"),
        (20.8, 13, "M5 (SG5): Ablations & Stress Tests Done"),
        (24.5, 15, "M6 (SG6): Final Thesis & Defence"),
    ]

    phase_colors = {
        "Phase 1: Scoping": "#4c78a8",
        "Phase 2: Data & EDA": "#2f9e44",
        "Phase 3: Baselines": "#e67700",
        "Phase 4: Core Model": "#7950f2",
        "Phase 5: Evaluation": "#d6336c",
        "Phase 6: Thesis": "#0b7285",
    }

    fig, ax = plt.subplots(figsize=(15.5, 8.6))
    y_positions = np.arange(len(tasks))

    # Draw subtle alternating row shading
    for i in range(len(tasks)):
        if i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5, color="#f8f9fa", zorder=0)

    # Draw bars
    for i, (label, phase, start, dur, status, dep) in enumerate(tasks):
        color = phase_colors[phase]
        alpha = 0.92 if status == "Completed" else (0.78 if status == "In Progress" else 0.52)
        hatch = None if status == "Completed" else ("//" if status == "In Progress" else None)
        edge = "#1a202c" if status != "Planned" else color
        ax.barh(
            i,
            dur,
            left=start,
            height=0.58,
            color=color,
            alpha=alpha,
            edgecolor=edge,
            linewidth=1.1,
            hatch=hatch,
            zorder=3,
        )
        # Status tag inside/right of bar
        tag = "Done" if status == "Completed" else ("Active" if status == "In Progress" else f"W{start}–W{start+dur-1}")
        ax.text(
            start + dur + 0.18,
            i,
            tag,
            va="center",
            ha="left",
            fontsize=8.2,
            color="#2d3748",
            fontweight="bold" if status != "Planned" else "normal",
            zorder=5,
        )

        # Draw dependency arrow from predecessor end to task start
        if dep is not None:
            p_start, p_dur = tasks[dep][2], tasks[dep][3]
            x_prev = p_start + p_dur
            ax.annotate(
                "",
                xy=(start, i),
                xytext=(x_prev, dep),
                arrowprops=dict(
                    arrowstyle="-|>,head_width=0.18,head_length=0.32",
                    color="#718096",
                    lw=0.9,
                    connectionstyle="angle,angleA=0,angleB=90,rad=0",
                    alpha=0.75,
                ),
                zorder=2,
            )

    # Draw milestone diamonds
    for wk, row, mlabel in milestones:
        ax.scatter(
            [wk],
            [row],
            marker="D",
            s=75,
            color="#c92a2a",
            edgecolor="white",
            linewidth=1.0,
            zorder=6,
        )
        x_text = wk + 0.35 if wk < 18 else wk - 0.35
        ha = "left" if wk < 18 else "right"
        y_off = -0.34 if wk < 18 else 0.44
        va = "bottom" if wk < 18 else "top"
        ax.text(
            x_text,
            row + y_off,
            mlabel,
            fontsize=7.8,
            fontweight="bold",
            color="#a61e4d",
            ha=ha,
            va=va,
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=1.0),
            zorder=7,
        )

    # Midterm vertical checkpoint line
    ax.axvline(11.5, color="#c92a2a", linestyle="--", linewidth=1.8, zorder=4)
    ax.text(
        11.65,
        -0.85,
        "Midterm Checkpoint (Week 11–12)",
        color="#c92a2a",
        fontsize=9.5,
        fontweight="bold",
        va="bottom",
    )

    ax.set_yticks(y_positions)
    ax.set_yticklabels([t[0] for t in tasks], fontsize=9.2)
    ax.invert_yaxis()
    ax.set_xlim(0.5, 26.2)
    ax.set_xticks(range(1, 26))
    ax.set_xticklabels([f"W{w}" for w in range(1, 26)], fontsize=8.8)
    ax.set_xlabel("Honours Project Timeline (Weeks 1–24)", fontsize=10.5, fontweight="bold")
    ax.set_title(
        "Honours Project Plan (Gantt Chart) — Early Warning of Social Media Account Compromise Risk",
        fontsize=12.5,
        fontweight="bold",
        pad=18,
    )
    ax.grid(axis="x", linestyle=":", alpha=0.6, zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Legend for phases & status
    phase_handles = [
        mpatches.Patch(color=c, label=p) for p, c in phase_colors.items()
    ]
    status_handles = [
        mpatches.Patch(facecolor="#4a5568", edgecolor="#1a202c", alpha=0.92, label="Completed"),
        mpatches.Patch(facecolor="#4a5568", edgecolor="#1a202c", alpha=0.78, hatch="//", label="In Progress"),
        mpatches.Patch(facecolor="#4a5568", edgecolor="#4a5568", alpha=0.52, label="Planned"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#c92a2a", markersize=8, label="SMART Goal Milestone"),
    ]
    leg1 = ax.legend(
        handles=phase_handles,
        loc="lower left",
        bbox_to_anchor=(0.0, -0.17),
        ncol=6,
        frameon=False,
        fontsize=8.5,
    )
    ax.add_artist(leg1)
    ax.legend(
        handles=status_handles,
        loc="lower left",
        bbox_to_anchor=(0.0, -0.23),
        ncol=4,
        frameon=False,
        fontsize=8.5,
    )

    plt.tight_layout()
    fig.savefig(out_dir / "project-plan-gantt.png", dpi=240, bbox_inches="tight")
    fig.savefig(out_dir / "project-plan-gantt.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Generated docs/project-plan-gantt.png and docs/project-plan-gantt.pdf")


if __name__ == "__main__":
    main()

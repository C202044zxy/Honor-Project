"""Unified imbalance-aware and risk-control evaluation harness."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def recall_at_fpr(y_true: np.ndarray, y_prob: np.ndarray, max_fpr: float) -> float:
    """Compute maximum recall achievable with false positive rate <= max_fpr."""
    if len(np.unique(y_true)) < 2:
        return 0.0
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    valid = np.where(fpr <= max_fpr)[0]
    if len(valid) == 0:
        return 0.0
    return float(np.max(tpr[valid]))


def expected_calibration_error(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15
) -> float:
    """Compute Expected Calibration Error (ECE) for binary risk probabilities."""
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        count = int(np.sum(mask))
        if count > 0:
            avg_conf = float(np.mean(y_prob[mask]))
            avg_acc = float(np.mean(y_true[mask]))
            ece += (count / n) * abs(avg_acc - avg_conf)
    return float(ece)


def find_optimal_threshold(
    y_val: np.ndarray, y_val_prob: np.ndarray, metric: str = "f1"
) -> float:
    """Select decision threshold strictly on validation probabilities."""
    thresholds = np.linspace(0.05, 0.95, 91)
    best_thr = 0.5
    best_score = -1.0
    for thr in thresholds:
        preds = (y_val_prob >= thr).astype(int)
        if metric == "f1":
            score = f1_score(y_val, preds, pos_label=1, zero_division=0)
        elif metric == "mcc":
            score = matthews_corrcoef(y_val, preds)
        elif metric == "macro_f1":
            score = f1_score(y_val, preds, average="macro", zero_division=0)
        else:
            raise ValueError(f"Unsupported threshold metric: {metric}")
        if score > best_score:
            best_score = score
            best_thr = float(thr)
    return best_thr


def calibrate_temperature(
    val_logits: torch.Tensor,
    val_labels: torch.Tensor,
    max_iter: int = 50,
    fit_bias: bool = True,
) -> Tuple[float, float]:
    """Fit post-hoc temperature (+ optional binary logit bias) on validation logits.

    Minimizes negative log-likelihood strictly on `val_logits`. Including a
    scalar bias shift on the positive logit corrects prior shifts introduced by
    imbalance-aware losses (e.g., Logit Adjustment / Focal Loss) without
    changing ranking order (AUPRC, AUROC, Recall@FPR remain invariant).
    """
    val_logits = val_logits.detach().float().cpu()
    val_labels = val_labels.detach().long().cpu()
    log_temp = nn.Parameter(torch.zeros(1))
    pos_bias = nn.Parameter(torch.zeros(1))
    params = [log_temp, pos_bias] if fit_bias else [log_temp]
    optimizer = torch.optim.LBFGS(params, lr=0.1, max_iter=max_iter)

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(min=0.05, max=20.0)
        scaled = val_logits / temp
        if fit_bias:
            shift = torch.cat([torch.zeros_like(pos_bias), pos_bias], dim=0).unsqueeze(0)
            scaled = scaled + shift
        loss = F.cross_entropy(scaled, val_labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    temp_val = float(torch.exp(log_temp).clamp(min=0.05, max=20.0).item())
    bias_val = float(pos_bias.item()) if fit_bias else 0.0
    return temp_val, bias_val


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute full suite of imbalance-sensitive and risk-control metrics."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob >= threshold).astype(np.int64)

    has_both = len(np.unique(y_true)) == 2
    auprc = float(average_precision_score(y_true, y_prob)) if has_both else 0.0
    auroc = float(roc_auc_score(y_true, y_prob)) if has_both else 0.0

    return {
        "auprc": auprc,
        "auroc": auroc,
        "minority_f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "minority_precision": float(
            precision_score(y_true, y_pred, pos_label=1, zero_division=0)
        ),
        "minority_recall": float(
            recall_score(y_true, y_pred, pos_label=1, zero_division=0)
        ),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)) if has_both else 0.0,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "recall_at_1fpr": recall_at_fpr(y_true, y_prob, 0.01),
        "recall_at_5fpr": recall_at_fpr(y_true, y_prob, 0.05),
        "ece": expected_calibration_error(y_true, y_prob),
        "threshold": float(threshold),
    }


def evaluate_predictions(
    val_true: np.ndarray,
    val_prob: np.ndarray,
    test_true: np.ndarray,
    test_prob: np.ndarray,
    tune_threshold: bool = True,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Tune threshold on validation set and evaluate both val and test splits."""
    thr = find_optimal_threshold(val_true, val_prob, metric="f1") if tune_threshold else 0.5
    val_metrics = compute_metrics(val_true, val_prob, threshold=thr)
    test_metrics = compute_metrics(test_true, test_prob, threshold=thr)
    return val_metrics, test_metrics

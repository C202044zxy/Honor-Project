"""Tier-1 baselines: rule-based heuristic, tabular ML (RF/XGBoost), and text-only MLP."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from src.evaluation.metrics import compute_metrics, evaluate_predictions


def run_rule_based_baseline(
    meta_num: torch.Tensor,
    meta_cat: torch.Tensor,
    y: torch.Tensor,
    train_mask: torch.Tensor,
    val_mask: torch.Tensor,
    test_mask: torch.Tensor,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Simple unsupervised/heuristic z-score anomaly rule on profile metadata.

    Mimics traditional rule-based risk engines that flag extreme profile deviations
    using mean/std thresholds calibrated on benign training accounts.
    """
    x_meta = torch.cat([meta_num, meta_cat], dim=1).cpu().numpy()
    y_np = y.cpu().numpy()
    tr = train_mask.cpu().numpy()
    va = val_mask.cpu().numpy()
    te = test_mask.cpu().numpy()

    # Estimate benign profile norms strictly from training benign accounts
    benign_tr = tr & (y_np == 0)
    mu = x_meta[benign_tr].mean(axis=0, keepdims=True)
    sd = x_meta[benign_tr].std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)

    # Heuristic risk score = sigmoid of mean clipped absolute z-deviation
    z_abs = np.clip(np.abs((x_meta - mu) / sd), 0.0, 10.0)
    raw_score = z_abs.mean(axis=1)
    # Rescale smoothly to [0, 1] using train quantiles
    q_med = np.median(raw_score[tr])
    q_iqr = max(np.percentile(raw_score[tr], 75) - np.percentile(raw_score[tr], 25), 1e-4)
    probs = 1.0 / (1.0 + np.exp(-(raw_score - q_med) / q_iqr))

    return evaluate_predictions(y_np[va], probs[va], y_np[te], probs[te], tune_threshold=True)


def run_tabular_ml_baseline(
    model_type: str,
    features: torch.Tensor,
    y: torch.Tensor,
    train_mask: torch.Tensor,
    val_mask: torch.Tensor,
    test_mask: torch.Tensor,
    seed: int = 42,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Train and evaluate Random Forest or XGBoost on tabular/multi-modal features."""
    x_np = features.detach().cpu().numpy()
    y_np = y.detach().cpu().numpy()
    tr = train_mask.cpu().numpy()
    va = val_mask.cpu().numpy()
    te = test_mask.cpu().numpy()

    n_pos = max(int((y_np[tr] == 1).sum()), 1)
    n_neg = max(int((y_np[tr] == 0).sum()), 1)
    scale_pos_weight = n_neg / n_pos

    if model_type == "rf":
        clf = RandomForestClassifier(
            n_estimators=200,
            max_depth=16,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        )
        clf.fit(x_np[tr], y_np[tr])
    elif model_type == "xgboost":
        clf = XGBClassifier(
            n_estimators=250,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            early_stopping_rounds=25,
            tree_method="hist",
            n_jobs=-1,
            random_state=seed,
        )
        clf.fit(
            x_np[tr],
            y_np[tr],
            eval_set=[(x_np[va], y_np[va])],
            verbose=False,
        )
    else:
        raise ValueError(f"Unsupported tabular model: {model_type}")

    val_prob = clf.predict_proba(x_np[va])[:, 1]
    test_prob = clf.predict_proba(x_np[te])[:, 1]
    return evaluate_predictions(y_np[va], val_prob, y_np[te], test_prob, tune_threshold=True)


class TextOnlyMLP(nn.Module):
    """Single-source content classifier operating strictly on tweet embeddings."""

    def __init__(self, text_dim: int = 768, hidden_dim: int = 128, dropout: float = 0.3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(hidden_dim // 2, 2)

    def forward(self, text_emb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.net(text_emb)
        logits = self.classifier(h)
        return logits, h


def train_text_mlp_baseline(
    text_emb: torch.Tensor,
    y: torch.Tensor,
    train_mask: torch.Tensor,
    val_mask: torch.Tensor,
    test_mask: torch.Tensor,
    device: torch.device,
    epochs: int = 120,
    lr: float = 1e-3,
    weight_decay: float = 5e-4,
    hidden_dim: int = 128,
    dropout: float = 0.3,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Train TextOnlyMLP with early stopping on validation AUPRC."""
    model = TextOnlyMLP(text_dim=text_emb.size(1), hidden_dim=hidden_dim, dropout=dropout).to(device)
    x = text_emb.to(device)
    labels = y.to(device)
    tr = train_mask.to(device)
    va = val_mask.to(device)
    te = test_mask.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_auprc = -1.0
    best_state = None
    patience = 20
    bad_epochs = 0

    y_val_np = y[val_mask].cpu().numpy()
    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        logits, _ = model(x)
        loss = F.cross_entropy(logits[tr], labels[tr])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits, _ = model(x)
            val_prob = F.softmax(val_logits[va], dim=-1)[:, 1].cpu().numpy()
            val_auprc = compute_metrics(y_val_np, val_prob)["auprc"]

        if val_auprc > best_auprc + 1e-4:
            best_auprc = val_auprc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits, _ = model(x)
        probs = F.softmax(logits, dim=-1)[:, 1].cpu().numpy()

    return evaluate_predictions(
        y[val_mask].cpu().numpy(),
        probs[val_mask.cpu().numpy()],
        y[test_mask].cpu().numpy(),
        probs[test_mask.cpu().numpy()],
        tune_threshold=True,
    )

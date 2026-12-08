"""Unified PyTorch / PyG training & evaluation routines for graph models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data, HeteroData

from src.data.mgtab import MultiSourceGraphBundle, standardize_features_train_only
from src.data.splits import SplitMasks
from src.evaluation.metrics import (
    calibrate_temperature,
    compute_metrics,
    evaluate_predictions,
)
from src.losses.imbalance import (
    CommunityAwareContrastiveLoss,
    FocalLoss,
    LogitAdjustedLoss,
)
from src.models.gnn_baselines import (
    HomogeneousGNN,
    MultiRelationalHGT,
    MultiRelationalRGCN,
)
from src.models.proposed import IACACLModel
from src.utils.seed import seed_everything


@dataclass
class TrainConfig:
    """Hyperparameters shared across graph baselines and prototype runs."""

    hidden_dim: int = 128
    dropout: float = 0.3
    lr: float = 2e-3
    weight_decay: float = 5e-4
    epochs: int = 160
    patience: int = 25
    cl_weight: float = 0.25
    cl_temperature: float = 0.2
    focal_gamma: float = 2.0
    logit_adj_tau: float = 0.8
    calibrate: bool = True


def prepare_standardized_bundle(
    bundle: MultiSourceGraphBundle,
    train_mask: torch.Tensor,
) -> MultiSourceGraphBundle:
    """Return a copy of the bundle with train-only z-scored features (zero leakage)."""
    meta_num_norm, _, _ = standardize_features_train_only(bundle.meta_num, train_mask)
    text_norm, _, _ = standardize_features_train_only(bundle.text_emb, train_mask)
    drift_norm = None
    if bundle.drift_features is not None:
        drift_norm, _, _ = standardize_features_train_only(bundle.drift_features, train_mask)
    x_norm = torch.cat([meta_num_norm, bundle.meta_cat, text_norm], dim=1)
    return MultiSourceGraphBundle(
        name=bundle.name,
        num_nodes=bundle.num_nodes,
        x_raw=x_norm,
        meta_num=meta_num_norm,
        meta_cat=bundle.meta_cat,
        text_emb=text_norm,
        y=bundle.y,
        edge_index=bundle.edge_index,
        edge_type=bundle.edge_type,
        edge_weight=bundle.edge_weight,
        relation_names=bundle.relation_names,
        stance_y=bundle.stance_y,
        drift_features=drift_norm,
    )


def _compute_class_priors(y_train: torch.Tensor) -> torch.Tensor:
    counts = torch.bincount(y_train.long(), minlength=2).float().clamp(min=1.0)
    return counts / counts.sum()


def train_and_evaluate_gnn(
    model_name: str,
    bundle: MultiSourceGraphBundle,
    splits: SplitMasks,
    communities: Optional[torch.Tensor],
    device: torch.device,
    seed: int = 42,
    cfg: Optional[TrainConfig] = None,
    use_drift: bool = False,
) -> Dict[str, object]:
    """Train and evaluate a PyG baseline or proposed model with validation AUPRC early stopping.

    Supported `model_name`:
      - Homogeneous: 'gcn', 'gat', 'sage'
      - Heterogeneous: 'rgcn', 'hgt'
      - Contrastive SOTA reference: 'cacl' (HGT + Community-Aware Contrastive Loss)
      - Proposed Midterm Prototype v0.1:
          'ia_cacl' (Adaptive Cross-Modal HGT + Logit-Adjusted Focal + Imbalance-Aware CACL)
          'ia_cacl_focal' (variant with Focal classification loss)
    """
    seed_everything(seed)
    cfg = cfg or TrainConfig()
    std_bundle = prepare_standardized_bundle(bundle, splits.train_mask)

    name = model_name.lower()
    is_hetero = name in {"hgt", "cacl"}

    if is_hetero:
        graph_obj = std_bundle.to_hetero_data(
            splits.train_mask, splits.val_mask, splits.test_mask
        ).to(device)
        y_all = graph_obj["user"].y
        tr_mask = graph_obj["user"].train_mask
        va_mask = graph_obj["user"].val_mask
        te_mask = graph_obj["user"].test_mask
    else:
        graph_obj = std_bundle.to_pyg_data(
            splits.train_mask, splits.val_mask, splits.test_mask
        ).to(device)
        y_all = graph_obj.y
        tr_mask = graph_obj.train_mask
        va_mask = graph_obj.val_mask
        te_mask = graph_obj.test_mask

    num_meta_dim = std_bundle.meta_num.size(1)
    cat_meta_dim = std_bundle.meta_cat.size(1)
    text_dim = std_bundle.text_emb.size(1)
    num_relations = len(std_bundle.relation_names)

    if name in {"gcn", "gat", "sage"}:
        model: nn.Module = HomogeneousGNN(
            backbone=name,
            in_dim=std_bundle.x_raw.size(1),
            hidden_dim=cfg.hidden_dim,
            dropout=cfg.dropout,
        ).to(device)
    elif name in {"rgcn", "cacl_rgcn"}:
        model = MultiRelationalRGCN(
            num_meta_dim=num_meta_dim,
            cat_meta_dim=cat_meta_dim,
            text_dim=text_dim,
            num_relations=num_relations,
            hidden_dim=cfg.hidden_dim,
            dropout=cfg.dropout,
        ).to(device)
    elif name in {"hgt", "cacl"}:
        model = MultiRelationalHGT(
            num_meta_dim=num_meta_dim,
            cat_meta_dim=cat_meta_dim,
            text_dim=text_dim,
            metadata=graph_obj.metadata(),
            hidden_dim=cfg.hidden_dim,
            dropout=cfg.dropout,
        ).to(device)
    elif name in {"ia_cacl", "ia_cacl_focal"}:
        drift_dim = (
            std_bundle.drift_features.size(1)
            if (use_drift and std_bundle.drift_features is not None)
            else None
        )
        model = IACACLModel(
            num_meta_dim=num_meta_dim,
            cat_meta_dim=cat_meta_dim,
            text_dim=text_dim,
            num_relations=num_relations,
            drift_dim=drift_dim,
            hidden_dim=cfg.hidden_dim,
            dropout=cfg.dropout,
        ).to(device)
    else:
        raise ValueError(f"Unknown model name: {model_name}")

    # Configure classification & contrastive objectives
    priors = _compute_class_priors(y_all[tr_mask]).to(device)
    if name == "ia_cacl":
        cls_criterion: nn.Module = LogitAdjustedLoss(priors, tau=cfg.logit_adj_tau)
    elif name == "ia_cacl_focal":
        inv_alpha = (1.0 / priors.clamp(min=1e-3))
        inv_alpha = inv_alpha / inv_alpha.sum() * 2.0
        cls_criterion = FocalLoss(gamma=cfg.focal_gamma, alpha=inv_alpha)
    else:
        cls_criterion = nn.CrossEntropyLoss()

    use_cl = name in {"cacl", "cacl_rgcn", "ia_cacl", "ia_cacl_focal"}
    cl_criterion = (
        CommunityAwareContrastiveLoss(
            temperature=cfg.cl_temperature,
            imbalance_aware=(name in {"ia_cacl", "ia_cacl_focal"}),
        )
        if use_cl
        else None
    )
    comm_dev = communities.to(device) if communities is not None else None

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.epochs, eta_min=1e-5
    )

    best_val_auprc = -1.0
    best_state = None
    bad_epochs = 0
    y_val_np = y_all[va_mask].detach().cpu().numpy()

    def _forward(g: Data | HeteroData):
        out = model(g)
        if len(out) == 2:
            logits, emb = out
            return logits, emb, emb, None
        if len(out) == 3:
            logits, emb, proj = out
            return logits, emb, proj, None
        return out

    for _ in range(cfg.epochs):
        model.train()
        optimizer.zero_grad()
        logits, _, proj, _ = _forward(graph_obj)
        loss = cls_criterion(logits[tr_mask], y_all[tr_mask])
        if use_cl and cl_criterion is not None and comm_dev is not None:
            cl_loss = cl_criterion(proj[tr_mask], y_all[tr_mask], comm_dev[tr_mask])
            loss = loss + cfg.cl_weight * cl_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_logits, _, _, _ = _forward(graph_obj)
            val_prob = F.softmax(val_logits[va_mask], dim=-1)[:, 1].cpu().numpy()
            val_auprc = compute_metrics(y_val_np, val_prob)["auprc"]

        if val_auprc > best_val_auprc + 1e-4:
            best_val_auprc = val_auprc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        logits, _, _, gate_weights = _forward(graph_obj)

    val_logits_cpu = logits[va_mask].detach().cpu()
    test_logits_cpu = logits[te_mask].detach().cpu()
    val_labels_cpu = y_all[va_mask].detach().cpu()
    test_labels_cpu = y_all[te_mask].detach().cpu()

    # Raw (uncalibrated) probabilities
    raw_val_prob = F.softmax(val_logits_cpu, dim=-1)[:, 1].numpy()
    raw_test_prob = F.softmax(test_logits_cpu, dim=-1)[:, 1].numpy()
    raw_ece = compute_metrics(test_labels_cpu.numpy(), raw_test_prob)["ece"]

    # Optional post-hoc temperature + bias calibration fitted strictly on validation logits
    temperature, pos_bias = 1.0, 0.0
    if cfg.calibrate:
        temperature, pos_bias = calibrate_temperature(
            val_logits_cpu, val_labels_cpu, fit_bias=True
        )
        shift = torch.tensor([[0.0, pos_bias]], dtype=torch.float32)
        val_prob = F.softmax(val_logits_cpu / temperature + shift, dim=-1)[:, 1].numpy()
        test_prob = F.softmax(test_logits_cpu / temperature + shift, dim=-1)[:, 1].numpy()
    else:
        val_prob = raw_val_prob
        test_prob = raw_test_prob

    val_metrics, test_metrics = evaluate_predictions(
        val_labels_cpu.numpy(),
        val_prob,
        test_labels_cpu.numpy(),
        test_prob,
        tune_threshold=True,
    )
    test_metrics["ece_raw"] = float(raw_ece)
    test_metrics["temperature"] = float(temperature)

    result: Dict[str, object] = {
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "test_probs": test_prob,
        "test_labels": test_labels_cpu.numpy(),
    }
    if gate_weights is not None:
        result["mean_gate_weights"] = gate_weights[te_mask].mean(dim=0).cpu().numpy().tolist()
    return result

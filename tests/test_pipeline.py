"""Unit tests verifying leak-free splits, losses, metrics, and model forward passes."""

from __future__ import annotations

import numpy as np
import torch

from src.data.mgtab import MultiSourceGraphBundle, standardize_features_train_only
from src.data.splits import (
    build_early_warning_compromise_benchmark,
    make_stratified_splits,
)
from src.evaluation.metrics import (
    calibrate_temperature,
    compute_metrics,
    expected_calibration_error,
    recall_at_fpr,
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
from src.utils.community import detect_communities


def _make_dummy_bundle(num_nodes: int = 200, seed: int = 0) -> MultiSourceGraphBundle:
    gen = torch.Generator().manual_seed(seed)
    meta_num = torch.randn((num_nodes, 10), generator=gen)
    meta_cat = torch.randint(0, 2, (num_nodes, 10), generator=gen).float()
    text_emb = torch.randn((num_nodes, 32), generator=gen)
    x_raw = torch.cat([meta_num, meta_cat, text_emb], dim=1)
    y = torch.zeros(num_nodes, dtype=torch.long)
    y[:50] = 1  # 25% positive

    src = torch.randint(0, num_nodes, (600,), generator=gen)
    dst = torch.randint(0, num_nodes, (600,), generator=gen)
    edge_index = torch.stack([src, dst], dim=0)
    edge_type = torch.randint(0, 3, (600,), generator=gen)
    rel_names = {0: "followers", 1: "friends", 2: "mention"}
    return MultiSourceGraphBundle(
        name="Dummy",
        num_nodes=num_nodes,
        x_raw=x_raw,
        meta_num=meta_num,
        meta_cat=meta_cat,
        text_emb=text_emb,
        y=y,
        edge_index=edge_index,
        edge_type=edge_type,
        edge_weight=torch.ones(600),
        relation_names=rel_names,
    )


def test_stratified_splits_are_disjoint_and_imbalance_controlled() -> None:
    bundle = _make_dummy_bundle(400)
    s_std = make_stratified_splits(bundle.y, seed=42)
    assert not (s_std.train_mask & s_std.val_mask).any()
    assert not (s_std.train_mask & s_std.test_mask).any()
    assert not (s_std.val_mask & s_std.test_mask).any()
    assert int((s_std.train_mask | s_std.val_mask | s_std.test_mask).sum()) == 400

    s_imb = make_stratified_splits(bundle.y, seed=42, target_pos_ratio=0.05)
    assert not (s_imb.train_mask & s_imb.val_mask).any()
    assert not (s_imb.train_mask & s_imb.test_mask).any()
    assert not (s_imb.val_mask & s_imb.test_mask).any()
    assert 0.03 <= s_imb.pos_ratio_train <= 0.07
    assert 0.02 <= s_imb.pos_ratio_test <= 0.08


def test_train_only_standardization_has_no_test_leakage() -> None:
    x = torch.randn(100, 8)
    train_mask = torch.zeros(100, dtype=torch.bool)
    train_mask[:60] = True
    x_norm1, mu1, sd1 = standardize_features_train_only(x, train_mask)

    x_perturbed = x.clone()
    x_perturbed[60:] += 1000.0  # Extreme perturbation on val/test nodes
    x_norm2, mu2, sd2 = standardize_features_train_only(x_perturbed, train_mask)

    assert torch.allclose(mu1, mu2)
    assert torch.allclose(sd1, sd2)
    assert torch.allclose(x_norm1[train_mask], x_norm2[train_mask])


def test_early_warning_compromise_benchmark_properties() -> None:
    bundle = _make_dummy_bundle(300)
    comp_k1, splits_k1, stats_k1 = build_early_warning_compromise_benchmark(
        bundle, k_actions=1, window_size=10, compromise_rate=0.05, seed=42
    )
    comp_k10, _, stats_k10 = build_early_warning_compromise_benchmark(
        bundle, k_actions=10, window_size=10, compromise_rate=0.05, seed=42
    )
    assert not (splits_k1.train_mask & splits_k1.test_mask).any()
    assert comp_k1.drift_features is not None
    # Larger observation window k should yield stronger mean cosine drift for compromised users
    assert stats_k10["mean_comp_cos_dist"] > stats_k1["mean_comp_cos_dist"]


def test_losses_and_gradients() -> None:
    logits = torch.randn(32, 2, requires_grad=True)
    emb = torch.randn(32, 16, requires_grad=True)
    labels = torch.tensor([1] * 6 + [0] * 26)
    comms = torch.randint(0, 4, (32,))

    fl = FocalLoss(gamma=2.0)(logits, labels)
    la = LogitAdjustedLoss(torch.tensor([0.85, 0.15]), tau=1.0)(logits, labels)
    cacl = CommunityAwareContrastiveLoss(imbalance_aware=True)(emb, labels, comms)

    total = fl + la + cacl
    assert torch.isfinite(total)
    total.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert emb.grad is not None and torch.isfinite(emb.grad).all()


def test_models_forward_pass_and_calibration() -> None:
    bundle = _make_dummy_bundle(120)
    splits = make_stratified_splits(bundle.y, seed=0)
    comms = detect_communities(bundle.edge_index, bundle.num_nodes, method="louvain", seed=0)
    assert comms.shape == (120,)

    data = bundle.to_pyg_data(splits.train_mask, splits.val_mask, splits.test_mask)
    hdata = bundle.to_hetero_data(splits.train_mask, splits.val_mask, splits.test_mask)

    for bb in ("gcn", "gat", "sage"):
        m = HomogeneousGNN(bb, in_dim=data.x.size(1), hidden_dim=32)
        logits, emb = m(data)
        assert logits.shape == (120, 2) and emb.shape == (120, 32)

    rgcn = MultiRelationalRGCN(10, 10, 32, num_relations=3, hidden_dim=32)
    logits, _, proj = rgcn(data)
    assert logits.shape == (120, 2) and proj.shape == (120, 32)

    hgt = MultiRelationalHGT(10, 10, 32, metadata=hdata.metadata(), hidden_dim=32)
    logits, _, proj = hgt(hdata)
    assert logits.shape == (120, 2) and proj.shape == (120, 32)

    proposed = IACACLModel(10, 10, 32, num_relations=3, hidden_dim=32)
    logits, _, proj, gates = proposed(data)
    assert logits.shape == (120, 2) and gates.shape == (120, 3)
    assert torch.allclose(gates.sum(dim=-1), torch.ones(120), atol=1e-5)

    temp, bias = calibrate_temperature(logits[splits.val_mask], bundle.y[splits.val_mask])
    assert 0.05 <= temp <= 20.0 and np.isfinite(bias)


def test_metrics_sanity() -> None:
    y_true = np.array([0] * 90 + [1] * 10)
    y_prob = np.concatenate([np.linspace(0.01, 0.2, 90), np.linspace(0.8, 0.99, 10)])
    m = compute_metrics(y_true, y_prob, threshold=0.5)
    assert m["auprc"] > 0.99
    assert m["minority_f1"] > 0.99
    assert recall_at_fpr(y_true, y_prob, 0.05) == 1.0
    assert 0.0 <= expected_calibration_error(y_true, y_prob) <= 1.0

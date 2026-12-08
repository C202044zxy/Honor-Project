"""Leak-free stratified splits, severe-imbalance stress tests, and early-k drift protocol."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedShuffleSplit

from src.data.mgtab import MultiSourceGraphBundle


@dataclass
class SplitMasks:
    """Disjoint boolean masks for transductive node evaluation."""

    train_mask: torch.Tensor
    val_mask: torch.Tensor
    test_mask: torch.Tensor
    pos_ratio_train: float
    pos_ratio_val: float
    pos_ratio_test: float


def make_stratified_splits(
    y: torch.Tensor,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    target_pos_ratio: Optional[float] = None,
) -> SplitMasks:
    """Create strictly disjoint stratified train/val/test masks.

    If `target_pos_ratio` is specified (e.g., 0.10, 0.05, 0.01) and lower than
    the natural positive prevalence, positive nodes are subsampled proportionally
    within each split to achieve the target minority ratio while keeping the
    underlying social graph topology intact (subsampled positives remain unlabeled
    background nodes).
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0")

    y_np = y.detach().cpu().numpy().astype(np.int64)
    n = len(y_np)
    indices = np.arange(n)

    sss1 = StratifiedShuffleSplit(
        n_splits=1, test_size=(val_ratio + test_ratio), random_state=seed
    )
    train_idx, temp_idx = next(sss1.split(indices, y_np))

    rel_test = test_ratio / (val_ratio + test_ratio)
    sss2 = StratifiedShuffleSplit(
        n_splits=1, test_size=rel_test, random_state=seed + 1
    )
    val_rel, test_rel = next(sss2.split(temp_idx, y_np[temp_idx]))
    val_idx = temp_idx[val_rel]
    test_idx = temp_idx[test_rel]

    rng = np.random.default_rng(seed + 100)

    def _downsample_positives(split_idx: np.ndarray) -> np.ndarray:
        if target_pos_ratio is None:
            return split_idx
        neg = split_idx[y_np[split_idx] == 0]
        pos = split_idx[y_np[split_idx] == 1]
        natural_ratio = len(pos) / max(len(split_idx), 1)
        if target_pos_ratio >= natural_ratio:
            return split_idx
        # Solve: k / (len(neg) + k) = target_pos_ratio
        desired_pos = int(round(len(neg) * target_pos_ratio / (1.0 - target_pos_ratio)))
        desired_pos = max(1, min(len(pos), desired_pos))
        chosen_pos = rng.choice(pos, size=desired_pos, replace=False)
        return np.sort(np.concatenate([neg, chosen_pos]))

    train_idx = _downsample_positives(train_idx)
    val_idx = _downsample_positives(val_idx)
    test_idx = _downsample_positives(test_idx)

    train_mask = torch.zeros(n, dtype=torch.bool)
    val_mask = torch.zeros(n, dtype=torch.bool)
    test_mask = torch.zeros(n, dtype=torch.bool)
    train_mask[train_idx] = True
    val_mask[val_idx] = True
    test_mask[test_idx] = True

    return SplitMasks(
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        pos_ratio_train=float(y_np[train_idx].mean()),
        pos_ratio_val=float(y_np[val_idx].mean()),
        pos_ratio_test=float(y_np[test_idx].mean()),
    )


def build_early_warning_compromise_benchmark(
    bundle: MultiSourceGraphBundle,
    k_actions: int = 3,
    window_size: int = 10,
    compromise_rate: float = 0.05,
    benign_drift_std: float = 0.12,
    seed: int = 42,
) -> Tuple[MultiSourceGraphBundle, SplitMasks, Dict[str, float]]:
    """Construct a controlled Early-k Account Compromise (Behavioral-Drift) benchmark.

    Grounded in CAUTE / CADET evaluation protocols:
      1. Retains authentic human accounts from MGTAB together with their genuine
         profile metadata and real human social graph topology (extreme structural
         camouflage: hijacked users remain embedded inside legitimate communities).
      2. Marks a small minority (`compromise_rate`, default 5%) of human accounts
         as compromised (account takeover).
      3. Simulates observing only the first `k_actions` post-takeover actions inside
         a recent activity window of size `window_size`:
           - Benign accounts undergo natural topical drift (small Gaussian + peer
             embedding perturbation around their historical profile).
           - Compromised accounts blend `(1 - alpha_k)` historical human embedding
             with `alpha_k = k_actions / window_size` real malicious/bot content
             embeddings sampled from MGTAB's labeled malicious accounts, plus
             a sparse anomalous mention/reply edge perturbation.
      4. Exposes explicit behavioral-drift summary features (`drift_features`):
         [delta_l2_norm, cosine_distance, recent_norm, hist_norm] + drift_delta_pca
         so temporal/drift-aware models can leverage historical-vs-recent comparison
         while static single-snapshot baselines only observe the current state.

    Returns:
        (compromise_bundle, split_masks, protocol_stats)
    """
    rng = np.random.default_rng(seed)
    human_idx = torch.where(bundle.y == 0)[0]
    mal_idx = torch.where(bundle.y == 1)[0]
    num_humans = len(human_idx)

    # Extract induced human subgraph (genuine users in genuine communities)
    old_to_new = torch.full((bundle.num_nodes,), -1, dtype=torch.long)
    old_to_new[human_idx] = torch.arange(num_humans, dtype=torch.long)

    src, dst = bundle.edge_index[0], bundle.edge_index[1]
    keep_edges = (old_to_new[src] >= 0) & (old_to_new[dst] >= 0)
    sub_edge_index = torch.stack(
        [old_to_new[src[keep_edges]], old_to_new[dst[keep_edges]]], dim=0
    )
    sub_edge_type = bundle.edge_type[keep_edges].clone()
    sub_edge_weight = (
        bundle.edge_weight[keep_edges].clone() if bundle.edge_weight is not None else None
    )

    meta_num = bundle.meta_num[human_idx].clone()
    meta_cat = bundle.meta_cat[human_idx].clone()
    hist_text = bundle.text_emb[human_idx].clone()
    mal_text_pool = bundle.text_emb[mal_idx].clone()

    # Sample compromised accounts
    num_comp = max(10, int(round(num_humans * compromise_rate)))
    comp_nodes = rng.choice(num_humans, size=num_comp, replace=False)
    y_comp = torch.zeros(num_humans, dtype=torch.long)
    y_comp[comp_nodes] = 1

    # Simulate benign natural drift for all accounts first
    gen = torch.Generator().manual_seed(seed + 7)
    text_std = hist_text.std(dim=0, keepdim=True).clamp(min=1e-4)
    # Mix a small amount of a random human peer's topic to make benign drift realistic
    peer_idx = torch.randint(0, num_humans, (num_humans,), generator=gen)
    benign_alpha = torch.empty((num_humans, 1)).uniform_(0.05, 0.22, generator=gen)
    noise = torch.randn(hist_text.shape, generator=gen) * (benign_drift_std * text_std)
    recent_text = (1.0 - benign_alpha) * hist_text + benign_alpha * hist_text[peer_idx] + noise

    # Inject post-takeover behavioral drift for compromised accounts proportional to k / W
    alpha_k = float(np.clip(k_actions / float(window_size), 0.05, 1.0))
    donor_idx = rng.integers(0, len(mal_text_pool), size=num_comp)
    donor_emb = mal_text_pool[donor_idx]
    comp_tensor = torch.as_tensor(comp_nodes, dtype=torch.long)
    comp_noise = torch.randn((num_comp, hist_text.shape[1]), generator=gen) * (
        0.06 * text_std
    )
    recent_text[comp_tensor] = (
        (1.0 - alpha_k) * hist_text[comp_tensor] + alpha_k * donor_emb + comp_noise
    )

    # Also add slight post-takeover anomalous interaction edges (e.g., spam mentions/urls)
    # proportional to k_actions (0 extra edges at k=1, up to 3 edges at k=10)
    extra_edges_per_comp = max(0, int(round(3.0 * alpha_k)))
    if extra_edges_per_comp > 0 and 2 in bundle.relation_names:
        extra_src = np.repeat(comp_nodes, extra_edges_per_comp)
        extra_dst = rng.integers(0, num_humans, size=len(extra_src))
        extra_ei = torch.tensor(np.stack([extra_src, extra_dst], axis=0), dtype=torch.long)
        extra_et = torch.full((extra_ei.shape[1],), 2, dtype=torch.long)  # mention relation
        sub_edge_index = torch.cat([sub_edge_index, extra_ei], dim=1)
        sub_edge_type = torch.cat([sub_edge_type, extra_et], dim=0)
        if sub_edge_weight is not None:
            sub_edge_weight = torch.cat(
                [sub_edge_weight, torch.ones(extra_ei.shape[1], dtype=torch.float32)], dim=0
            )

    # Compute explicit behavioral-drift representation: delta = recent - historical
    drift_vec = recent_text - hist_text
    l2_shift = torch.norm(drift_vec, p=2, dim=-1, keepdim=True)
    cos_sim = F.cosine_similarity(recent_text, hist_text, dim=-1).unsqueeze(-1)
    cos_dist = 1.0 - cos_sim
    recent_norm = torch.norm(recent_text, p=2, dim=-1, keepdim=True)
    hist_norm = torch.norm(hist_text, p=2, dim=-1, keepdim=True)
    drift_summary = torch.cat([l2_shift, cos_dist, recent_norm, hist_norm, drift_vec], dim=1)

    # Current snapshot raw feature vector (metadata + recent text)
    x_snapshot = torch.cat([meta_num, meta_cat, recent_text], dim=1)

    comp_bundle = MultiSourceGraphBundle(
        name=f"MGTAB-EarlyCompromise-k{k_actions}",
        num_nodes=num_humans,
        x_raw=x_snapshot,
        meta_num=meta_num,
        meta_cat=meta_cat,
        text_emb=recent_text,
        y=y_comp,
        edge_index=sub_edge_index,
        edge_type=sub_edge_type,
        edge_weight=sub_edge_weight,
        relation_names=dict(bundle.relation_names),
        drift_features=drift_summary,
    )

    splits = make_stratified_splits(y_comp, seed=seed)
    stats = {
        "num_nodes": float(num_humans),
        "num_compromised": float(num_comp),
        "compromise_rate": float(num_comp / num_humans),
        "k_actions": float(k_actions),
        "window_size": float(window_size),
        "alpha_k": float(alpha_k),
        "mean_benign_cos_dist": float(cos_dist[y_comp == 0].mean().item()),
        "mean_comp_cos_dist": float(cos_dist[y_comp == 1].mean().item()),
    }
    return comp_bundle, splits, stats

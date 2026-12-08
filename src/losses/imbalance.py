"""Imbalance-aware and community-contrastive learning objectives."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Multi-class Focal Loss for down-weighting easy majority-class examples."""

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: Optional[torch.Tensor] = None,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.register_buffer("alpha", alpha if alpha is not None else None)
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)
        targets_long = targets.long()
        log_pt = log_probs.gather(1, targets_long.unsqueeze(1)).squeeze(1)
        pt = probs.gather(1, targets_long.unsqueeze(1)).squeeze(1)
        loss = -((1.0 - pt) ** self.gamma) * log_pt
        if self.alpha is not None:
            at = self.alpha.to(logits.device).gather(0, targets_long)
            loss = loss * at
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


class LogitAdjustedLoss(nn.Module):
    """Logit Adjustment loss for long-tailed / class-imbalanced classification.

    Reference: Menon et al., 'Long-Tail Learning via Logit Adjustment', ICLR 2021.
    """

    def __init__(self, class_priors: torch.Tensor, tau: float = 1.0) -> None:
        super().__init__()
        priors = class_priors.float().clamp(min=1e-6)
        priors = priors / priors.sum()
        self.register_buffer("log_priors", torch.log(priors))
        self.tau = tau

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        adjusted_logits = logits + self.tau * self.log_priors.to(logits.device).unsqueeze(0)
        return F.cross_entropy(adjusted_logits, targets.long())


class CommunityAwareContrastiveLoss(nn.Module):
    """Community-aware supervised contrastive loss with hard-sample emphasis.

    Inspired by CACL (Chen et al., ACL 2024 Findings), explicitly emphasizes:
      - Hard positives: same-class accounts residing in *different* communities.
      - Hard negatives: different-class accounts residing in the *same* community
        (camouflaged bots or hijacked accounts embedded in benign communities).

    Optionally applies minority-class anchor weighting (`imbalance_aware=True`)
    so rare compromised accounts do not collapse under severe class skew.
    """

    def __init__(
        self,
        temperature: float = 0.2,
        hard_pos_weight: float = 2.0,
        hard_neg_weight: float = 2.5,
        imbalance_aware: bool = False,
        max_anchors: int = 512,
    ) -> None:
        super().__init__()
        self.temperature = temperature
        self.hard_pos_weight = hard_pos_weight
        self.hard_neg_weight = hard_neg_weight
        self.imbalance_aware = imbalance_aware
        self.max_anchors = max_anchors

    def forward(
        self,
        embeddings: torch.Tensor,
        labels: torch.Tensor,
        communities: torch.Tensor,
    ) -> torch.Tensor:
        """Compute community-aware supervised contrastive loss over labeled nodes."""
        n = embeddings.size(0)
        if n < 4:
            return embeddings.new_tensor(0.0)

        # Stratified subsampling of anchors when training set is large to keep O(B^2) fast
        if n > self.max_anchors:
            pos_idx = torch.where(labels == 1)[0]
            neg_idx = torch.where(labels == 0)[0]
            if len(pos_idx) > 0 and len(neg_idx) > 0:
                n_pos = min(len(pos_idx), self.max_anchors // 2)
                n_neg = min(len(neg_idx), self.max_anchors - n_pos)
                sel_pos = pos_idx[torch.randperm(len(pos_idx), device=embeddings.device)[:n_pos]]
                sel_neg = neg_idx[torch.randperm(len(neg_idx), device=embeddings.device)[:n_neg]]
                idx = torch.cat([sel_pos, sel_neg], dim=0)
            else:
                idx = torch.randperm(n, device=embeddings.device)[: self.max_anchors]
            embeddings = embeddings[idx]
            labels = labels[idx]
            communities = communities[idx]
            n = embeddings.size(0)

        z = F.normalize(embeddings, p=2, dim=-1)
        sim = torch.matmul(z, z.t()) / self.temperature
        eye = torch.eye(n, dtype=torch.bool, device=embeddings.device)

        same_label = labels.unsqueeze(1) == labels.unsqueeze(0)
        same_comm = communities.unsqueeze(1) == communities.unsqueeze(0)

        pos_mask = same_label & (~eye)
        neg_mask = ~same_label

        # Hard positives: same class, different community
        hard_pos = pos_mask & (~same_comm)
        # Hard negatives: different class, same community
        hard_neg = neg_mask & same_comm

        # Pair weights in InfoNCE denominator / numerator
        pos_weights = torch.where(
            hard_pos,
            torch.full_like(sim, self.hard_pos_weight),
            torch.where(pos_mask, torch.ones_like(sim), torch.zeros_like(sim)),
        )
        neg_weights = torch.where(
            hard_neg,
            torch.full_like(sim, self.hard_neg_weight),
            torch.where(neg_mask, torch.ones_like(sim), torch.zeros_like(sim)),
        )

        # Numerical stability
        sim_stable = sim - sim.max(dim=1, keepdim=True).values.detach()
        exp_sim = torch.exp(sim_stable) * (~eye).float()

        # Weighted denominator: positives + hard-weighted negatives
        denom_weights = torch.where(pos_mask, torch.ones_like(sim), neg_weights)
        denom = (exp_sim * denom_weights).sum(dim=1, keepdim=True).clamp(min=1e-8)
        log_prob = sim_stable - torch.log(denom)

        pos_weight_sum = pos_weights.sum(dim=1)
        valid_anchors = pos_weight_sum > 0
        if not valid_anchors.any():
            return embeddings.new_tensor(0.0)

        per_anchor_loss = -(pos_weights * log_prob).sum(dim=1)[valid_anchors] / pos_weight_sum[
            valid_anchors
        ]

        if self.imbalance_aware:
            anchor_labels = labels[valid_anchors]
            n_pos = (anchor_labels == 1).sum().float().clamp(min=1.0)
            n_neg = (anchor_labels == 0).sum().float().clamp(min=1.0)
            w_pos = (n_pos + n_neg) / (2.0 * n_pos)
            w_neg = (n_pos + n_neg) / (2.0 * n_neg)
            anchor_weights = torch.where(anchor_labels == 1, w_pos, w_neg)
            return (per_anchor_loss * anchor_weights).sum() / anchor_weights.sum()

        return per_anchor_loss.mean()

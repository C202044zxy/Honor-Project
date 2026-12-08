"""Proposed Midterm Prototype v0.1: Imbalance-Aware Community-Contrastive Heterogeneous Model (IA-CACL)."""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import RGCNConv


class AdaptiveCrossModalGate(nn.Module):
    """Gated cross-modal fusion over profile, content, graph, and optional drift streams.

    Computes per-node modality attention weights via a lightweight gating network
    so that noisy or missing modalities (e.g., zero-text accounts in MGTAB) are
    down-weighted automatically.
    """

    def __init__(self, hidden_dim: int, num_modalities: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.num_modalities = num_modalities
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * num_modalities, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_modalities),
        )
        self.out_norm = nn.LayerNorm(hidden_dim)

    def forward(self, streams: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        concat = torch.cat(streams, dim=-1)
        weights = F.softmax(self.gate(concat), dim=-1)  # [N, M]
        stacked = torch.stack(streams, dim=1)  # [N, M, D]
        fused = (stacked * weights.unsqueeze(-1)).sum(dim=1)  # [N, D]
        return self.out_norm(fused), weights


class IACACLModel(nn.Module):
    """Imbalance-Aware Community-Contrastive Heterogeneous Graph Model (Prototype v0.1).

    Combines three design pillars directly motivated by our Midterm architecture:
      1. Separate modality encoders for profile metadata (numerical + categorical),
         content embeddings, optional behavioral-drift signals (recent vs. historical),
         and multi-relational heterogeneous social graph topology (basis-decomposed RGCN
         with residual modality skips to prevent over-smoothing under camouflage).
      2. Adaptive gated cross-modal fusion that weights modalities per account.
      3. Joint training with imbalance-aware classification (Logit Adjustment / Focal)
         and minority-weighted community-aware hard-sample contrastive learning.
    """

    def __init__(
        self,
        num_meta_dim: int,
        cat_meta_dim: int,
        text_dim: int,
        num_relations: int,
        drift_dim: Optional[int] = None,
        hidden_dim: int = 64,
        dropout: float = 0.3,
        out_dim: int = 2,
        num_bases: Optional[int] = 4,
    ) -> None:
        super().__init__()
        self.dropout = dropout
        self.use_drift = drift_dim is not None and drift_dim > 0

        self.meta_enc = nn.Sequential(
            nn.Linear(num_meta_dim + cat_meta_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.text_enc = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        if self.use_drift:
            self.drift_enc = nn.Sequential(
                nn.Linear(drift_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
            )

        # Multi-relational graph stream over concatenated modality embeddings
        in_graph_mult = 3 if self.use_drift else 2
        self.graph_in = nn.Sequential(
            nn.Linear(hidden_dim * in_graph_mult, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        bases = min(num_bases, num_relations) if num_bases is not None else None
        self.rgcn1 = RGCNConv(
            hidden_dim, hidden_dim, num_relations=num_relations, num_bases=bases
        )
        self.rgcn2 = RGCNConv(
            hidden_dim, hidden_dim, num_relations=num_relations, num_bases=bases
        )
        self.gnorm1 = nn.LayerNorm(hidden_dim)
        self.gnorm2 = nn.LayerNorm(hidden_dim)

        num_streams = 4 if self.use_drift else 3  # meta, text, (drift), graph
        self.fusion = AdaptiveCrossModalGate(
            hidden_dim=hidden_dim, num_modalities=num_streams, dropout=dropout
        )
        self.refine = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.projector = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.classifier = nn.Linear(hidden_dim, out_dim)

    def forward(
        self, data: Data
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h_meta = self.meta_enc(torch.cat([data.meta_num, data.meta_cat], dim=1))
        h_text = self.text_enc(data.text_emb)

        node_inputs = [h_meta, h_text]
        streams = [h_meta, h_text]
        if self.use_drift and hasattr(data, "drift_features"):
            h_drift = self.drift_enc(data.drift_features)
            node_inputs.append(h_drift)
            streams.append(h_drift)

        h_g0 = self.graph_in(torch.cat(node_inputs, dim=1))
        g1 = F.gelu(self.gnorm1(self.rgcn1(h_g0, data.edge_index, data.edge_type)))
        g1 = F.dropout(g1, p=self.dropout, training=self.training)
        g2 = F.gelu(self.gnorm2(self.rgcn2(g1, data.edge_index, data.edge_type)))
        h_graph = g2 + h_g0

        streams.append(h_graph)
        fused, gate_weights = self.fusion(streams)
        emb = fused + self.refine(fused)
        proj = self.projector(emb)
        logits = self.classifier(emb)
        return logits, emb, proj, gate_weights

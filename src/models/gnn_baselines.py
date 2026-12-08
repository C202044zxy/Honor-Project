"""Tier-2 (Homogeneous/Heterogeneous GNN) and Tier-3 (CACL) baseline models."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data, HeteroData
from torch_geometric.nn import GATConv, GCNConv, HGTConv, RGCNConv, SAGEConv


class HomogeneousGNN(nn.Module):
    """Homogeneous GNN baseline supporting GCN, GAT, and GraphSAGE backbones."""

    def __init__(
        self,
        backbone: str,
        in_dim: int,
        hidden_dim: int = 128,
        dropout: float = 0.3,
        out_dim: int = 2,
    ) -> None:
        super().__init__()
        self.backbone = backbone.lower()
        self.dropout = dropout
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
        )

        if self.backbone == "gcn":
            self.conv1 = GCNConv(hidden_dim, hidden_dim)
            self.conv2 = GCNConv(hidden_dim, hidden_dim)
        elif self.backbone == "sage":
            self.conv1 = SAGEConv(hidden_dim, hidden_dim)
            self.conv2 = SAGEConv(hidden_dim, hidden_dim)
        elif self.backbone == "gat":
            heads = 4
            self.conv1 = GATConv(hidden_dim, hidden_dim // heads, heads=heads, dropout=dropout)
            self.conv2 = GATConv(hidden_dim, hidden_dim, heads=1, concat=False, dropout=dropout)
        else:
            raise ValueError(f"Unsupported homogeneous backbone: {backbone}")

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, out_dim)

    def encode(self, data: Data) -> torch.Tensor:
        h = self.input_proj(data.x)
        h = F.leaky_relu(self.norm1(self.conv1(h, data.edge_index)), 0.2)
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = F.leaky_relu(self.norm2(self.conv2(h, data.edge_index)), 0.2)
        return h

    def forward(self, data: Data) -> Tuple[torch.Tensor, torch.Tensor]:
        emb = self.encode(data)
        logits = self.classifier(emb)
        return logits, emb


class MultiRelationalRGCN(nn.Module):
    """Multi-relational RGCN / BotRGCN baseline with modality-specific input encoders."""

    def __init__(
        self,
        num_meta_dim: int,
        cat_meta_dim: int,
        text_dim: int,
        num_relations: int,
        hidden_dim: int = 128,
        dropout: float = 0.3,
        out_dim: int = 2,
        num_bases: Optional[int] = 4,
    ) -> None:
        super().__init__()
        self.dropout = dropout
        text_h = hidden_dim // 2
        num_h = hidden_dim // 4
        cat_h = hidden_dim - text_h - num_h

        self.num_enc = nn.Sequential(nn.Linear(num_meta_dim, num_h), nn.LeakyReLU(0.2))
        self.cat_enc = nn.Sequential(nn.Linear(cat_meta_dim, cat_h), nn.LeakyReLU(0.2))
        self.text_enc = nn.Sequential(nn.Linear(text_dim, text_h), nn.LeakyReLU(0.2))
        self.fuse = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
        )

        bases = min(num_bases, num_relations) if num_bases is not None else None
        self.conv1 = RGCNConv(hidden_dim, hidden_dim, num_relations=num_relations, num_bases=bases)
        self.conv2 = RGCNConv(hidden_dim, hidden_dim, num_relations=num_relations, num_bases=bases)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.projector = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.classifier = nn.Linear(hidden_dim, out_dim)

    def encode(self, data: Data) -> torch.Tensor:
        h_num = self.num_enc(data.meta_num)
        h_cat = self.cat_enc(data.meta_cat)
        h_txt = self.text_enc(data.text_emb)
        h0 = self.fuse(torch.cat([h_num, h_cat, h_txt], dim=1))

        h = F.leaky_relu(self.norm1(self.conv1(h0, data.edge_index, data.edge_type)), 0.2)
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = F.leaky_relu(self.norm2(self.conv2(h, data.edge_index, data.edge_type)), 0.2)
        return h + h0

    def forward(self, data: Data) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        emb = self.encode(data)
        proj = self.projector(emb)
        logits = self.classifier(emb)
        return logits, emb, proj


class MultiRelationalHGT(nn.Module):
    """Heterogeneous Graph Transformer (HGT) operating on PyG HeteroData."""

    def __init__(
        self,
        num_meta_dim: int,
        cat_meta_dim: int,
        text_dim: int,
        metadata: Tuple[List[str], List[Tuple[str, str, str]]],
        hidden_dim: int = 64,
        heads: int = 2,
        dropout: float = 0.3,
        out_dim: int = 2,
    ) -> None:
        super().__init__()
        self.dropout = dropout
        text_h = hidden_dim // 2
        num_h = hidden_dim // 4
        cat_h = hidden_dim - text_h - num_h

        self.num_enc = nn.Sequential(nn.Linear(num_meta_dim, num_h), nn.LeakyReLU(0.2))
        self.cat_enc = nn.Sequential(nn.Linear(cat_meta_dim, cat_h), nn.LeakyReLU(0.2))
        self.text_enc = nn.Sequential(nn.Linear(text_dim, text_h), nn.LeakyReLU(0.2))
        self.in_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
        )
        self.conv1 = HGTConv(hidden_dim, hidden_dim, metadata=metadata, heads=heads)
        self.conv2 = HGTConv(hidden_dim, hidden_dim, metadata=metadata, heads=heads)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.projector = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.classifier = nn.Linear(hidden_dim, out_dim)

    def encode(self, hdata: HeteroData) -> torch.Tensor:
        u = hdata["user"]
        h0 = self.in_proj(
            torch.cat(
                [self.num_enc(u.meta_num), self.cat_enc(u.meta_cat), self.text_enc(u.text_emb)],
                dim=1,
            )
        )
        x_dict = {"user": h0}
        x_dict = self.conv1(x_dict, hdata.edge_index_dict)
        h = F.leaky_relu(self.norm1(x_dict["user"]), 0.2)
        h = F.dropout(h, p=self.dropout, training=self.training)
        x_dict = self.conv2({"user": h}, hdata.edge_index_dict)
        h = F.leaky_relu(self.norm2(x_dict["user"]), 0.2)
        return h + h0

    def forward(self, hdata: HeteroData) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        emb = self.encode(hdata)
        proj = self.projector(emb)
        logits = self.classifier(emb)
        return logits, emb, proj

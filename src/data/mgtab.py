"""MGTAB multi-relational heterogeneous social graph loader and feature utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch_geometric.data import Data, HeteroData

# Official MGTAB 7 relation types (Shi et al., 2023)
MGTAB_RELATIONS: Dict[int, str] = {
    0: "followers",
    1: "friends",
    2: "mention",
    3: "reply",
    4: "quoted",
    5: "url",
    6: "hashtag",
}

# Official MGTAB feature column breakdown (788 dims total: 20 profile + 768 LaBSE)
# Note: Some releases store 788 dims (cols 0..19 profile, -768: text) or 789 dims.
# We infer profile vs. text cleanly using the trailing 768 LaBSE tweet dimensions.
MGTAB_NUM_IDX_789 = [4, 6, 7, 8, 10, 11, 12, 13, 14, 15]
MGTAB_CAT_IDX_789 = [1, 2, 3, 5, 9, 16, 17, 18, 19, 20]
MGTAB_TEXT_DIM = 768


@dataclass
class MultiSourceGraphBundle:
    """Container holding aligned homogeneous & heterogeneous graph views."""

    name: str
    num_nodes: int
    x_raw: torch.Tensor
    meta_num: torch.Tensor
    meta_cat: torch.Tensor
    text_emb: torch.Tensor
    y: torch.Tensor
    edge_index: torch.Tensor
    edge_type: torch.Tensor
    edge_weight: Optional[torch.Tensor]
    relation_names: Dict[int, str]
    stance_y: Optional[torch.Tensor] = None
    drift_features: Optional[torch.Tensor] = None

    def to_pyg_data(
        self,
        train_mask: Optional[torch.Tensor] = None,
        val_mask: Optional[torch.Tensor] = None,
        test_mask: Optional[torch.Tensor] = None,
        x_override: Optional[torch.Tensor] = None,
    ) -> Data:
        """Build a homogeneous/relational PyG Data object."""
        x = x_override if x_override is not None else self.x_raw
        data = Data(
            x=x.float(),
            edge_index=self.edge_index.long(),
            edge_type=self.edge_type.long(),
            y=self.y.long(),
        )
        data.meta_num = self.meta_num.float()
        data.meta_cat = self.meta_cat.float()
        data.text_emb = self.text_emb.float()
        if self.drift_features is not None:
            data.drift_features = self.drift_features.float()
        if self.edge_weight is not None:
            data.edge_weight = self.edge_weight.float()
        if train_mask is not None:
            data.train_mask = train_mask.bool()
        if val_mask is not None:
            data.val_mask = val_mask.bool()
        if test_mask is not None:
            data.test_mask = test_mask.bool()
        return data

    def to_hetero_data(
        self,
        train_mask: Optional[torch.Tensor] = None,
        val_mask: Optional[torch.Tensor] = None,
        test_mask: Optional[torch.Tensor] = None,
        x_override: Optional[torch.Tensor] = None,
    ) -> HeteroData:
        """Build a multi-relational PyG HeteroData object with typed user edges."""
        x = x_override if x_override is not None else self.x_raw
        hdata = HeteroData()
        hdata["user"].x = x.float()
        hdata["user"].meta_num = self.meta_num.float()
        hdata["user"].meta_cat = self.meta_cat.float()
        hdata["user"].text_emb = self.text_emb.float()
        hdata["user"].y = self.y.long()
        if self.drift_features is not None:
            hdata["user"].drift_features = self.drift_features.float()
        if train_mask is not None:
            hdata["user"].train_mask = train_mask.bool()
        if val_mask is not None:
            hdata["user"].val_mask = val_mask.bool()
        if test_mask is not None:
            hdata["user"].test_mask = test_mask.bool()

        for rel_id, rel_name in self.relation_names.items():
            mask = self.edge_type == rel_id
            if mask.any():
                hdata["user", rel_name, "user"].edge_index = self.edge_index[:, mask].long()
        return hdata


def _find_mgtab_dir(root: Path) -> Path:
    """Locate the directory containing MGTAB tensor files."""
    candidates = [root, root / "MGTAB", root / "MGTAB" / "MGTAB"]
    for cand in candidates:
        if (cand / "features.pt").exists() and (cand / "edge_index.pt").exists():
            return cand
    raise FileNotFoundError(
        f"Could not find MGTAB tensor files (features.pt, edge_index.pt) under {root}. "
        "Run `python scripts/download_data.py --dataset mgtab` first."
    )


def split_mgtab_modalities(
    features: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split raw MGTAB feature matrix into (meta_num, meta_cat, text_emb).

    Handles both 788-dim and 789-dim MGTAB releases robustly:
    - Trailing 768 columns are LaBSE user tweet embeddings.
    - Leading 20 (or 21) columns are profile metadata separated into numerical
      and binary/categorical attributes.
    """
    total_dim = features.shape[1]
    if total_dim < MGTAB_TEXT_DIM + 2:
        raise ValueError(f"Unexpected MGTAB feature dimension: {total_dim}")

    text_emb = features[:, -MGTAB_TEXT_DIM:].float()
    meta_dim = total_dim - MGTAB_TEXT_DIM

    if total_dim >= 789:
        num_idx = MGTAB_NUM_IDX_789
        cat_idx = MGTAB_CAT_IDX_789
        meta_num = features[:, num_idx].float()
        meta_cat = features[:, cat_idx].float()
    else:
        # 788-dim release: columns 0..19 are profile metadata (detect binary vs continuous)
        meta = features[:, :meta_dim].float()
        cat_cols: List[int] = []
        num_cols: List[int] = []
        for c in range(meta_dim):
            uniq = torch.unique(meta[:, c])
            if len(uniq) <= 2:
                cat_cols.append(c)
            else:
                num_cols.append(c)
        if not cat_cols:
            cat_cols = list(range(meta_dim // 2))
            num_cols = list(range(meta_dim // 2, meta_dim))
        meta_num = meta[:, num_cols].float()
        meta_cat = meta[:, cat_cols].float()

    return meta_num, meta_cat, text_emb


def load_mgtab(
    root: str | Path = "data/raw",
    relations: Optional[Sequence[int]] = None,
) -> MultiSourceGraphBundle:
    """Load the MGTAB multi-relational Twitter account benchmark.

    Args:
        root: Directory containing downloaded/extracted MGTAB files.
        relations: Optional subset of relation IDs (0..6). Defaults to all 7.

    Returns:
        MultiSourceGraphBundle with aligned features, labels, and typed edges.
    """
    data_dir = _find_mgtab_dir(Path(root))
    features = torch.load(data_dir / "features.pt", map_location="cpu", weights_only=False)
    if not isinstance(features, torch.Tensor):
        features = torch.as_tensor(features)
    features = features.float()

    edge_index = torch.load(data_dir / "edge_index.pt", map_location="cpu", weights_only=False)
    edge_index = torch.as_tensor(edge_index, dtype=torch.long)

    edge_type = torch.load(data_dir / "edge_type.pt", map_location="cpu", weights_only=False)
    edge_type = torch.as_tensor(edge_type, dtype=torch.long).view(-1)

    edge_weight_path = data_dir / "edge_weight.pt"
    edge_weight = None
    if edge_weight_path.exists():
        ew = torch.load(edge_weight_path, map_location="cpu", weights_only=False)
        edge_weight = torch.as_tensor(ew, dtype=torch.float32).view(-1)

    bot_labels = torch.load(data_dir / "labels_bot.pt", map_location="cpu", weights_only=False)
    y = torch.as_tensor(bot_labels, dtype=torch.long).view(-1)

    stance_path = data_dir / "labels_stance.pt"
    stance_y = None
    if stance_path.exists():
        sy = torch.load(stance_path, map_location="cpu", weights_only=False)
        stance_y = torch.as_tensor(sy, dtype=torch.long).view(-1)

    if relations is not None:
        rel_set = sorted(set(int(r) for r in relations))
        mask = torch.zeros(edge_type.size(0), dtype=torch.bool)
        for r in rel_set:
            mask |= edge_type == r
        edge_index = edge_index[:, mask]
        edge_type_raw = edge_type[mask]
        if edge_weight is not None:
            edge_weight = edge_weight[mask]
        # Remap selected relation IDs contiguously to 0..len(rel_set)-1
        remap = {old_r: new_r for new_r, old_r in enumerate(rel_set)}
        edge_type = torch.tensor(
            [remap[int(r)] for r in edge_type_raw.tolist()], dtype=torch.long
        )
        rel_names = {new_r: MGTAB_RELATIONS[old_r] for old_r, new_r in remap.items()}
    else:
        rel_names = dict(MGTAB_RELATIONS)

    meta_num, meta_cat, text_emb = split_mgtab_modalities(features)
    return MultiSourceGraphBundle(
        name="MGTAB",
        num_nodes=features.shape[0],
        x_raw=features,
        meta_num=meta_num,
        meta_cat=meta_cat,
        text_emb=text_emb,
        y=y,
        edge_index=edge_index,
        edge_type=edge_type,
        edge_weight=edge_weight,
        relation_names=rel_names,
        stance_y=stance_y,
    )


def standardize_features_train_only(
    x: torch.Tensor,
    train_mask: torch.Tensor,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Z-score normalize features using statistics computed ONLY on train_mask."""
    x_train = x[train_mask]
    mean = x_train.mean(dim=0, keepdim=True)
    std = x_train.std(dim=0, unbiased=False, keepdim=True)
    std = torch.where(std < eps, torch.ones_like(std), std)
    x_norm = (x - mean) / std
    return x_norm, mean.squeeze(0), std.squeeze(0)

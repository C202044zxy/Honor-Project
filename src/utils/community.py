"""Unsupervised graph community detection helpers (strictly label-free)."""

from __future__ import annotations

import networkx as nx
import numpy as np
import torch


def detect_communities(
    edge_index: torch.Tensor,
    num_nodes: int,
    method: str = "louvain",
    resolution: float = 1.0,
    seed: int = 42,
) -> torch.Tensor:
    """Partition nodes into structural communities using graph topology only.

    Because this function never touches node labels, it is transductive-safe
    and introduces zero label leakage across train/val/test splits.

    Args:
        edge_index: Edge index tensor of shape [2, num_edges].
        num_nodes: Total number of nodes in the graph.
        method: 'louvain' or 'lpa' (asynchronous label propagation).
        resolution: Resolution parameter for Louvain modularity optimization.
        seed: Random seed for community detection.

    Returns:
        LongTensor of shape [num_nodes] containing integer community IDs.
    """
    g = nx.Graph()
    g.add_nodes_from(range(num_nodes))
    src = edge_index[0].detach().cpu().numpy()
    dst = edge_index[1].detach().cpu().numpy()
    edges = [(int(u), int(v)) for u, v in zip(src, dst) if u != v]
    g.add_edges_from(edges)

    if method == "louvain":
        communities = nx.community.louvain_communities(
            g, resolution=resolution, seed=seed
        )
    elif method == "lpa":
        communities = list(nx.community.asyn_lpa_communities(g, seed=seed))
    else:
        raise ValueError(f"Unsupported community detection method: {method}")

    comm_ids = np.full(num_nodes, -1, dtype=np.int64)
    for cid, nodes in enumerate(communities):
        for n in nodes:
            comm_ids[n] = cid
    return torch.from_numpy(comm_ids)

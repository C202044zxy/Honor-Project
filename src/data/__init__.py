"""Data loaders, splitting utilities, and early-warning compromise protocols."""

from src.data.mgtab import (
    MGTAB_RELATIONS,
    MultiSourceGraphBundle,
    load_mgtab,
    split_mgtab_modalities,
    standardize_features_train_only,
)
from src.data.splits import (
    SplitMasks,
    build_early_warning_compromise_benchmark,
    make_stratified_splits,
)

__all__ = [
    "MGTAB_RELATIONS",
    "MultiSourceGraphBundle",
    "SplitMasks",
    "build_early_warning_compromise_benchmark",
    "load_mgtab",
    "make_stratified_splits",
    "split_mgtab_modalities",
    "standardize_features_train_only",
]

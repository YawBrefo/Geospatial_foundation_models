"""Spatial cross validation splits.

Random train/test splits of nearby samples leak information through spatial
autocorrelation and inflate accuracy. These helpers assign each sample to a
square spatial block and keep whole blocks together in one fold.

Coordinates must be in a projected CRS measured in metres. For Ghana use
UTM zone 30N (EPSG:32630).
"""
from __future__ import annotations

import numpy as np


def block_ids(x: np.ndarray, y: np.ndarray, block_size_m: float) -> np.ndarray:
    """Return an integer block id for every point on a square grid."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape:
        raise ValueError("x and y must have the same shape")
    if block_size_m <= 0:
        raise ValueError("block_size_m must be positive")
    col = np.floor((x - x.min()) / block_size_m).astype(np.int64)
    row = np.floor((y - y.min()) / block_size_m).astype(np.int64)
    ncols = int(col.max()) + 1
    return row * ncols + col


def spatial_kfold(
    x: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
    block_size_m: float = 10_000,
    seed: int = 0,
):
    """Yield (train_idx, test_idx) pairs with whole blocks held out together.

    Blocks are shuffled and then dealt to folds greedily by size so that folds
    hold roughly equal numbers of samples.
    """
    blocks = block_ids(x, y, block_size_m)
    unique, counts = np.unique(blocks, return_counts=True)
    if len(unique) < n_splits:
        raise ValueError(
            f"Only {len(unique)} blocks for {n_splits} folds. Use smaller blocks."
        )
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(unique))
    unique, counts = unique[order], counts[order]
    # Largest blocks first, each to the currently smallest fold.
    order = np.argsort(-counts, kind="stable")
    fold_of_block = {}
    fold_sizes = np.zeros(n_splits, dtype=int)
    for i in order:
        f = int(np.argmin(fold_sizes))
        fold_of_block[unique[i]] = f
        fold_sizes[f] += counts[i]
    fold = np.array([fold_of_block[b] for b in blocks])
    all_idx = np.arange(len(blocks))
    for f in range(n_splits):
        yield all_idx[fold != f], all_idx[fold == f]


def region_split(regions: np.ndarray, train_regions, test_regions):
    """Train on some administrative regions and test on others.

    This measures geographic transfer, for example training in Northern
    Region and testing in Upper West.
    """
    regions = np.asarray(regions)
    train = np.where(np.isin(regions, list(train_regions)))[0]
    test = np.where(np.isin(regions, list(test_regions)))[0]
    if len(train) == 0 or len(test) == 0:
        raise ValueError("A region split produced an empty set")
    return train, test

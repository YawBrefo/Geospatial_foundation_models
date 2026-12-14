"""Frozen embedding probes and label efficiency curves.

The same probes run on every feature set (raw Sentinel-2 composites,
AlphaEarth embeddings, Galileo embeddings, OlmoEarth embeddings and so on),
so differences in score come from the features and not the classifier.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .metrics import summary

PROBES = {
    "linear": lambda seed: make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")
    ),
    "knn": lambda seed: make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=10)),
    "random_forest": lambda seed: RandomForestClassifier(
        n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=seed
    ),
}


def subsample_per_class(y: np.ndarray, fraction: float, seed: int, min_per_class: int = 2):
    """Indices of a stratified subsample that keeps every class present."""
    rng = np.random.default_rng(seed)
    keep = []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        k = max(min_per_class, int(round(fraction * len(idx))))
        keep.append(rng.choice(idx, size=min(k, len(idx)), replace=False))
    return np.sort(np.concatenate(keep))


def label_efficiency(
    X: np.ndarray,
    y: np.ndarray,
    splits,
    fractions=(0.01, 0.05, 0.1, 0.25, 1.0),
    probes=("linear", "knn", "random_forest"),
    seeds=(0, 1, 2),
    feature_name: str = "features",
) -> pd.DataFrame:
    """Score each probe at several training label fractions over all folds.

    ``splits`` is a list of (train_idx, test_idx) pairs, for example from
    ``splits.spatial_kfold``. Returns one row per fold, fraction, probe and
    seed so results can be aggregated with means and spreads.
    """
    rows = []
    for fold, (tr, te) in enumerate(splits):
        for frac in fractions:
            for seed in seeds:
                sub = tr[subsample_per_class(y[tr], frac, seed)]
                for name in probes:
                    clf = PROBES[name](seed)
                    clf.fit(X[sub], y[sub])
                    scores = summary(y[te], clf.predict(X[te]))
                    rows.append(
                        {
                            "features": feature_name,
                            "probe": name,
                            "fold": fold,
                            "label_fraction": frac,
                            "n_train": len(sub),
                            "seed": seed,
                            **scores,
                        }
                    )
    return pd.DataFrame(rows)

"""Accuracy metrics, bootstrap confidence intervals and area estimation.

The area estimator follows the stratified estimator recommended in
Olofsson et al. (2014), "Good practices for estimating area and assessing
accuracy of land change", Remote Sensing of Environment 148, 42-57.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score


def summary(y_true, y_pred) -> dict:
    """Headline scores. Macro F1 is the main score for imbalanced crop classes."""
    return {
        "overall_accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
    }


def bootstrap_ci(y_true, y_pred, metric="macro_f1", n_boot=1000, alpha=0.05, seed=0):
    """Percentile bootstrap confidence interval for one summary metric."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        stats[b] = summary(y_true[idx], y_pred[idx])[metric]
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def stratified_area_estimate(
    confusion_counts: np.ndarray,
    mapped_area: np.ndarray,
    z: float = 1.96,
) -> dict:
    """Olofsson et al. (2014) stratified estimator of class area.

    Parameters
    ----------
    confusion_counts
        Sample counts n_ij with map class i in rows and reference class j in
        columns. The map classes are the strata.
    mapped_area
        Area of each map class (any unit, for example hectares).

    Returns
    -------
    dict with error-adjusted area per reference class, its confidence
    interval half width, user's accuracy, producer's accuracy and overall
    accuracy, all computed from estimated area proportions.
    """
    n = np.asarray(confusion_counts, dtype=float)
    A = np.asarray(mapped_area, dtype=float)
    if n.shape[0] != n.shape[1] or n.shape[0] != A.shape[0]:
        raise ValueError("confusion_counts must be k x k and mapped_area length k")
    W = A / A.sum()  # stratum weights
    n_i = n.sum(axis=1)  # samples per map class
    if np.any(n_i == 0):
        raise ValueError("Every map class needs at least one reference sample")
    p = W[:, None] * n / n_i[:, None]  # estimated area proportions p_ij

    area_prop = p.sum(axis=0)  # p_.j
    # Standard error of the estimated area proportion of each class j
    se = np.sqrt(
        np.sum(
            (W[:, None] ** 2)
            * (n / n_i[:, None])
            * (1 - n / n_i[:, None])
            / np.maximum(n_i[:, None] - 1, 1),
            axis=0,
        )
    )
    total = A.sum()
    diag = np.diag(p)
    return {
        "area": area_prop * total,
        "area_ci_halfwidth": z * se * total,
        "users_accuracy": diag / p.sum(axis=1),
        "producers_accuracy": np.divide(
            diag, area_prop, out=np.full_like(diag, np.nan), where=area_prop > 0
        ),
        "overall_accuracy": float(diag.sum()),
    }

import numpy as np
import pytest

from ghanageofm.metrics import bootstrap_ci, stratified_area_estimate, summary
from ghanageofm.probe import label_efficiency, subsample_per_class
from ghanageofm.splits import block_ids, region_split, spatial_kfold


def test_blocks_keep_neighbours_together():
    x = np.array([0, 100, 20_000, 20_100])
    y = np.zeros(4)
    b = block_ids(x, y, 10_000)
    assert b[0] == b[1] and b[2] == b[3] and b[0] != b[2]


def test_spatial_kfold_has_no_block_in_two_folds():
    rng = np.random.default_rng(0)
    x, y = rng.uniform(0, 100_000, 500), rng.uniform(0, 100_000, 500)
    blocks = block_ids(x, y, 10_000)
    seen = set()
    for tr, te in spatial_kfold(x, y, 5, 10_000):
        assert not set(blocks[tr]) & set(blocks[te])
        seen |= set(te)
    assert seen == set(range(500))


def test_region_split():
    tr, te = region_split(np.array(["N", "N", "UW"]), ["N"], ["UW"])
    assert list(tr) == [0, 1] and list(te) == [2]


def test_olofsson_worked_example():
    # Example from Olofsson et al. (2014), Table 8 and Section 5.
    # Rows are map classes, columns reference classes.
    n = np.array([[66, 0, 5, 4], [0, 55, 8, 12], [1, 0, 153, 11], [2, 1, 9, 313]])
    area_px = np.array([200_000, 150_000, 3_200_000, 6_450_000])
    out = stratified_area_estimate(n, area_px * 0.09)  # 30 m pixels to hectares
    # Paper reports deforestation area of about 21,158 ha +/- 6,158 ha.
    assert out["area"][0] == pytest.approx(21_158, rel=0.01)
    assert out["area_ci_halfwidth"][0] == pytest.approx(6_158, rel=0.02)
    assert out["overall_accuracy"] == pytest.approx(0.947, abs=0.002)


def test_summary_and_bootstrap():
    y = np.array([0, 1, 1, 0, 2, 2] * 20)
    s = summary(y, y)
    assert s["macro_f1"] == 1.0
    lo, hi = bootstrap_ci(y, y, n_boot=50)
    assert lo == hi == 1.0


def test_label_efficiency_runs():
    rng = np.random.default_rng(1)
    n = 400
    y = rng.integers(0, 3, n)
    X = rng.normal(size=(n, 8)) + y[:, None]
    x, yy = rng.uniform(0, 50_000, n), rng.uniform(0, 50_000, n)
    splits = list(spatial_kfold(x, yy, 3, 10_000))
    res = label_efficiency(X, y, splits, fractions=(0.1, 1.0), probes=("linear",), seeds=(0,))
    assert len(res) == 3 * 2
    assert res["macro_f1"].mean() > 0.6
    idx = subsample_per_class(y, 0.01, 0)
    assert set(y[idx]) == {0, 1, 2}

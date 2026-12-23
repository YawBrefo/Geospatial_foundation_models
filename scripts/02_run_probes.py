"""Run spatially cross validated probes on one or more feature tables.

Each feature table is a GeoJSON or GeoParquet of points with a `crop_id`
column and numeric feature columns. Feature columns are picked by prefix.

Usage
-----
    python scripts/02_run_probes.py --config configs/experiment.yaml

    # Quick check on synthetic data, no downloads needed
    python scripts/02_run_probes.py --synthetic
"""
# Import required libraries.
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

# Import functions from the ghanageofm package.
from ghanageofm.probe import label_efficiency
from ghanageofm.splits import spatial_kfold


def load_table(path: str, epsg: int):
    # Load a GeoDataFrame from a GeoJSON or GeoParquet file and convert to the given EPSG.
    import geopandas as gpd

    gdf = gpd.read_parquet(path) if path.endswith(".parquet") else gpd.read_file(path)
    gdf = gdf.to_crs(epsg=epsg)
    return gdf, gdf.geometry.x.to_numpy(), gdf.geometry.y.to_numpy()


def select_features(df: pd.DataFrame, prefixes):
    # Select numeric features from a DataFrame by prefix and fill missing values with the column median.
    cols = [c for c in df.columns if any(c.startswith(p) for p in prefixes)]
    X = df[cols].apply(pd.to_numeric, errors="coerce")
    # Fill cloud gaps with the column median and record how many were filled.
    n_missing = int(X.isna().sum().sum())
    X = X.fillna(X.median())
    return X.to_numpy(dtype=float), cols, n_missing


def synthetic(n=1500, seed=0):
    # Generate a synthetic dataset with `n` samples, 64 features, and 5 classes. 
    # The features are normally distributed around the class label.
    rng = np.random.default_rng(seed)
    x, y = rng.uniform(0, 200_000, n), rng.uniform(0, 200_000, n)
    labels = rng.integers(0, 5, n)
    feats = rng.normal(size=(n, 64)) + labels[:, None] * 0.3
    df = pd.DataFrame(feats, columns=[f"A{i:02d}" for i in range(64)])
    df["crop_id"] = labels
    return df, x, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default="results/probe_results.csv")
    args = ap.parse_args()

    results = []
    if args.synthetic:
        # Generate synthetic data for a quick check without downloading any files.
        df, x, y = synthetic()
        X, _, _ = select_features(df, ["A"])
        splits = list(spatial_kfold(x, y, n_splits=5, block_size_m=20_000))
        results.append(
            label_efficiency(X, df["crop_id"].to_numpy(), splits,
                             fractions=(0.05, 0.25, 1.0), seeds=(0,), feature_name="synthetic")
        )
    else:
        # Load the configuration file and run probes on each feature set specified in the config.
        cfg = yaml.safe_load(Path(args.config).read_text())
        cv = cfg["cross_validation"]
        for fs in cfg["feature_sets"]:
            df, x, y = load_table(fs["path"], cfg["epsg"])
            X, cols, n_missing = select_features(df, fs["prefixes"])
            print(f"{fs['name']}: {len(df)} samples, {len(cols)} features, "
                  f"{n_missing} filled values")
            splits = list(spatial_kfold(x, y, cv["n_splits"], cv["block_size_m"], cv["seed"]))
            results.append(
                label_efficiency(X, df[cfg["label_column"]].to_numpy(), splits,
                                 fractions=cfg["label_fractions"], probes=cfg["probes"],
                                 seeds=cfg["seeds"], feature_name=fs["name"])
            )
    # Concatenate results from all feature sets and save to CSV.
    res = pd.concat(results, ignore_index=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out, index=False)
    table = (
        res.groupby(["features", "probe", "label_fraction"])["macro_f1"]
        .agg(["mean", "std"]).round(3)
    )
    print(table.to_string())


if __name__ == "__main__":
    main()

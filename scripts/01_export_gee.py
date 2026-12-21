"""Export features at labelled points from Google Earth Engine.

Two feature sets are exported for the same points and year.

1. Baseline: monthly median Sentinel-2 surface reflectance composites for the
   growing season, cloud masked with Cloud Score+.
2. AlphaEarth Foundations annual embeddings (64 dimensions per 10 m pixel)
   from the Satellite Embedding dataset.

Prerequisites
-------------
    pip install earthengine-api geopandas
    earthengine authenticate
    Upload your label points as an Earth Engine table asset with a numeric
    `crop_id` property and a string `region` property.

Usage
-----
    python scripts/01_export_gee.py --project YOUR_GCP_PROJECT \
        --labels projects/YOUR_GCP_PROJECT/assets/ghana_crop_labels_2024 \
        --year 2024 --start-month 5 --end-month 11
"""
from __future__ import annotations

import argparse

import ee

S2_BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
CLEAR_THRESHOLD = 0.60  # Cloud Score+ cs_cdf; higher means clearer


def s2_monthly_composites(region, year, start_month, end_month):
    # Sentinel-2 surface reflectance harmonized collection and Cloud Score+ collection.
    s2 = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
    csp = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")

    def mask(img):
        # Mask pixels with Cloud Score+ below the threshold.
        return img.updateMask(img.select("cs_cdf").gte(CLEAR_THRESHOLD))

    col = (
        s2.filterBounds(region)
        .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
        .linkCollection(csp, ["cs_cdf"])
        .map(mask)
        .select(S2_BANDS)
    )
    months = []
    for m in range(start_month, end_month + 1):
        start = ee.Date.fromYMD(year, m, 1)
        comp = col.filterDate(start, start.advance(1, "month")).median()
        comp = comp.rename([f"{b}_m{m:02d}" for b in S2_BANDS])
        months.append(comp)
    # Gaps stay masked for now. Fill them later in Python so the choice is explicit.
    return ee.Image.cat(months).toFloat()


def alphaearth_embeddings(region, year):
    # Annual embeddings from the Satellite Embedding dataset.
    col = ee.ImageCollection("GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL")
    return (
        col.filterBounds(region)
        .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
        .mosaic()
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--labels", required=True, help="Earth Engine table asset id")
    ap.add_argument("--year", type=int, default=2024)
    ap.add_argument("--start-month", type=int, default=5)
    ap.add_argument("--end-month", type=int, default=11)
    ap.add_argument("--folder", default="ghana_geofm_bench")
    args = ap.parse_args()

    ee.Initialize(project=args.project)
    points = ee.FeatureCollection(args.labels)
    region = points.geometry().bounds()
    keep = ["crop_id", "region"]

    jobs = {
        "s2_monthly": s2_monthly_composites(region, args.year, args.start_month, args.end_month),
        "alphaearth": alphaearth_embeddings(region, args.year),
    }
    for name, image in jobs.items():
        samples = image.sampleRegions(
            collection=points, properties=keep, scale=10, geometries=True, tileScale=4
        )
        task = ee.batch.Export.table.toDrive(
            collection=samples,
            description=f"{name}_{args.year}",
            folder=args.folder,
            fileFormat="GeoJSON",
        )
        task.start()
        print(f"Started export {name}_{args.year}: {task.id}")


if __name__ == "__main__":
    main()

# ghana-geofm-bench

Question: Do open geospatial foundation models help map smallholder crops in Ghana when labels are scarce and the test region differs from the training region?

Most published benchmarks of geospatial foundation models (GeoFMs) use data from Europe and North America. Recent work shows that models degrade sharply when the test region differs from the training region, and that reported scores for the same model often disagree between papers. This repository tests the claim where it matters most, on small, irregular, cloud-affected fields in northern parts of Ghana, under an evaluation protocol that is spatially honest and fully reproducible.

## Research questions

1. **Label efficiency.** Find how much better are frozen GeoFM embeddings than a well-tuned random forest on Sentinel-2 composites when only 1%, 5%, 10% or 25% of labels are available?
2. **Geographic transfer.** How much accuracy is lost when training in Northern Region and testing in Upper West Region?
3. **Adaptation.** For a pixel segmentation task, how do a frozen encoder, full fine-tuning and parameter efficient fine-tuning (LoRA) compare in accuracy and compute?
4. **Usable estimates.** What crop area estimates, with confidence intervals, follow from each model's map?

## Models compared

| Feature set | Access | Notes |
|---|---|---|
| Sentinel-2 monthly composites + random forest | Earth Engine | Baseline. Must be tuned properly. |
| AlphaEarth Foundations (Satellite Embedding V1) | Earth Engine | Precomputed 64-D annual embeddings at 10 m |
| Galileo (nano, base) | GitHub, Hugging Face | Multimodal, pixel time series and images |
| OlmoEarth | GitHub, Hugging Face | Sentinel-1, Sentinel-2 and Landsat |
| Prithvi-EO-2.0 (300M) | TerraTorch | Fine-tuned for segmentation (question 3) |

## Data

* **Ghana crop type labels 2023 and 2024** (IITA, Northern and Upper West regions). Point labels for maize, rice, soybean, groundnut, millet, sorghum and others. Used for questions 1, 2 and 4. Check the licence before redistributing anything derived from it.
* **Semantic segmentation of crop type in Ghana** (Rustowicz et al., 2019). Sentinel-1, Sentinel-2 and PlanetScope time series with pixel labels. Used for question 3.
* **Location, biophysical and agronomic parameters for croplands in northern Ghana** (Gómez-Dans et al., 2022). Optional extra reference data.

Raw data is not stored in this repository.

## Evaluation protocol

* Spatial block cross validation (10 km blocks, with 5 km and 20 km as sensitivity checks). No random point splits.
* Region hold-out for transfer (train Northern, test Upper West, and the reverse).
* Identical probes (logistic regression, k nearest neighbours, random forest) on every feature set.
* Three seeds per setting. Results reported as mean and standard deviation, with bootstrap 95% intervals.
* Macro F1 as the main score, with per-class F1 and confusion matrices.
* Area estimates use the stratified estimator of Olofsson et al. (2014). The implementation is tested against the paper's worked example.
* Every reported number is produced by a script in this repository from a committed configuration. See `docs/reporting_checklist.md`.

## Repository layout

```
configs/      experiment.yaml (probes), prithvi_terratorch_segmentation.yaml
scripts/      00_toy_mae.py         a small masked autoencoder, built from scratch to learn SSL
              01_export_gee.py      Sentinel-2 composites and AlphaEarth embeddings at label points
              02_run_probes.py      spatially cross validated probes and label efficiency curves
              03_extract_embeddings.py  adapter layer for open models (Galileo first)
src/ghanageofm/  splits.py, probe.py, metrics.py
tests/        unit tests, including the Olofsson worked example
docs/         reporting checklist
```

## Quick start

```bash
pip install -e ".[dev]"
pytest -q
python scripts/02_run_probes.py --synthetic   # runs end to end with no downloads
python scripts/00_toy_mae.py --synthetic --epochs 2
```

With real data:

```bash
pip install -e ".[gee]"
earthengine authenticate
python scripts/01_export_gee.py --project YOUR_PROJECT \
    --labels projects/YOUR_PROJECT/assets/ghana_crop_labels_2024 --year 2024
python scripts/02_run_probes.py --config configs/experiment.yaml
```

## Status

- [x] Spatial splits, probes, metrics and area estimation, with tests
- [x] Toy masked autoencoder for learning purposes
- [ ] Earth Engine exports for 2023 and 2024
- [ ] Galileo and OlmoEarth embedding adapters
- [ ] Prithvi-EO-2.0 fine-tuning on the Rustowicz Ghana dataset
- [ ] Results, figures and technical report

## Licence

Code is released under the MIT licence. Each dataset and model keeps its own licence.

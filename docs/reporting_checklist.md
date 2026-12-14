# Reporting checklist

Use this before any result leaves the repository (README table, figure, preprint or blog post). It exists because published GeoFM scores for the same model and benchmark often disagree by large margins.

## For every number

- [ ] The script and config that produced it are committed, and the commit hash is recorded.
- [ ] The split is spatial (block or region). The block size is stated.
- [ ] The number of training labels is stated, not only the fraction.
- [ ] It is a mean over at least three seeds, with the spread shown.
- [ ] The baseline was tuned with the same effort as the foundation models.

## For every model

- [ ] Exact checkpoint name and version, and where it was downloaded.
- [ ] Input bands, time steps, chip size and normalisation statistics.
- [ ] Frozen, fully fine-tuned, or LoRA, with trainable parameter count.
- [ ] Wall clock time and hardware for training and for inference per 1,000 km².

## For every map

- [ ] Reference sample design (stratified by map class) and sample size per stratum.
- [ ] Error matrix in estimated area proportions.
- [ ] User's, producer's and overall accuracy with confidence intervals.
- [ ] Error-adjusted area with a 95% confidence interval.

## Honesty checks

- [ ] Negative and mixed results are reported, not only the wins.
- [ ] Classes with fewer than 30 test samples are flagged.
- [ ] Any label noise in the reference data is described.

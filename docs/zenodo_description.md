# APPLAUSE DR4 plate classifiers, version 2.0.0

This release contains two CPU models for ranking detections on historical photographic plates. The catalog evaluation compares isolated, recurring Gaia matches with isolated detections that lack a Gaia counterpart or repeat detection despite meeting a brightness cut. These suspected flaws can include real one-time sources. The study does not measure transient completeness.

## Catalog model

`plate_flaw_applause_tabular_v1` uses 64 features derived from APPLAUSE DR4 catalogs. The 481 KiB ONNX model needs no image download. Combining feature extraction and scoring times on one Tautenburg plate gives 16,747 detections per second on one CPU core.

We fit a threshold for each score and each held-out archive to retain about 90% of labeled repeat stars. The fraction of proxy flaws passing fell from 53.21% for APPLAUSE to 14.77% for the model at Tartu and from 43.15% to 9.95% at Tautenburg. Paired field-bootstrap 95% intervals for the pass-rate ratios were 0.177–0.398 and 0.149–0.311. The model also passed fewer proxy flaws in each of 24 fields when we refit thresholds within each labeled field.

Without test labels, the adaptive rule retained 92.46% of stars at Tartu and 98.13% at Tautenburg. Relative to APPLAUSE at 0.90, the mean count of surviving isolated proxy flaws and unresolved rows fell 6.8% in Tartu and rose 15.3% in Tautenburg. The evaluator sampled anchors per physical plate and merged overlapping strips. The public CLI uses all anchors per file. Its adaptive decisions can differ.

## Bamberg pixel model

`plate_flaw_bamberg_v1` uses cutouts, local star profiles, and nine catalog measurements. The 330 KiB ONNX model processed 2,753 cutouts per second on one CPU core. Its locked cutoff retained 93.31% of labeled stars and passed 7.12% of proxy flaws in eleven Bamberg fields. It failed the combined primary test because the slow-asteroid comparison missed the required lower bound. Transfer to Hamburg 110 and 111 also failed.

## Files and reuse

[Version 2.0.0](https://doi.org/10.5281/zenodo.25651874) includes the classifiers, inference scripts, examples, source code, and aggregate results. The exploratory ranker and blink tool came later. See the [evaluation notes](https://github.com/13fragments/plate-flaw-classifier/blob/main/eval/RESULTS.md) and [provenance](https://github.com/13fragments/plate-flaw-classifier/blob/main/PROVENANCE.md) for selection, sampling, and reproduction limits.

Weights and worked examples use CC BY-NC 4.0. Code uses MIT. The release credits APPLAUSE DR4, ESA Gaia DR3, and IMCCE SkyBoT in `NOTICE`.

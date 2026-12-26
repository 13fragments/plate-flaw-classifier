# Provenance

This repository packages two verified astronomical plate-flaw classifiers built from [APPLAUSE DR4](https://www.plate-archive.org/) and [Gaia DR3](https://gea.esac.esa.int/archive/) without human annotation:

1. **`plate_flaw_applause_tabular_v1` (`T2_multi`, `v2.0.0`):** `481 KB` pickle-free ONNX `TreeEnsembleRegressor` (`250` trees, `15,250` nodes, zero FITS pixel downloads) validated across multiple APPLAUSE DR4 observatories.
2. **`plate_flaw_bamberg_v1` (`phase2_plate_aware`, frozen `v1.0.0`):** `338 KB` fused 3-seed depthwise-separable convolutional network (`82,707` parameters; `401 KB` PyTorch) specialized for Bamberg Southern Sky Patrol pixel cutouts.

## `plate_flaw_applause_tabular_v1` (Cycle 2, catalog-only)

### Training, development, and sealed confirmation data

All labels come from direct-imaging single-exposure (`method_code = 1`) solved glass plates in APPLAUSE DR4 cross-matched to epoch-propagated Gaia DR3 (fetched via indexed HEALPix tiles with footprint cropping) and `>= 8` non-overlapping physical reference plates (`10` primary + `2` held-out contamination audit plates per field). Every plate resolves `process_id` strictly from `applause_dr4.process` with `(plate_id, scan_id)` ownership checks and screens `6x6` cells using true `Gaia -> plate` recovery (`>= 65%` on blue-visible bright stars).

- **Training archives (balanced equally by archive, physical plate, and class):**
  - Bamberg South (`203/204/205`): `22` disjoint training fields (`66` plates).
  - Bamberg North (`208`): `8` disjoint fields (`32` plates, `0.01%` contamination).
  - Hamburg Lippert (`101`): `8` disjoint fields (`32` plates, `0.14%` contamination).
- **Development and operating-rule calibration archives:**
  - Hamburg AG (`106`, tiled shallow/dust-heavy): `8` disjoint fields (`32` plates, `0.01%` contamination).
  - Hamburg Grosser Schmidt (`102`, deep `18`–`21` mag): `8` disjoint fields (`32` plates, `0.09%` contamination).
  - Bamberg South `dev_expanded`: `12` disjoint fields (`90` plates).
- **Single-use sealed confirmation archives (never used for training or threshold tuning, permanently retired in `AGENTS.md`):**
  - Tartu Old Observatory (`301`, `4.13` and `8.1 "/px`): `12` disjoint fields (`48` plates, `42` with usable cells, `0.02%` mean contamination), including `5` pure native same-archive fields.
  - Tautenburg 2m Schmidt (`401`, `0.514 "/px`, `18.0`–`19.6` mag, 5 overlapping strips/plate): `12` disjoint native fields (`48` complete 5-strip plates, `239` strips, `273,791` seam duplicates removed at `2.0"`, `1.46%` mean contamination).

### Feature pipeline, training recipe, and ONNX export

- **Features (`spike/features_t2.py`, embedded in `classify_applause_catalog.py`):** `64` strictly dimensionless, plate-relative features computed from 35 APPLAUSE `source` columns using an unsupervised, dust-resistant stellar-locus anchor mask (`select_stellar_anchors`), `10` plate-relative magnitude-rank deciles, adaptive neighbor exclusion (`>= 6 * med_flux_radius`), and 2D spin-2 local PSF ellipticity alignment residuals `(de_norm, e_par, e_perp)`. Verified invariant (`max_diff = 1.43e-6`) under simultaneous `3.7x` pixel scaling, `12.5x` surface-brightness scaling, and `+6.4` mag zero-point shift.
- **Model (`spike/eval_cycle2_track1.py`):** `HistGradientBoostingClassifier` (`max_iter = 250`, `max_depth = 6`, `min_samples_leaf = 40`, `learning_rate = 0.06`, `l2_regularization = 1.0`, `random_state = 20261222`).
- **Locked operating modes:** `recall-safe` shifts the cutoff per plate from the shrunk bright-anchor upper mode (`tau_p = 0.1959 + 0.50 * (mu_p - 5.1125)`, `n0 = 100`); `high-precision` applies the fixed cutoff `score >= 0.1959`.
- **ONNX export (`spike/package_applause_tabular.py`):** exports all `250` trees (`15,250` nodes, `0` categorical splits) directly to `ai.onnx.ml` opset 3 `TreeEnsembleRegressor` (`plate_flaw_applause_tabular_v1.onnx`, `492,802` bytes) using exact float32 lower-floor split thresholds (`float64(x) <= t64` iff `x <= t32` for every float32 `x`) and per-node missing-value routing. Verified on `131,275` detections of Tautenburg `p71826`: `5.83e-6` max logit delta, `0` flips at `0.1959`, `3.87e-6` max delta under 15% random `NaN` stress, and `0.0` singleton-vs-batch delta.

## `plate_flaw_bamberg_v1` (Phase 3, frozen `v1.0.0`, pixel specialist)

- **Training split (`22` disjoint Bamberg South fields, `161` image plates, `99,533` flaws/epoch, `408,039` stars):** `8` legacy fields (`train_a` to `train_h`) plus `14` fresh footprint-disjoint (`>= 14.0°`) fields in `spike/inputs/round0_partitions.json`.
- **Development split (`dev_expanded`):** `12` fresh disjoint Bamberg fields (`90` plates, `76,359` `iso20` flaws); locked cutoff `logit >= 0.3446` (`dev-93%` weighted star recall).
- **Single-use sealed confirmation splits (permanently retired):** Confirmation A (`11/12` fresh Bamberg fields, `100` plates, `76,068` flaws), Confirmation B (`450` near-ecliptic Bamberg plates, `473` SkyBoT asteroids, `0.019%` chance rate), and Confirmation C (`7/8` Hamburg `110/111` fields, `55` plates, `45,967` flaws).
- **Architecture and export (`spike/train_phase2.py`, `spike/package_release.py`):** 3-seed fused Conv2d+BatchNorm2d depthwise-separable CNN + 9-feature MLP (`82,707` total parameters; `plate_flaw_bamberg_v1.onnx`, `338,140` bytes; `1.9e-6` max logit delta vs unfused PyTorch; `0.0` singleton-vs-batch delta).

## Licensing and attribution

- Model weights (`plate_flaw_applause_tabular_v1.onnx`, `plate_flaw_bamberg_v1.onnx`, `models/third/*`) and worked samples (`examples/applause_catalog_sample.npz`, `examples/bamberg_sample.npz`): **CC BY-NC 4.0** (compatible with ESA Gaia DR3 CC BY-NC 3.0 IGO).
- Inference and training code: **MIT License**.
- Full third-party credits: see `NOTICE` and `docs/experiments.md`.

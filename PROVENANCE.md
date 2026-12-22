# Provenance

This release packages `plate_flaw_bamberg_v1` (`phase2_plate_aware`), a 3-seed fused depthwise-separable convolutional network with a plate-local point-spread-function (PSF) branch (`82,707` total parameters; `338 KB` ONNX; `401 KB` PyTorch).

## Training data

All training labels were built without human annotation from solved single-exposure direct-imaging glass plates in [APPLAUSE DR4](https://www.plate-archive.org/) (archives `203`, `204`, and `205`: Boyden Observatory South Africa, Mount John New Zealand, and San Miguel Argentina, 1963 to 1976) cross-matched against [Gaia DR3](https://gea.esac.esa.int/archive/) (`G < 15.5`).

- **Training split (`22` mutually disjoint fields, `161` image plates, `99,533` brightness-matched flaws per epoch, `408,039` unique stars):**
  - `8` legacy fields (`train_a` to `train_h`) re-labeled with astrometrically screened non-overlapping reference plates (`>= 80%` good `1.5°` cells) and `20"`-isolated matching.
  - `14` fresh footprint-disjoint (`>= 14.0°`) fields frozen in `spike/inputs/round0_partitions.json` (`round1_train_add`, `67` Argentina plates).
- **Development and threshold calibration split (`dev_expanded`):** `12` fresh footprint-disjoint (`>= 14.0°`) Bamberg fields (`90` image plates, `76,359` `iso20` flaws). All settings and the locked operating threshold (`logit >= 0.3446`, `dev-93%` weighted star recall) were chosen strictly on `dev_expanded` before opening Phase 3.
- **Single-use sealed confirmation splits (never used for training or threshold tuning, permanently retired after Phase 3):**
  - **Confirmation A (`sealed_confirm_a_bamberg`):** `11/12` astrometrically usable fresh Bamberg fields (`100` plates, `76,068` `iso20` flaws).
  - **Confirmation B (`spike/inputs/confirm_b_plates.json`):** `450` fresh unused near-ecliptic Bamberg plates (`242` plates with `473` SkyBoT-matched isolated asteroids, shifted-position chance rate `2/10,762 = 0.019%`).
  - **Confirmation C (`spike/inputs/confirm_c_hamburg_fields.json`):** `7/8` astrometrically usable Hamburg `110/111` direct-imaging fields (`55` plates, `45,967` `iso20` flaws).

## Training recipe and export

- **Architecture:** `PlateAwareNetwork` (`spike/train_phase2.py`), 3 seeds (`seed = 0, 1, 2`), `27,569` parameters per network (`82,707` total). First convolution takes 3 channels: `[normalized_cutout, local_psf_template, normalized_cutout - local_psf_template]` (`32x32`), with identical joint D4 flips/rotations during training. A 2-layer MLP (`9 -> 24 -> 24`) encodes 9 dimensionless plate-relative local-PSF z-scores.
- **Preprocessing (`spike/preprocessing.py`):** deterministic per-cutout full-patch arcsinh normalization (`floor = 1.0`, clipped `[-8, 8]`, quantized `int8` at `16x` scale; bit-identical between singleton and batch inference). Local PSF templates come from a subpixel-registered `6x6` spatial by `5` magnitude-bin (`[8.5, 9.5, 10.5, 11.5]`) median of clean detections (`sextractor_flags == 0`, `isoarea >= 5`, `elongation < 5`, `dist_edge >= 300`) on the same plate.
- **Schedule:** 12 epochs, `AdamW` (`lr = 3e-3`, `weight_decay = 1e-2`), `OneCycleLR`, batch `256`, per-epoch star resampling within each `0.5`-mag bin on CPU (`spike/train_phase2.py`).
- **ONNX export (`spike/package_release.py`):** folded all `Conv2d + BatchNorm2d` pairs (`torch.nn.utils.fusion.fuse_conv_bn_eval`) and exported the 3-seed mean to opset 17 (`plate_flaw_bamberg_v1.onnx`, `338,140` bytes; max logit delta `1.9e-6` vs unfused PyTorch; singleton-vs-batch max delta `0.0`).

## Licensing and attribution

- Model weights and `examples/bamberg_sample.npz`: **CC BY-NC 4.0** (compatible with ESA Gaia DR3 CC BY-NC 3.0 IGO).
- Inference and training code: **MIT License**.
- Full third-party credits: see `NOTICE` and `docs/experiments.md`.

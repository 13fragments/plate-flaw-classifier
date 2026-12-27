# Provenance and reproduction limits

[Zenodo v2.0.0](https://doi.org/10.5281/zenodo.25651874) corresponds to [source revision 4c34b0d](https://github.com/13fragments/plate-flaw-classifier/tree/4c34b0d781560f830c2e2fdcfb096788c97b6f08). It contains two ONNX models, CPU inference scripts, worked examples, training and evaluation code, manifests, and saved results. The candidate ranker, blink comparator, and subsequent documentation revisions came later.

Use `sha256sum --check SHA256SUMS` in the checkout or extracted archive you want to check. The current manifest covers the revised documentation and figures listed there. The original deposit retains its own checksums. The [evaluation tables](eval/RESULTS.md) distinguish cutoffs fitted for ranking from those chosen during development.

## Catalog model

### Data and split design

For training and evaluation we used solved, single-exposure direct images (`method_code = 1`) from [APPLAUSE DR4](https://www.plate-archive.org/cms/documentation/dr4/). To assign labels, we propagated [Gaia DR3](https://gea.esac.esa.int/archive/) positions to each observation epoch and checked for detections on other physical plates. No human expert adjudicated the complete test set. At scoring time T2 needs only the measurements in the source catalog.

| Role | Archive | Fields | Physical plates |
|---|---|---:|---:|
| Training | Bamberg South 203, 204, 205 | 22 | 66 |
| Training | Bamberg North 208 | 8 | 32 |
| Training | Hamburg Lippert 101 | 8 | 32 |
| Development | Hamburg AG 106 | 8 | 32 selected, 28 contributed to the catalog evaluation |
| Development | Hamburg Grosser Schmidt 102 | 8 | 32 |
| Development | Bamberg South `dev_expanded` | 12 | 90 |
| Confirmation | Tartu 301 | 12 | 48 selected, 42 contributed |
| Confirmation | Tautenburg 401 | 12 | 48 contributed, 239 solved strips |

We held out entire instrument archives after screening metadata for scale, depth, astrometry, and repeat coverage. For each field the evaluator aimed to fetch twelve usable physical references, reserving the last two for the recurrence audit. Five Tartu fields used same-archive references. Seven allowed supplemental candidates from Hamburg 101 and Bamberg 208. Both confirmation sets are retired.

**Independence limits.** The [training manifest](spike/inputs/cycle2_track1_manifest.json) and [confirmation manifest](spike/inputs/cycle2_confirm_301_401_manifest.json) show no common scored image between the northern training fields and the two confirmation archives. Image 2163 in `t1_a101_f02` and image 49778 in `c301_f09_xref` have centers about 0.153° apart.

Both reference candidate lists include 2103, 2104, 2105, 2107, and 2108. Actual selection depends on successful retrieval. These lists establish potential overlap in sky and label sources. They cannot establish that the same reference plates contributed to both labels.

### From source rows to scores

Use the 35 columns in [`REQUIRED_COLS`](classify_applause_catalog.py). The archived configuration listed two additional fetched columns, `errtheta_source` and `annular_bin`, that the CLI does not require. Supply full catalogs in one detector frame. Provide known image dimensions with `--width` and `--height` when available.

1. [Select anchors](spike/features_t2.py) from likely stars in the scan interior. Use their empirical magnitude distribution to assign ranks and ten brightness bins.
2. Find up to 32 neighboring anchors of similar brightness. Use the local median, 1.4826 times the median absolute deviation, and empirical ranks. Pixel and area floors, including a default exclusion radius of at least 15 pixels, limit scale invariance. If fewer than six neighbors remain, the calculation allows any positive distance.
3. Combine 31 source descriptors, 14 standardized local differences, 14 local ranks, and five alignment, density, and background features. Feed the 64 float32 values in [configuration order](config_applause_tabular.json) to the ONNX model.
4. For Tautenburg the [evaluation pipeline](spike/cycle2_confirm_401_io.py) calculated features in each strip before merging matches within 2 arcseconds on the same physical plate. It retained the larger edge distance and removed 273,791 duplicates. Reference coverage counted each physical plate once.

[Training](spike/eval_cycle2_track1.py) balanced archive groups, physical plates, and classes. The scikit-learn `HistGradientBoostingClassifier` used 250 iterations, depth 6, 40 samples per leaf, learning rate 0.06, L2 penalty 1.0, and seed 20261222. The frozen joblib SHA-256 was `7c226b29c149957aaca59959a8e77c139cd975c42a66c941a13e6f36419993c1`.

[Export](spike/package_applause_tabular.py) encoded 250 trees and 15,250 nodes in a 492,802-byte ONNX `TreeEnsembleRegressor` with float32 split thresholds and missing-value routing. The output is a logit. We have no calibration of that score as a probability of a physical defect.

### How the operating rules work

- `high-precision` keeps scores at or above 0.1959.
- `recall-safe` starts with anchors of magnitude rank ≤ 0.40. With fewer than 25 such anchors it uses all available anchors. With fewer than 15 remaining it uses the fixed cutoff.
- Otherwise let `n` be the selected count, `q` the 75th percentile of their scores, and `w = n / (n + 100)`. The cutoff is `0.1959 + 0.50 × w × (q − 5.1125)`.

For the adaptive threshold the evaluator sampled up to 2,500 anchors per physical plate. The CLI uses all anchors in each file and omits cross-strip merging. Only precomputed features from one plate at the fixed cutoff entered the [export comparison](eval/RESULTS.md). This leaves the full multi-strip and adaptive paths unverified.

### What can be reproduced

Use [the classifier](classify_applause_catalog.py) to score new catalogs with the exported weights. Read [the confirmation summary](spike/results/cycle2_confirm_301_401_eval.json) for the archived rates and intervals. The deposit lacks the original joblib model, the full training cache, and the per-row confirmation scores and weights needed to refit the bootstrap independently. Parts of [the data builder](spike/build_cycle2_track1_data.py) use machine-specific input paths. The archive alone cannot reproduce training or all uncertainty estimates.

## Bamberg pixel model

[Version 1.0.0](https://doi.org/10.5281/zenodo.25520966) introduced `plate_flaw_bamberg_v1`. Training used 161 Bamberg South plates in 22 fields, including eight legacy fields and fourteen additional fields in [the partition manifest](spike/inputs/round0_partitions.json). Development used 90 plates in twelve fields to select the 0.3446 cutoff.

Using the [training code](spike/train_phase2.py), we fit three depthwise-separable networks with a nine-feature branch. For export, the [packager](spike/package_release.py) fuses convolution and batch normalization. Together the networks have 82,707 parameters in a 338,140-byte ONNX model. Each cutout needs the local point-spread function and plate-relative catalog features.

On eleven Bamberg fields the network passed the field comparison. In a sample of 40 slow-asteroid observations it missed the retention requirement, so the combined primary test failed. Hamburg 110/111 also failed its separate test. [Amendment 905ed58](https://github.com/13fragments/plate-flaw-classifier/commit/905ed58) changed reference selection and geometry after the original plan. All three confirmation sets are retired.

## Credits and licensing

The weights and worked examples use CC BY-NC 4.0. The code uses MIT. [NOTICE](NOTICE) credits the archive partners, Gaia, and IMCCE SkyBoT. See [LICENSE](LICENSE) and the [experiment log](docs/experiments.md).

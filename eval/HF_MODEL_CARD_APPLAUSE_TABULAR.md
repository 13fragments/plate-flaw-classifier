---
license: cc-by-nc-4.0
library_name: onnx
pipeline_tag: tabular-classification
tags:
- astronomy
- astronomical-plates
- applause
- tabular-classification
- plate-flaw
- onnx
- cpu
- gbdt
model-index:
- name: plate_flaw_applause_tabular_v1
  results:
  - task:
      type: tabular-classification
      name: Recurring Gaia matches vs isolated proxy flaws
    dataset:
      name: Tartu 301 — 12 fields, 42 contributing plates, 55,795 eligible star rows and 13,537 proxy flaws
      type: custom
    metrics:
    - type: false_positive_rate
      value: 0.1477
      name: Proxy flaw pass rate at archive-matched 90% star retention across all 12 fields (vs 53.21% APPLAUSE)
    - type: false_positive_rate
      value: 0.096
      name: Proxy flaw pass rate at archive-matched 90% star retention across the 5-field Tartu subset (vs 58.30% APPLAUSE)
    - type: recall
      value: 0.9246
      name: Repeat-star retention with sampled anchors in the adaptive evaluation (24.11% flaws)
    - type: false_positive_rate
      value: 0.1446
      name: Proxy flaw pass rate under fixed cutoff 0.1959 (89.67% stars)
  - task:
      type: tabular-classification
      name: Recurring Gaia matches vs isolated proxy flaws
    dataset:
      name: Tautenburg 401 — 12 fields, 48 contributing plates, 800,399 eligible star rows and 8,768 proxy flaws
      type: custom
    metrics:
    - type: false_positive_rate
      value: 0.0995
      name: Proxy flaw pass rate at archive-matched 90% star retention across 12 fields (vs 43.15% APPLAUSE)
    - type: recall
      value: 0.9813
      name: Repeat-star retention with sampled anchors in the adaptive evaluation (22.64% flaws)
    - type: false_positive_rate
      value: 0.1461
      name: Proxy flaw pass rate under fixed cutoff 0.1959 (94.86% stars)
---

# APPLAUSE catalog classifier

`plate_flaw_applause_tabular_v1` (T2) ranks detections on [APPLAUSE DR4](https://www.plate-archive.org/cms/documentation/dr4/) plates without downloading scans. A 481 KiB ONNX model processed **16,747 detections/s** for feature calculation plus scoring on one CPU core. ONNX scoring alone ran at 159,394/s.

## Scope

Use a complete, single-exposure direct-imaging catalog (`method_code = 1`). The study compared isolated, recurring Gaia matches with isolated detections bright enough to expect a match but absent from Gaia and the reference plates. These **proxy flaws can include genuine one-time events**. Transient completeness, candidate purity, and moving-object recovery remain unknown. Avoid strong off-axis coma, prism, grating, and multi-exposure scans.

| Property | Specification |
|---|---|
| Domain | Selected APPLAUSE catalogs, with held-out tests on Tartu 301 and Tautenburg 401 |
| Format | ONNX `TreeEnsembleRegressor`, 492,802 bytes, 250 trees, depth 6, 15,250 nodes |
| One CPU core | 59.7 ms per 1,000 detections for features and scoring, excluding downloads, matching, and routing |
| Input and output | 35 catalog columns become 64 float32 features per detection. The output is a logit |
| License | CC BY-NC 4.0 for weights and sample, MIT for code. See [LICENSE](LICENSE) and [NOTICE](NOTICE) |

## Choose an operating rule

- `recall-safe`, the default, estimates a cutoff from likely stars in each file. It uses the upper quartile of their bright subset, with shrinkage toward the training value.
- `high-precision` keeps scores ≥ 0.1959. Neither mode guarantees recall or precision. On the [worked Tartu example](config.json) the two rules kept 86.21% and 61.49% of labeled stars, respectively.

Use [the CLI](classify_applause_catalog.py) with all neighboring rows and the columns in `REQUIRED_COLS`. The confirmation evaluator computed features per strip, merged overlaps, and used up to 2,500 anchors per physical plate for its adaptive cutoff. The CLI uses all anchors in each file. Separate strips get separate cutoffs. Concatenating raw strips mixes detector coordinates. The effect of those differences on confirmation metrics is unknown.

## Evaluation

We trained on Bamberg South (203–205), Bamberg North (208), and Hamburg Lippert (101). Hamburg 106 and 102 and additional Bamberg fields informed development. On Hamburg 102, mean candidate load increased 25.5%, missing the written development workload target. The separate confirmation protocol imposed no workload limit.

### Operating rules without test labels

The table describes the evaluator. Load estimates the number of isolated proxy flaws and unresolved rows surviving per usable plate. It excludes known repeat stars. Faint stars have magnitude rank ≥ 0.75 among anchors. The counts cover 42 of 48 Tartu plates and 48 of 48 Tautenburg plates.

| Archive | Rule | Stars kept | Faint stars kept | Proxy flaws passed | Mean load | 95th percentile |
|---|---|---:|---:|---:|---:|---:|
| Tartu | APPLAUSE ≥ 0.90 | 83.85% | 74.04% | 39.91% | 599.7 | 2,407.1 |
| Tartu | Adaptive T2 | 92.46% | 88.00% | 24.11% | 558.7 | 4,276.8 |
| Tartu | Fixed T2 | 89.67% | 84.33% | 14.46% | 479.9 | 2,835.1 |
| Tautenburg | APPLAUSE ≥ 0.90 | 94.81% | 94.00% | 48.76% | 1,368.8 | 3,985.6 |
| Tautenburg | Adaptive T2 | 98.13% | 97.45% | 22.64% | 1,577.6 | 4,742.7 |
| Tautenburg | Fixed T2 | 94.86% | 91.79% | 14.61% | 1,313.6 | 3,898.6 |

With adaptive T2, mean load fell 6.8% in Tartu and rose 15.3% in Tautenburg. The 95th percentile rose in both archives. Fixed T2 retained 2.21 percentage points fewer faint stars than APPLAUSE on Tautenburg.

### Ranking with labels

We chose a cutoff for each method within each archive to keep about 90% of weighted repeat-star detections. In 2,000 paired field-bootstrap draws we refit both cutoffs. The intervals refer to the ratio of proxy flaw pass rates.

| Archive | APPLAUSE | T2 | Reduction | 95% interval for T2/APPLAUSE |
|---|---:|---:|---:|---:|
| Tartu | 53.21% | 14.77% | 72.25% | 0.177–0.398 |
| Tartu, five same-archive fields within the twelve | 58.30% | 9.60% | 83.53% | 0.142–0.238 |
| Tautenburg | 43.15% | 9.95% | 76.95% | 0.149–0.311 |

When we fit cutoffs again inside each labeled field, T2 passed fewer proxy flaws in all 24 comparisons. Neither CLI mode uses those cutoffs. See [results](https://github.com/13fragments/plate-flaw-classifier/blob/main/eval/RESULTS.md) for subsampling, shared reference candidates, and audit limits.

The ONNX export differed from scikit-learn by at most 5.83 × 10⁻⁶ in logit on 131,275 precomputed feature vectors from one Tautenburg plate. No decisions changed at 0.1959. This check covers the fixed decision on those vectors only.

## Pareto visuals

![Proxy flaws passed at matched star retention](eval/pareto_cross_archive_flaws.png)
![Mean proxy flaw rates and single-core processing times](eval/pareto_cross_archive_latency.png)

Downloadable assets sit in [pareto_applause_tabular_metrics.csv](eval/pareto_applause_tabular_metrics.csv), [pareto_cross_archive_flaws.svg](eval/pareto_cross_archive_flaws.svg), and [pareto_cross_archive_latency.svg](eval/pareto_cross_archive_latency.svg).

## Usage

### Standalone CLI (`uv run`, zero install)

```bash
# Score the 5,429-row worked example from an empty directory
uv run https://huggingface.co/13fragments/plate-flaw-applause-tabular/resolve/main/classify_applause_catalog.py --example --json

# Score local APPLAUSE DR4 CSV, TSV, or NPZ plate catalogs with recall-safe adaptation
uv run https://huggingface.co/13fragments/plate-flaw-applause-tabular/resolve/main/classify_applause_catalog.py ./catalogs/ --mode recall-safe --out predictions.csv

# Use a fixed cutoff instead of estimating a cutoff per file
uv run https://huggingface.co/13fragments/plate-flaw-applause-tabular/resolve/main/classify_applause_catalog.py plate.csv --mode high-precision --json
```

### Direct ONNX Runtime (Python)

```python
import onnxruntime as ort

sess = ort.InferenceSession("plate_flaw_applause_tabular_v1.onnx", providers=["CPUExecutionProvider"])
# features: float32 (N, 64) computed via compute_t2_features() in classify_applause_catalog.py
logits = sess.run(["logit"], {"features": features})[0].ravel()
keep = logits >= 0.1959  # or use compute_plate_threshold() for recall-safe mode
```

## Sources and citation

[Zenodo v2.0.0](https://doi.org/10.5281/zenodo.25651874) includes this model and the [Bamberg pixel classifier](https://huggingface.co/13fragments/plate-flaw-classifier). See [provenance](https://github.com/13fragments/plate-flaw-classifier/blob/main/PROVENANCE.md), [citation metadata](CITATION.cff), and the [DOI for all versions](https://doi.org/10.5281/zenodo.25520965).

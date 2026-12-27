# plate-flaw-classifier

Two CPU classifiers rank detections on [APPLAUSE DR4](https://www.plate-archive.org/cms/documentation/dr4/) photographic plates. The catalog model (T2) uses measurements the archive has already extracted. The Bamberg model (CNN) also needs image cutouts and a local estimate of the shape of a star.

**Use these scores for triage.** For the catalog test, we started with isolated detections. Recurring Gaia matches formed one group. In the other, we put detections bright enough to expect a repeat but absent from Gaia and nearby reference exposures. A genuine one-time outburst can earn this *proxy flaw* label. Neither study measures transient completeness or the purity of a candidate list.

## Choose a model

| Property | `plate_flaw_applause_tabular_v1` | `plate_flaw_bamberg_v1` |
|---|---|---|
| Domain | APPLAUSE DR4 direct, single exposures. Held-out tests on selected Tartu and Tautenburg fields | Bamberg Southern Sky Patrol 203, 204, and 205 only |
| ONNX | 481 KiB, 250 trees | 330 KiB, 82,707 parameters |
| One CPU core | 16,747 detections/s for features plus scoring, 159,394/s for scoring alone | 2,753 cutouts/s including normalization |
| Input and cutoff | Full catalog, 64 derived features. Adaptive `recall-safe` or fixed `high-precision` at 0.1959 | 32 × 32 cutout, local PSF grid, and nine standardized measurements. Fixed at 0.3446 |
| License | CC BY-NC 4.0 for weights and samples, MIT for code | Same terms |

Both models require direct imaging (`method_code = 1`). Avoid prism, grating, multi-exposure, and strong off-axis coma fields. Neither model has demonstrated reliable moving-object recovery. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for terms and credits.

## Run on CPU

With [uv](https://docs.astral.sh/uv/), run either command from an empty directory. Each downloads the corresponding model and a worked example. These examples come from retired tests. Keep them out of calibration and new evaluations.

```bash
uv run https://huggingface.co/13fragments/plate-flaw-applause-tabular/resolve/main/classify_applause_catalog.py --example --json
uv run https://huggingface.co/13fragments/plate-flaw-classifier/resolve/main/classify_plates.py --example --json
```

From a local checkout, supply one complete catalog in a single detector coordinate system, or a prepared Bamberg bundle.

```bash
uv run classify_applause_catalog.py exposure001.csv --mode recall-safe --out predictions.csv
uv run classify_applause_catalog.py exposure001.csv --mode high-precision --json
uv run classify_plates.py bamberg.npz --threshold 0.3446 --json
```

Supply the 35 columns in [`REQUIRED_COLS`](classify_applause_catalog.py) and include neighboring detections. By default the tabular CLI sets one threshold per file using all its anchors. Concatenating raw strips corrupts the neighbor search.

For Tautenburg, the evaluator computed features per strip before merging overlaps. It then sampled up to 2,500 anchors per physical plate to set a single threshold. See [the operating rules](PROVENANCE.md) before comparing a CLI run with these results.

## What the catalog test measured

**Ranking.** In each archive we used labeled repeat stars to set a cutoff for each method at about 90% retention. Entries show the fraction of proxy flaws that passed. Paired 95% field-bootstrap intervals apply to the pass-rate ratio.

| Held-out archive | Plates contributing | APPLAUSE | T2 | Relative reduction | T2/APPLAUSE ratio, 95% CI |
|---|---:|---:|---:|---:|---:|
| Tartu 301 | 42/48 | 53.21% | 14.77% | 72.25% | 0.177–0.398 |
| Tautenburg 401 | 48/48 | 43.15% | 9.95% | 76.95% | 0.149–0.311 |

Refitting both cutoffs inside each labeled field gave T2 a lower proxy flaw rate in **24 of 24 fields**. That count depends on having labels for each field. It cannot tell you how often the default settings would win.

**Without labels.** We compared the adaptive and fixed rules with APPLAUSE `model_prediction >= 0.90`. Load estimates the number of retained isolated proxy flaws plus unresolved detections per usable plate. It excludes known repeat stars and does not measure reviewer time.

| Archive | Rule | Stars kept | Faint stars kept | Proxy flaws passed | Mean load | 95th percentile |
|---|---|---:|---:|---:|---:|---:|
| Tartu | APPLAUSE ≥ 0.90 | 83.85% | 74.04% | 39.91% | 599.7 | 2,407.1 |
| Tartu | Adaptive T2 | 92.46% | 88.00% | 24.11% | 558.7 | 4,276.8 |
| Tartu | Fixed T2 | 89.67% | 84.33% | 14.46% | 479.9 | 2,835.1 |
| Tautenburg | APPLAUSE ≥ 0.90 | 94.81% | 94.00% | 48.76% | 1,368.8 | 3,985.6 |
| Tautenburg | Adaptive T2 | 98.13% | 97.45% | 22.64% | 1,577.6 | 4,742.7 |
| Tautenburg | Fixed T2 | 94.86% | 91.79% | 14.61% | 1,313.6 | 3,898.6 |

Adaptive T2 kept more repeat stars in both archives. Mean load fell 6.8% in Tartu and rose 15.3% in Tautenburg, while the 95th percentile rose in both. At the fixed cutoff, Tautenburg lost 2.21 percentage points of faint-star retention relative to APPLAUSE. Neither mode guarantees recall or precision. On the [worked Tartu plate](config_applause_tabular.json), the adaptive and fixed rules kept 86.21% and 61.49% of labeled stars.

For sampling details, reference checks, simpler models, and the missed development workload target, see [evaluation results](eval/RESULTS.md). Compare rankings at matched retention in the first figure and the fixed and adaptive rules in the second. Timing covers feature calculation and scoring only.

![Proxy flaw pass rates at matched star retention](eval/pareto_cross_archive_flaws.png)
![Proxy flaw pass rates and single-core processing time](eval/pareto_cross_archive_latency.png)

Download [catalog metrics](eval/pareto_applause_tabular_metrics.csv), [archive comparisons](eval/pareto_cross_archive_flaws.svg), or [latency comparisons](eval/pareto_cross_archive_latency.svg).

## Where the Bamberg CNN failed

**The combined primary test failed.** In 11 Bamberg fields (100 plates), the locked CNN kept 93.31% of labeled stars and passed 7.12% of proxy flaws. A single-cutout CNN kept 91.05% and passed 12.06%. APPLAUSE at 0.90 kept 74.25% and passed 32.95%.

Bamberg labels omitted the catalog study's brightness cut. To pass the combined test, the CNN also had to preserve slow asteroids. For predicted trails shorter than 1.5 pixels it kept 37/40 versus 38/40 for the single-cutout CNN. Its one-sided 95% lower bound was −10.26 percentage points, below the required −3. A supplementary result of 158/171 below 5 pixels cannot establish safety for transients. In Hamburg 110 and 111 the locked CNN retained only 38.74% of stars.

See [Bamberg metrics](eval/pareto_metrics.csv), [size comparisons](eval/pareto_flaws_vs_size.svg), and [latency comparisons](eval/pareto_flaws_vs_latency.svg).

## Release and citation

[Zenodo v2.0.0](https://doi.org/10.5281/zenodo.25651874) archives both classifiers, their inference scripts, examples, and aggregate results. [v1.0.0](https://doi.org/10.5281/zenodo.25520966) covers the Bamberg CNN. The later [candidate ranker](rank_applause_candidates.py) and [blink comparator](space/) are exploratory development work outside v2.0.0. This documentation revision leaves the archived weights and results unchanged.

- [Provenance and reproduction limits](PROVENANCE.md), [experiment log](docs/experiments.md), and [checksums](SHA256SUMS)
- [Catalog model card](eval/HF_MODEL_CARD_APPLAUSE_TABULAR.md) and [Bamberg model card](eval/HF_MODEL_CARD.md)
- [Research post](docs/research_post.md) and [evidence ledger](docs/blog_evidence_ledger.md)
- [Citation metadata](CITATION.cff), [revised Zenodo description](docs/zenodo_description.md), and [DOI for all versions](https://doi.org/10.5281/zenodo.25520965)

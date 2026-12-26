---
license: cc-by-nc-4.0
library_name: onnx
pipeline_tag: tabular-classification
tags:
- astronomy
- astronomical-plates
- applause
- tabular-classification
- transient-detection
- plate-flaw
- onnx
- cpu
- gbdt
model-index:
- name: plate_flaw_applause_tabular_v1
  results:
  - task:
      type: tabular-classification
      name: Cross-archive glass-plate star vs flaw classification (zero pixels)
    dataset:
      name: Sealed Confirmation 301 — 12 unseen Tartu Old Observatory fields (48 plates, 55,795 stars, 13,537 flaws)
      type: custom
    metrics:
    - type: false_positive_rate
      value: 0.1477
      name: Matched-90% flaw pass rate across all 12 fields (vs 53.21% APPLAUSE)
    - type: false_positive_rate
      value: 0.096
      name: Matched-90% flaw pass rate across 5 pure native fields (vs 58.30% APPLAUSE)
    - type: recall
      value: 0.9246
      name: Star recall under zero-label recall-safe mode (24.11% flaws)
    - type: false_positive_rate
      value: 0.1446
      name: Flaw pass rate under high-precision fixed cutoff 0.1959 (89.67% stars)
  - task:
      type: tabular-classification
      name: Cross-archive glass-plate star vs flaw classification (zero pixels)
    dataset:
      name: Sealed Confirmation 401 — 12 unseen Tautenburg 2m Schmidt 5-strip fields (48 plates, 800,399 stars, 8,768 flaws)
      type: custom
    metrics:
    - type: false_positive_rate
      value: 0.0995
      name: Matched-90% flaw pass rate across 12 native 5-strip fields (vs 43.15% APPLAUSE)
    - type: recall
      value: 0.9813
      name: Star recall under zero-label recall-safe mode (22.64% flaws)
    - type: false_positive_rate
      value: 0.1461
      name: Flaw pass rate under high-precision fixed cutoff 0.1959 (94.86% stars)
---

# plate-flaw-applause-tabular (`plate_flaw_applause_tabular_v1`)

A `481 KB` zero-pixel ONNX tree classifier (`250` trees, `15,250` nodes) separates stars from dust and scratches across [APPLAUSE DR4](https://www.plate-archive.org/) observatories. It needs no FITS image downloads and ships as a pickle-free `ai.onnx.ml.TreeEnsembleRegressor`.

On one CPU core, it runs end-to-end at **`16,747` candidates/s** (`59.7 ms` per 1,000 candidates), including 64-feature extraction (`159,394`/s score-only). Singleton and batch scores match with `0.0` drift. Across `131,275` detections, max logit difference against the frozen `scikit-learn` artifact is `5.83e-6` with `0` flips.

Weights and the worked sample use **CC BY-NC 4.0**, matching ESA [Gaia DR3](https://gea.esac.esa.int/archive/) CC BY-NC 3.0 IGO. Code uses MIT. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

```bash
uv run https://huggingface.co/13fragments/plate-flaw-applause-tabular/resolve/main/classify_applause_catalog.py --example --json
```

## Scope

This model screens point-source stars from plate flaws on APPLAUSE DR4 direct-imaging single-exposure catalogs (`method_code = 1`). Sealed validation spans a `16x` pixel-scale range (`0.514` to `8.63 "/px`) and `~8` magnitudes of depth (`11.7` to `19.6` mag).

Four cases sit out of scope. First, trailed moving objects (`>= 5` px streak) diverge from the circular local star locus and need a dedicated moving-object model. Second, objective-prism, grating, and multi-exposure plates (`method_code != 1`) lack a single-point stellar locus. Third, parabolic reflector plates with strong off-axis coma are excluded after archive `103` (Hamburg 1m-Spiegel) dropped to `27.1%` usable plate area. Fourth, non-APPLAUSE tables without the 35 SExtractor source columns in [config.json](config.json) are unsupported. Compute features on the full physical plate, or per solved strip before cross-strip deduplication.

## Capability matrix

| Dimension | Specification |
|---|---|
| Target domain | Cross-archive point-source star vs flaw on APPLAUSE DR4 direct-imaging catalogs (zero FITS pixels) |
| Size and format | `481 KB` (`492,802` bytes) pickle-free ONNX `TreeEnsembleRegressor` (`250` trees, `max_depth = 6`, `15,250` nodes) |
| Measured 1-core CPU speed | `16,747` candidates/s (`59.7 ms`/1k) end-to-end incl. 64 features; `159,394` candidates/s score-only |
| Input and operating modes | `64` strictly dimensionless plate-relative features; `recall-safe` (default shrunk upper-mode) or `high-precision` (`>= 0.1959`) |
| License and attribution | Weights and worked sample: **CC BY-NC 4.0** (Gaia DR3 + APPLAUSE DR4 credits in `NOTICE`); code: **MIT** |

## Sealed observatory confirmation

Training used Bamberg South (`203/204/205`), Bamberg North (`208`), and Hamburg Lippert (`101`). Development calibration ran on unseen Hamburg AG (`106`), Hamburg Grosser Schmidt (`102`), and Bamberg `dev_expanded`. We then froze all weights and cutoffs before a single-use sealed test on **Tartu Old Observatory (`301`)** and **Tautenburg 2m Schmidt (`401`, 5 overlapping strips per plate)**. Full metrics and confidence intervals live in [eval/RESULTS.md](eval/RESULTS.md) and [PROVENANCE.md](PROVENANCE.md).

### Single-use sealed confirmation (`24/24` field wins, verdict `PASS_PORTABLE_APPLAUSE`)

| Sealed observatory | Usable fields (plates) | Contam | Matched-90% flaws (`T2` vs `APPLAUSE`) | `APPLAUSE >= 0.9` (star / faint / flaw) | `recall-safe` mode (PRIMARY) | `high-precision` (`>= 0.1959`) | Wins |
|---|---|---:|---|---|---|---|---:|
| **`301` Tartu** (all `12` fields) | `12/12` (`42/48`) | `0.02%` | **`14.8%`** vs `53.2%` (**`-72.3%`**, CI `[0.177, 0.398]`) | `83.9%` / `74.0%` / `39.9%` | **`92.5%` / `88.0%` / `24.1%`** | `89.7%` / `84.3%` / `14.5%` | **`12/12`** |
| **`301` Tartu** (`5` pure native) | `5/5` (`18/20`) | `0.04%` | **`9.6%`** vs `58.3%` (**`-83.5%`**, CI `[0.142, 0.238]`) | `81.4%` / `72.2%` / `40.5%` | **`92.5%` / `89.0%` / `13.0%`** | `89.0%` / `84.2%` / `8.9%` | **`5/5`** |
| **`401` Tautenburg** (`5`-strip) | `12/12` (`48/48`, `239` strips) | `1.46%` | **`10.0%`** vs `43.2%` (**`-77.0%`**, CI `[0.149, 0.311]`) | `94.8%` / `94.0%` / `48.8%` | **`98.1%` / `97.5%` / `22.6%`** | `94.9%` / `91.8%` / `14.6%` | **`12/12`** |

Equal-archive sealed star retention under `recall-safe` mode reached `95.29%`, clearing the `>= 90%` gate.

The two presets trade recall protection against candidate volume. `recall-safe` shifts each plate's cutoff from its bright unsupervised anchors (`tau_p = 0.1959 + 0.50 * (mu_p - 5.1125)`). It protects recall on dust-heavy or shifted plates (`91.2%` on `106`, `92.5%` on `301`, `98.1%` on `401`). On deep Tautenburg `401`, that `98.1%` recall passes slightly more `OPEN` candidates than APPLAUSE (`1,578` vs `1,369` ops per plate). Fixed `high-precision` (`>= 0.1959`) matches APPLAUSE star recall on `401` (`94.9%` vs `94.8%`), cuts flaws by `70.0%` (`14.6%` vs `48.8%`), and lowers total ops to `1,314`.

### Unseen development transfer archives

| Development set | `APPLAUSE` (90%) | `T0_bamberg` (22f) | `T1_multi` (9r) | `plate_flaw_applause_tabular_v1` | Reduction vs `APPLAUSE` (95% CI) |
|---|---:|---:|---:|---:|---|
| `106` Hamburg AG (`8` dust-heavy fields) | `61.8%` | `56.3%` | `53.8%` | **`33.1%`** | **`-46.5%`** (`[0.420, 0.737]`) |
| `102` Hamburg Gr. Schmidt (`8` deep fields) | `49.7%` | `19.8%` | `18.5%` | **`9.4%`** | **`-81.2%`** (`[0.150, 0.276]`) |
| Bamberg `dev_expanded` (`12` fields, `90` pl) | `37.4%` | `9.7%` | `19.7%` | **`6.7%`** | **`-82.1%`** (`[0.156, 0.200]`) |

## Pareto visuals

![Cross-archive matched-90% flaw pass rate](eval/pareto_cross_archive_flaws.png)
![Sealed observatory accuracy vs single-core CPU latency](eval/pareto_cross_archive_latency.png)

Downloadable assets sit in [pareto_applause_tabular_metrics.csv](eval/pareto_applause_tabular_metrics.csv), [pareto_cross_archive_flaws.svg](eval/pareto_cross_archive_flaws.svg), and [pareto_cross_archive_latency.svg](eval/pareto_cross_archive_latency.svg).

## Usage

### Standalone CLI (`uv run`, zero install)

```bash
# Score the real 5,429-source sealed Tartu 301 plate (p50045) from any empty folder
uv run https://huggingface.co/13fragments/plate-flaw-applause-tabular/resolve/main/classify_applause_catalog.py --example --json

# Score local APPLAUSE DR4 CSV, TSV, or NPZ plate catalogs with recall-safe adaptation
uv run https://huggingface.co/13fragments/plate-flaw-applause-tabular/resolve/main/classify_applause_catalog.py ./catalogs/ --mode recall-safe --out predictions.csv

# Use the fixed 0.1959 cutoff for lowest flaw and OPEN workload on standard-contrast archives
uv run https://huggingface.co/13fragments/plate-flaw-applause-tabular/resolve/main/classify_applause_catalog.py plate.csv --mode high-precision --json
```

### Direct ONNX Runtime (Python)

```python
import onnxruntime as ort

sess = ort.InferenceSession("plate_flaw_applause_tabular_v1.onnx", providers=["CPUExecutionProvider"])
# features: float32 (N, 64) computed via compute_t2_features() in classify_applause_catalog.py
logits = sess.run(["logit"], {"features": features})[0].ravel()
is_star = logits >= 0.1959  # or use compute_plate_threshold() for recall-safe mode
```

## Related models and sources

For Bamberg Southern Sky Patrol cutouts, see the `338 KB` pixel specialist [13fragments/plate-flaw-classifier](https://huggingface.co/13fragments/plate-flaw-classifier) (`5.5%` matched-90% flaws on Bamberg).

Training scripts, feature code, and sealed confirmation logs live on GitHub at [13fragments/plate-flaw-classifier](https://github.com/13fragments/plate-flaw-classifier). The Zenodo archive uses concept DOI [doi:10.5281/zenodo.25520965](https://doi.org/10.5281/zenodo.25520965) (`v2.0.0` is [doi:10.5281/zenodo.25651874](https://doi.org/10.5281/zenodo.25651874), metadata in [CITATION.cff](CITATION.cff)). Data attributions for Gaia DR3, APPLAUSE DR4, and SkyBoT appear in [NOTICE](NOTICE).

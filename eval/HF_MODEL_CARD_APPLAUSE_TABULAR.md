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

A `481 KB` zero-pixel ONNX gradient-boosted tree classifier (`250` trees, `15,250` nodes, pickle-free `ai.onnx.ml.TreeEnsembleRegressor`) that separates stars from dust, scratches, and emulsion flaws across multiple digitized photographic glass-plate observatories in [APPLAUSE DR4](https://www.plate-archive.org/) without downloading FITS images.

Runs end-to-end at **`16,747` candidates/s** (`59.7 ms` per 1,000 candidates) on **1 CPU core** including 64-feature extraction (`159,394` candidates/s score-only), with bit-exact singleton-vs-batch parity (`0.0` drift), `5.83e-6` max logit difference, and `0` classification flips across `131,275` detections relative to the frozen `scikit-learn` training artifact. Licensed under **CC BY-NC 4.0** (matching ESA [Gaia DR3](https://gea.esac.esa.int/archive/) CC BY-NC 3.0 IGO; code under MIT; see [LICENSE](LICENSE) and [NOTICE](NOTICE)).

```bash
uv run https://huggingface.co/13fragments/plate-flaw-applause-tabular/resolve/main/classify_applause_catalog.py --example --json
```

## Scope

- **In scope:** Catalog-only point-source star vs dust/scratch/emulsion flaw classification on direct-imaging single-exposure glass plates (`method_code = 1`) in **APPLAUSE DR4**, validated across a `16x` pixel-scale span (`0.514` to `8.63 "/px`) and `~8` magnitudes of depth (`11.7` to `19.6` mag) without image downloads.
- **Out of scope:**
  - **Trailed moving objects (`>= 5` px streak):** circular local star morphology rejects elongated streaks; a separate moving-object specialist is needed.
  - **Non-direct or multi-exposure plates (`method_code != 1`):** objective-prism, grating, and multi-exposure plates do not share a single-point stellar locus.
  - **Strong off-axis parabolic coma:** excluded archive `103` (Hamburg 1m-Spiegel), where off-axis coma reduced usable plate area to `27.1%`.
  - **Non-APPLAUSE catalogs:** requires the 35 SExtractor source columns listed in [config.json](config.json) (computed on the full physical plate or per solved strip before strip-overlap deduplication).

## Capability matrix

| Dimension | Specification |
|---|---|
| Target domain | Cross-archive point-source star vs flaw on APPLAUSE DR4 direct-imaging catalogs (zero FITS pixels) |
| Size and format | `481 KB` (`492,802` bytes) pickle-free ONNX `TreeEnsembleRegressor` (`250` trees, `max_depth = 6`, `15,250` nodes) |
| Measured 1-core CPU speed | `16,747` candidates/s (`59.7 ms`/1k) end-to-end incl. 64 features; `159,394` candidates/s score-only |
| Input and operating modes | `64` strictly dimensionless plate-relative features; `recall-safe` (default shrunk upper-mode) or `high-precision` (`>= 0.1959`) |
| License and attribution | Weights and worked sample: **CC BY-NC 4.0** (Gaia DR3 + APPLAUSE DR4 credits in `NOTICE`); code: **MIT** |

## Sealed observatory confirmation

Trained on Bamberg South (`203/204/205`), Bamberg North (`208`), and Hamburg Lippert (`101`), calibrated on unseen Hamburg AG (`106`), Hamburg Grosser Schmidt (`102`), and Bamberg `dev_expanded`, then frozen before a single-use sealed test on two unseen observatories: **Tartu Old Observatory (`301`)** and **Tautenburg 2m Schmidt (`401`, 5 overlapping strips/plate)**. Full metrics and confidence intervals live in [eval/RESULTS.md](eval/RESULTS.md) and [PROVENANCE.md](PROVENANCE.md).

### Single-use sealed confirmation (`24/24` field wins, verdict `PASS_PORTABLE_APPLAUSE`)

| Sealed observatory | Usable fields (plates) | Contam | Matched-90% flaws (`T2` vs `APPLAUSE`) | `APPLAUSE >= 0.9` (star / faint / flaw) | `recall-safe` mode (PRIMARY) | `high-precision` (`>= 0.1959`) | Wins |
|---|---|---:|---|---|---|---|---:|
| **`301` Tartu** (all `12` fields) | `12/12` (`42/48`) | `0.02%` | **`14.8%`** vs `53.2%` (**`-72.3%`**, CI `[0.177, 0.398]`) | `83.9%` / `74.0%` / `39.9%` | **`92.5%` / `88.0%` / `24.1%`** | `89.7%` / `84.3%` / `14.5%` | **`12/12`** |
| **`301` Tartu** (`5` pure native) | `5/5` (`18/20`) | `0.04%` | **`9.6%`** vs `58.3%` (**`-83.5%`**, CI `[0.142, 0.238]`) | `81.4%` / `72.2%` / `40.5%` | **`92.5%` / `89.0%` / `13.0%`** | `89.0%` / `84.2%` / `8.9%` | **`5/5`** |
| **`401` Tautenburg** (`5`-strip) | `12/12` (`48/48`, `239` strips) | `1.46%` | **`10.0%`** vs `43.2%` (**`-77.0%`**, CI `[0.149, 0.311]`) | `94.8%` / `94.0%` / `48.8%` | **`98.1%` / `97.5%` / `22.6%`** | `94.9%` / `91.8%` / `14.6%` | **`12/12`** |

- **Equal-archive sealed star retention (`recall-safe`):** `95.29%` (clearing the `>= 90%` gate).
- **Choosing between presets:** `recall-safe` anchors each plate's cutoff to its bright unsupervised stellar locus (`tau_p = 0.1959 + 0.50 * (mu_p - 5.1125)`), protecting star recall on dust-heavy or shifted plates (`91.2%` on `106`, `92.5%` on `301`, `98.1%` on `401`). On deep Tautenburg `401`, its `98.1%` recall passes slightly more `OPEN` candidates than APPLAUSE (`1,578` vs `1,369` ops/plate), whereas `high-precision` (`>= 0.1959`) matches APPLAUSE star recall (`94.9%` vs `94.8%`) while cutting flaws `-70.0%` (`14.6%` vs `48.8%`) and reducing total ops (`1,314` vs `1,369`).

### Unseen development transfer archives

| Development set | `APPLAUSE` (90%) | `T0_bamberg` (22f) | `T1_multi` (9r) | `plate_flaw_applause_tabular_v1` | Reduction vs `APPLAUSE` (95% CI) |
|---|---:|---:|---:|---:|---|
| `106` Hamburg AG (`8` dust-heavy fields) | `61.8%` | `56.3%` | `53.8%` | **`33.1%`** | **`-46.5%`** (`[0.420, 0.737]`) |
| `102` Hamburg Gr. Schmidt (`8` deep fields) | `49.7%` | `19.8%` | `18.5%` | **`9.4%`** | **`-81.2%`** (`[0.150, 0.276]`) |
| Bamberg `dev_expanded` (`12` fields, `90` pl) | `37.4%` | `9.7%` | `19.7%` | **`6.7%`** | **`-82.1%`** (`[0.156, 0.200]`) |

## Pareto visuals

![Cross-archive matched-90% flaw pass rate](eval/pareto_cross_archive_flaws.png)
![Sealed observatory accuracy vs single-core CPU latency](eval/pareto_cross_archive_latency.png)

Downloadable assets: [pareto_applause_tabular_metrics.csv](eval/pareto_applause_tabular_metrics.csv) | [pareto_cross_archive_flaws.svg](eval/pareto_cross_archive_flaws.svg) | [pareto_cross_archive_latency.svg](eval/pareto_cross_archive_latency.svg).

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

- Bamberg pixel-cutout specialist (`338 KB` ONNX CNN, `5.5%` matched-90% flaws on Bamberg): [13fragments/plate-flaw-classifier](https://huggingface.co/13fragments/plate-flaw-classifier)
- GitHub repository (feature pipeline, training code, sealed confirmation scripts, experiment log): [13fragments/plate-flaw-classifier](https://github.com/13fragments/plate-flaw-classifier)
- Zenodo archive (all versions): [doi:10.5281/zenodo.25520965](https://doi.org/10.5281/zenodo.25520965) ([CITATION.cff](CITATION.cff))
- Data attributions: [NOTICE](NOTICE) (Gaia DR3 ESA/DPAC, APPLAUSE DR4, SkyBoT IMCCE)

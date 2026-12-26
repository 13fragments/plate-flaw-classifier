# plate-flaw-classifier

Two lightweight CPU-first ONNX classifiers that separate static stars from dust, scratches, and emulsion flaws on digitized historical glass plates from [APPLAUSE DR4](https://www.plate-archive.org/):

1. **`plate_flaw_applause_tabular_v1` (`481 KB` ONNX, zero pixels):** works across APPLAUSE DR4 direct-imaging archives without downloading FITS scans. Runs at **`16,747` candidates/s** (`59.7 ms`/1k) on 1 CPU core (`159,394`/s score-only), cutting matched-90% flaws by **`72.3%`** on sealed Tartu (`301`) and **`77.0%`** on sealed 5-strip Tautenburg (`401`) (`24/24` field wins).
2. **`plate_flaw_bamberg_v1` (`338 KB` ONNX, `82,707`-param CNN):** plate-aware pixel specialist frozen at `v1.0.0` for **Bamberg Southern Sky Patrol** (`203/204/205`, 1963 to 1976). Runs at **`2,753` cutouts/s** (`363 ms`/1k) on 1 CPU core, cutting flaws **`40.9%`** vs single-cutout CNN and **`78.4%`** to **`86.2%`** vs APPLAUSE on 11 sealed Bamberg fields.

Model weights and worked samples are licensed under **CC BY-NC 4.0** (preserving compatibility with ESA [Gaia DR3](https://gea.esac.esa.int/archive/) CC BY-NC 3.0 IGO; see [LICENSE](LICENSE) and [NOTICE](NOTICE)). Inference and training scripts are licensed under **MIT**.

## Which model to use

| Model | Input | Validated archives | Size (ONNX) | 1-core CPU speed | Sealed matched-90% flaws |
|---|---|---|---|---|---|
| **`plate_flaw_applause_tabular_v1`** | APPLAUSE DR4 catalog only (zero pixels) | Cross-archive (`203–205`, `208`, `101`, `106`, `102`, sealed `301`, `401`) | `481 KB` (`250` trees) | `16,747` cand/s (`59.7 ms`/1k) | `14.8%` Tartu (`-72.3%`), `10.0%` Tautenburg (`-77.0%`) |
| **`plate_flaw_bamberg_v1`** | `32x32` cutout + `6x6x5` local PSF grid + 9 z-scores | Bamberg South only (`203`, `204`, `205`) | `338 KB` (`82.7k` params) | `2,753` cut/s (`363 ms`/1k) | `5.5%` Bamberg (`-89.3%` vs APPLAUSE) |

## Quickstart (zero install)

Both CLIs run from any empty directory on CPU via [uv](https://docs.astral.sh/uv/) (no PyTorch or scikit-learn required) using real `< 1 MB` sealed samples:

```bash
# 1. Cross-archive catalog classifier (zero FITS pixels, real 5,429-source Tartu 301 plate)
uv run https://huggingface.co/13fragments/plate-flaw-applause-tabular/resolve/main/classify_applause_catalog.py --example --json

# 2. Bamberg Southern Sky Patrol pixel specialist (real 200-cutout Confirmation A sample)
uv run https://huggingface.co/13fragments/plate-flaw-classifier/resolve/main/classify_plates.py --example --json
```

Or locally inside this checkout:

```bash
uv run classify_applause_catalog.py --example --json
uv run classify_applause_catalog.py plate_catalog.csv --mode recall-safe --out predictions.csv
uv run classify_plates.py --example --json
```

## Scope

- **In scope (`plate_flaw_applause_tabular_v1`):** Static and point-source star vs flaw screening on APPLAUSE DR4 direct-imaging single-exposure catalogs (`method_code = 1`) across telescopes spanning `0.514` to `8.63 "/px` and `11.7` to `19.6` mag, with zero FITS downloads.
- **In scope (`plate_flaw_bamberg_v1`):** Static and point-source transients (`< 5` px trail) on Bamberg Southern Sky Patrol (`203`, `204`, `205`) when pixel cutouts and per-plate local PSF grids are available.
- **Out of scope (both models):**
  - **Trailed moving objects (`>= 5` px streak):** circular local PSF morphology drops recall on streaks (`77.6%` at `5`–`8` px, `60.3%` at `>= 8` px on Bamberg); a 32-plate real-trail pilot (`docs/experiments.md`) also confirmed that single-plate streak search on coarse `3.55 "/px` Bamberg plates leaves `363` non-Gaia false streaks/plate without static-sky subtraction.
  - **Non-direct plates (`method_code != 1`):** objective-prism, grating, and multi-exposure plates.
  - **Parabolic reflectors with severe off-axis coma:** archive `103` (Hamburg 1m-Spiegel) was excluded (`27.1%` usable plate area).
  - **Zero-shot non-Bamberg pixels (`plate_flaw_bamberg_v1`):** failed on Hamburg `110/111` (`38.7%` star recall at Bamberg's cutoff); use `plate_flaw_applause_tabular_v1` outside Bamberg South.

## Capability matrix

| Dimension | `plate_flaw_applause_tabular_v1` | `plate_flaw_bamberg_v1` (frozen `v1.0.0`) |
|---|---|---|
| Target domain | Cross-archive APPLAUSE DR4 direct-imaging catalogs | Bamberg Southern Sky Patrol (`18,566` solved plates) |
| Size and format | `481 KB` ONNX `TreeEnsembleRegressor` (`250` trees, `15,250` nodes) | `338 KB` fused ONNX (`82,707` params), `401 KB` PyTorch |
| Measured 1-core CPU speed | `16,747` cand/s (`59.7 ms`/1k) e2e; `159,394`/s score-only | `2,753` cut/s (`363 ms`/1k) ONNX; `1,880`/s PyTorch fused |
| Input and operating point | `64` dimensionless features; `recall-safe` (default) or `high-precision` (`>= 0.1959`) | `[cutout, psf, diff]` (`3x32x32`) + `9` z-scores; locked `>= 0.3446` |
| License and attribution | Weights and samples: **CC BY-NC 4.0** (Gaia DR3 + APPLAUSE DR4 in `NOTICE`); code: **MIT** | Same (**CC BY-NC 4.0** weights / **MIT** code) |

## Sealed confirmation results

All headline figures come from single-use sealed confirmation sets scored once after freezing weights and operating rules. Full confidence intervals and audit traces live in [eval/RESULTS.md](eval/RESULTS.md) and [docs/experiments.md](docs/experiments.md).

### Cycle 2 sealed observatories (`plate_flaw_applause_tabular_v1`, zero pixels, `24/24` wins)

| Sealed archive | Usable fields (plates) | Contam | Matched-90% flaws (`T2` vs `APPLAUSE`) | `APPLAUSE >= 0.9` (star / faint / flaw) | `recall-safe` (PRIMARY) | `high-precision` (`>= 0.1959`) |
|---|---|---:|---|---|---|---|
| **`301` Tartu** (all `12` fields) | `12/12` (`42/48`) | `0.02%` | **`14.8%`** vs `53.2%` (**`-72.3%`**, CI `[0.177, 0.398]`) | `83.9%` / `74.0%` / `39.9%` | **`92.5%` / `88.0%` / `24.1%`** | `89.7%` / `84.3%` / `14.5%` |
| **`301` Tartu** (`5` pure native) | `5/5` (`18/20`) | `0.04%` | **`9.6%`** vs `58.3%` (**`-83.5%`**, CI `[0.142, 0.238]`) | `81.4%` / `72.2%` / `40.5%` | **`92.5%` / `89.0%` / `13.0%`** | `89.0%` / `84.2%` / `8.9%` |
| **`401` Tautenburg** (`5`-strip) | `12/12` (`48/48`, `239` strips) | `1.46%` | **`10.0%`** vs `43.2%` (**`-77.0%`**, CI `[0.149, 0.311]`) | `94.8%` / `94.0%` / `48.8%` | **`98.1%` / `97.5%` / `22.6%`** | `94.9%` / `91.8%` / `14.6%` |

- Unseen development archives (matched-90% vs APPLAUSE): `106` Hamburg AG (`33.1%` vs `61.8%`, `-46.5%`), `102` Hamburg Grosser Schmidt (`9.4%` vs `49.7%`, `-81.2%`), Bamberg `dev_expanded` (`6.7%` vs `37.4%`, `-82.1%`).

![Cross-archive matched-90% flaw pass rate](eval/pareto_cross_archive_flaws.png)
![Sealed observatory accuracy vs single-core CPU latency](eval/pareto_cross_archive_latency.png)

Downloadable cross-archive assets: [pareto_applause_tabular_metrics.csv](eval/pareto_applause_tabular_metrics.csv) | [pareto_cross_archive_flaws.svg](eval/pareto_cross_archive_flaws.svg) | [pareto_cross_archive_latency.svg](eval/pareto_cross_archive_latency.svg).

### Phase 3 sealed Bamberg confirmation (`plate_flaw_bamberg_v1`, `11` fields, `100` plates, `76,068` flaws)

| Classifier (locked dev cutoff) | Stars kept | `iso20` flaws passed (`76,068`) | vs `plate_flaw_bamberg_v1` |
|---|---|---|---|
| APPLAUSE at `0.9` | `74.25%` | `25,065` (`32.95%`) | `-78.4%` flaws, `+19.1 pp` more stars |
| APPLAUSE matched-90% | `90.00%` | `39,158` (`51.48%`) | `-86.2%` flaws, `+3.3 pp` more stars |
| `frozen_second` (`78.8k`, 1-cutout, dev-90%) | `91.05%` | `9,171` (`12.06%`) | `-40.9%` flaws (`CI [0.538, 0.663]`), `+2.3 pp` more stars |
| **`plate_flaw_bamberg_v1` (`0.3446` locked)** | **`93.31%`** | **`5,417` (`7.12%`)** | **beat `second` and `phase1` on `11/11` fields** |
| `plate_flaw_bamberg_v1` (matched exact 90%) | `90.00%` | `4,188` (`5.51%`) | `-51.6%` vs `second`, `-89.3%` vs APPLAUSE |

- Confirmation B (`450` ecliptic plates, `473` SkyBoT asteroids): keeps `92.4%` (`158/171`) of `< 5` px objects (`37/40 = 92.5%` on `< 1.5` px), dropping to `77.6%` (`5`–`8` px) and `60.3%` (`>= 8` px).
- Bamberg Pareto assets: [pareto_metrics.csv](eval/pareto_metrics.csv) | [pareto_flaws_vs_size.svg](eval/pareto_flaws_vs_size.svg) | [pareto_flaws_vs_latency.svg](eval/pareto_flaws_vs_latency.svg).

## Repository layout

- `plate_flaw_applause_tabular_v1.onnx`: zero-pixel cross-archive ONNX classifier (`481 KB`).
- `classify_applause_catalog.py`: standalone PEP 723 `uv run` CLI for APPLAUSE DR4 `.csv`, `.tsv`, and `.npz` catalogs.
- `config_applause_tabular.json`: feature contract, operating modes, and ONNX parity benchmarks for `plate_flaw_applause_tabular_v1`.
- `examples/applause_catalog_sample.npz`: `599 KB` real sealed Tartu `301` plate (`p50045`, `5,429` raw detections).
- `plate_flaw_bamberg_v1.onnx`, `classify_plates.py`, `config.json`, `examples/bamberg_sample.npz`, `models/third/`: frozen `v1.0.0` Bamberg pixel specialist.
- `CITATION.cff`, `LICENSE`, `NOTICE`, `PROVENANCE.md`, `SHA256SUMS`: citation, licensing, provenance, and checksums.
- `eval/`: sealed result summary ([eval/RESULTS.md](eval/RESULTS.md)), Hugging Face model cards, and Pareto visuals.
- `docs/experiments.md`: full preregistered plans, decision rules, and decision log from Round 0 through Cycle 2 Phase 2.
- `spike/`: data pipelines, feature engineering, training, sealed confirmation, and packaging scripts (`spike/results/` holds raw JSON traces).

## Sources and citation

- Zenodo archive (concept DOI, all versions): [doi:10.5281/zenodo.25520965](https://doi.org/10.5281/zenodo.25520965) (`v1.0.0`: [doi:10.5281/zenodo.25520966](https://doi.org/10.5281/zenodo.25520966); see [CITATION.cff](CITATION.cff))
- Hugging Face models: [13fragments/plate-flaw-applause-tabular](https://huggingface.co/13fragments/plate-flaw-applause-tabular) and [13fragments/plate-flaw-classifier](https://huggingface.co/13fragments/plate-flaw-classifier)
- [APPLAUSE DR4](https://www.plate-archive.org/): scans and detections (CC0 1.0)
- [Gaia DR3](https://gea.esac.esa.int/archive/): star positions and magnitudes (ESA CC BY-NC 3.0 IGO)
- [SkyBoT](https://ssp.imcce.fr/webservices/skybot/), IMCCE: known asteroid positions and rates

# plate-flaw-classifier

Two CPU-first ONNX classifiers separate stars from dust and scratches on [APPLAUSE DR4](https://www.plate-archive.org/) glass plates.

`plate_flaw_applause_tabular_v1` works across APPLAUSE DR4 archives without FITS downloads. The `481 KB` ONNX tree ensemble scores `16,747` candidates/s on one CPU core (`159,394`/s score-only). On sealed plates, it cuts matched-90% flaws by `72.3%` on Tartu (`301`) and `77.0%` on Tautenburg (`401`). It won all `24` sealed fields.

`plate_flaw_bamberg_v1` is a `338 KB` plate-aware CNN frozen at `v1.0.0`. It targets Bamberg Southern Sky Patrol plates (`203`, `204`, `205`, 1963 to 1976). It runs at `2,753` cutouts/s on one CPU core. On 11 sealed Bamberg fields, it cuts flaws `40.9%` vs a single-cutout CNN and `78.4%` to `86.2%` vs APPLAUSE.

Weights and samples use **CC BY-NC 4.0**, matching ESA [Gaia DR3](https://gea.esac.esa.int/archive/) CC BY-NC 3.0 IGO. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Code uses **MIT**.

## Which model to use

| Model | Input | Validated archives | Size (ONNX) | 1-core CPU speed | Sealed matched-90% flaws |
|---|---|---|---|---|---|
| **`plate_flaw_applause_tabular_v1`** | APPLAUSE DR4 catalog only (zero pixels) | Cross-archive (`203–205`, `208`, `101`, `106`, `102`, sealed `301`, `401`) | `481 KB` (`250` trees) | `16,747` cand/s (`59.7 ms`/1k) | `14.8%` Tartu (`-72.3%`), `10.0%` Tautenburg (`-77.0%`) |
| **`plate_flaw_bamberg_v1`** | `32x32` cutout + `6x6x5` local PSF grid + 9 z-scores | Bamberg South only (`203`, `204`, `205`) | `338 KB` (`82.7k` params) | `2,753` cut/s (`363 ms`/1k) | `5.5%` Bamberg (`-89.3%` vs APPLAUSE) |

## Quickstart (zero install)

Both CLIs run on CPU from any empty folder via [uv](https://docs.astral.sh/uv/). Neither needs PyTorch or scikit-learn. Each fetches a real `< 1 MB` sealed sample on first run.

```bash
# 1. Cross-archive catalog classifier (zero FITS pixels, real 5,429-source Tartu 301 plate)
uv run https://huggingface.co/13fragments/plate-flaw-applause-tabular/resolve/main/classify_applause_catalog.py --example --json

# 2. Bamberg Southern Sky Patrol pixel specialist (real 200-cutout Confirmation A sample)
uv run https://huggingface.co/13fragments/plate-flaw-classifier/resolve/main/classify_plates.py --example --json
```

Inside a local checkout, run either script directly.

```bash
uv run classify_applause_catalog.py --example --json
uv run classify_applause_catalog.py plate_catalog.csv --mode recall-safe --out predictions.csv
uv run classify_plates.py --example --json
```

## Scope

Use `plate_flaw_applause_tabular_v1` for point-source screening on APPLAUSE DR4 direct-imaging catalogs (`method_code = 1`). Validated scales span `0.514` to `8.63 "/px` at depths of `11.7` to `19.6` mag. No FITS scans are needed.

Use `plate_flaw_bamberg_v1` for Bamberg South plates (`203`, `204`, `205`) with `< 5` px trails. It requires pixel cutouts and per-plate local PSF grids.

Both models exclude trailed moving objects (`>= 5` px streak). Bamberg recall drops to `77.6%` (`5`–`8` px) and `60.3%` (`>= 8` px). A 32-plate real-trail pilot in [docs/experiments.md](docs/experiments.md) left `363` non-Gaia false streaks per plate on `3.55 "/px` Bamberg scans without static-sky subtraction.

Both models also exclude prism, grating, and multi-exposure plates (`method_code != 1`). Parabolic reflector archive `103` (Hamburg 1m-Spiegel) was dropped due to off-axis coma (`27.1%` usable area). Outside Bamberg South, `plate_flaw_bamberg_v1` kept `38.7%` of Hamburg `110/111` stars at its locked cutoff. Run `plate_flaw_applause_tabular_v1` on other archives.

## Capability matrix

| Dimension | `plate_flaw_applause_tabular_v1` | `plate_flaw_bamberg_v1` (frozen `v1.0.0`) |
|---|---|---|
| Target domain | Cross-archive APPLAUSE DR4 direct-imaging catalogs | Bamberg Southern Sky Patrol (`18,566` solved plates) |
| Size and format | `481 KB` ONNX `TreeEnsembleRegressor` (`250` trees, `15,250` nodes) | `338 KB` fused ONNX (`82,707` params), `401 KB` PyTorch |
| Measured 1-core CPU speed | `16,747` cand/s (`59.7 ms`/1k) e2e; `159,394`/s score-only | `2,753` cut/s (`363 ms`/1k) ONNX; `1,880`/s PyTorch fused |
| Input and operating point | `64` dimensionless features; `recall-safe` (default) or `high-precision` (`>= 0.1959`) | `[cutout, psf, diff]` (`3x32x32`) + `9` z-scores; locked `>= 0.3446` |
| License and attribution | Weights and samples: **CC BY-NC 4.0** (Gaia DR3 + APPLAUSE DR4 in `NOTICE`); code: **MIT** | Same (**CC BY-NC 4.0** weights / **MIT** code) |

## Sealed confirmation results

Every headline number comes from a single-use sealed split scored once after freezing weights and cutoffs. Full confidence intervals live in [eval/RESULTS.md](eval/RESULTS.md) and [docs/experiments.md](docs/experiments.md).

### Cycle 2 sealed observatories (`plate_flaw_applause_tabular_v1`, zero pixels, `24/24` wins)

| Sealed archive | Usable fields (plates) | Contam | Matched-90% flaws (`T2` vs `APPLAUSE`) | `APPLAUSE >= 0.9` (star / faint / flaw) | `recall-safe` (PRIMARY) | `high-precision` (`>= 0.1959`) |
|---|---|---:|---|---|---|---|
| **`301` Tartu** (all `12` fields) | `12/12` (`42/48`) | `0.02%` | **`14.8%`** vs `53.2%` (**`-72.3%`**, CI `[0.177, 0.398]`) | `83.9%` / `74.0%` / `39.9%` | **`92.5%` / `88.0%` / `24.1%`** | `89.7%` / `84.3%` / `14.5%` |
| **`301` Tartu** (`5` pure native) | `5/5` (`18/20`) | `0.04%` | **`9.6%`** vs `58.3%` (**`-83.5%`**, CI `[0.142, 0.238]`) | `81.4%` / `72.2%` / `40.5%` | **`92.5%` / `89.0%` / `13.0%`** | `89.0%` / `84.2%` / `8.9%` |
| **`401` Tautenburg** (`5`-strip) | `12/12` (`48/48`, `239` strips) | `1.46%` | **`10.0%`** vs `43.2%` (**`-77.0%`**, CI `[0.149, 0.311]`) | `94.8%` / `94.0%` / `48.8%` | **`98.1%` / `97.5%` / `22.6%`** | `94.9%` / `91.8%` / `14.6%` |

Unseen development archives showed similar gains at matched 90% star recall. On `106` Hamburg AG, flaws dropped from `61.8%` to `33.1%` (`-46.5%`). On `102` Hamburg Grosser Schmidt, flaws fell from `49.7%` to `9.4%` (`-81.2%`). On Bamberg `dev_expanded`, flaws fell from `37.4%` to `6.7%` (`-82.1%`).

![Cross-archive matched-90% flaw pass rate](eval/pareto_cross_archive_flaws.png)
![Sealed observatory accuracy vs single-core CPU latency](eval/pareto_cross_archive_latency.png)

Downloadable assets sit in [pareto_applause_tabular_metrics.csv](eval/pareto_applause_tabular_metrics.csv), [pareto_cross_archive_flaws.svg](eval/pareto_cross_archive_flaws.svg), and [pareto_cross_archive_latency.svg](eval/pareto_cross_archive_latency.svg).

### Phase 3 sealed Bamberg confirmation (`plate_flaw_bamberg_v1`, `11` fields, `100` plates, `76,068` flaws)

| Classifier (locked dev cutoff) | Stars kept | `iso20` flaws passed (`76,068`) | vs `plate_flaw_bamberg_v1` |
|---|---|---|---|
| APPLAUSE at `0.9` | `74.25%` | `25,065` (`32.95%`) | `-78.4%` flaws, `+19.1 pp` more stars |
| APPLAUSE matched-90% | `90.00%` | `39,158` (`51.48%`) | `-86.2%` flaws, `+3.3 pp` more stars |
| `frozen_second` (`78.8k`, 1-cutout, dev-90%) | `91.05%` | `9,171` (`12.06%`) | `-40.9%` flaws (`CI [0.538, 0.663]`), `+2.3 pp` more stars |
| **`plate_flaw_bamberg_v1` (`0.3446` locked)** | **`93.31%`** | **`5,417` (`7.12%`)** | **beat `second` and `phase1` on `11/11` fields** |
| `plate_flaw_bamberg_v1` (matched exact 90%) | `90.00%` | `4,188` (`5.51%`) | `-51.6%` vs `second`, `-89.3%` vs APPLAUSE |

Confirmation B tested `450` ecliptic plates (`473` SkyBoT asteroids). The model kept `92.4%` (`158/171`) of `< 5` px objects and `37/40` (`92.5%`) under `1.5` px. Recall fell to `77.6%` (`5`–`8` px) and `60.3%` (`>= 8` px). Bamberg Pareto assets live in [pareto_metrics.csv](eval/pareto_metrics.csv), [pareto_flaws_vs_size.svg](eval/pareto_flaws_vs_size.svg), and [pareto_flaws_vs_latency.svg](eval/pareto_flaws_vs_latency.svg).

## Repository layout

Root holds both ONNX artifacts and PEP 723 CLIs. The tabular release ships `plate_flaw_applause_tabular_v1.onnx`, `classify_applause_catalog.py`, `config_applause_tabular.json`, and `examples/applause_catalog_sample.npz` (`599 KB`, Tartu `p50045`, `5,429` detections). The frozen `v1.0.0` Bamberg release ships `plate_flaw_bamberg_v1.onnx`, `classify_plates.py`, `config.json`, `examples/bamberg_sample.npz`, and `models/third/`.

Root also holds `CITATION.cff`, `LICENSE`, `NOTICE`, `PROVENANCE.md`, and `SHA256SUMS`. Sealed metrics, model cards, and Pareto visuals live in `eval/` ([eval/RESULTS.md](eval/RESULTS.md)). Experiment plans and decision logs sit in `docs/experiments.md`. Training, confirmation, and packaging scripts live in `spike/`, with JSON traces in `spike/results/`.

## Sources and citation

Cite the Zenodo concept DOI [doi:10.5281/zenodo.25520965](https://doi.org/10.5281/zenodo.25520965). Version `v2.0.0` is [doi:10.5281/zenodo.25651874](https://doi.org/10.5281/zenodo.25651874), `v1.0.0` is [doi:10.5281/zenodo.25520966](https://doi.org/10.5281/zenodo.25520966), and citation fields live in [CITATION.cff](CITATION.cff).

Model cards live at [13fragments/plate-flaw-applause-tabular](https://huggingface.co/13fragments/plate-flaw-applause-tabular) and [13fragments/plate-flaw-classifier](https://huggingface.co/13fragments/plate-flaw-classifier). Data comes from [APPLAUSE DR4](https://www.plate-archive.org/) (CC0 1.0), [Gaia DR3](https://gea.esac.esa.int/archive/) (ESA CC BY-NC 3.0 IGO), and IMCCE [SkyBoT](https://ssp.imcce.fr/webservices/skybot/).

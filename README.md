# plate-flaw-classifier

A `338 KB` (`82,707`-parameter) plate-aware classifier that separates static stars from dust, scratches, and emulsion flaws on digitized Bamberg Southern Sky Patrol glass plates ([APPLAUSE DR4](https://www.plate-archive.org/), archives `203`, `204`, and `205`, 1963 to 1976).

Runs end-to-end at **`2,753` cutouts/s** (`363 ms` per 1,000 cutouts) on **1 CPU core** via ONNX Runtime (`1,880` cutouts/s in PyTorch fused), with bit-exact singleton-vs-batch parity (`0.0` drift) and `1.9e-6` max logit difference between ONNX and PyTorch.

Model weights and the worked sample are licensed under **CC BY-NC 4.0** (preserving compatibility with ESA [Gaia DR3](https://gea.esac.esa.int/archive/) CC BY-NC 3.0 IGO; see [LICENSE](LICENSE) and [NOTICE](NOTICE)). Inference and training scripts are licensed under **MIT**.

## Quickstart (zero install)

Runs from any empty directory on CPU via [uv](https://docs.astral.sh/uv/) (`onnxruntime` + `numpy`, no PyTorch required) using a real `256 KB` sample of 200 detections from sealed Confirmation A (`f_14_m12`):

```bash
uv run https://huggingface.co/13fragments/plate-flaw-classifier/resolve/main/classify_plates.py --example --json
```

Or locally inside this checkout:

```bash
uv run classify_plates.py --example --json
uv run classify_plates.py examples/ --out predictions.json
```

## Scope

- **In scope:** Static and point-source transients (novae, stellar flares, uncataloged stars, and slow/stationary moving objects with `< 5` px trail) on **Bamberg Southern Sky Patrol** direct-imaging glass plates (`203` South Africa, `204` New Zealand, `205` Argentina).
- **Out of scope:**
  - **Trailed moving objects (`>= 5` px streak):** recall drops to `77.6%` (`5`–`8` px) and `60.3%` (`>= 8` px) because streaks diverge from the plate's circular local star profile.
  - **Zero-shot non-Bamberg telescopes:** failed on Hamburg `110/111` direct-imaging plates (`38.7%` star recall at Bamberg's cutoff; `70.1%` vs `69.0%` APPLAUSE flaws at matched 90% recall) due to scanner contrast and grain differences.
  - **Standalone isolated cutouts:** requires each plate's local `6x6x5` star-PSF reference grid and 9 dimensionless plate-relative SExtractor z-scores alongside the `32x32` cutout.
  - **Cen X-4:** this model did not discover the Cen X-4 eruption.

## Capability matrix

| Dimension | Specification |
|---|---|
| Target domain | Point-source star vs flaw on Bamberg Southern Sky Patrol (`18,566` solved plates) |
| Size and formats | `82,707` params (3-seed mean); `338 KB` fused ONNX (`plate_flaw_bamberg_v1.onnx`), `401 KB` PyTorch (`models/third/`) |
| Measured 1-core CPU speed | `2,753` cutouts/s (`363 ms`/1k) ONNX Runtime; `1,880` cutouts/s (`532 ms`/1k) PyTorch fused (incl. normalization) |
| Input and locked cutoff | `[cutout, local_psf, cutout - local_psf]` (`3x32x32`) + 9 plate-relative z-scores; locked cutoff `logit >= 0.3446` |
| License and attribution | Weights and sample: **CC BY-NC 4.0** (Gaia DR3 + APPLAUSE DR4 credits in `NOTICE`); code: **MIT** |

## Sealed Phase 3 results

All headline figures come from single-use sealed confirmation sets scored once after freezing the model weights and the `0.3446` cutoff (calibrated strictly on `dev_expanded`). See [eval/RESULTS.md](eval/RESULTS.md) and [docs/experiments.md](docs/experiments.md) for the full audit trail and confidence intervals.

### Confirmation A: 11 sealed unseen Bamberg fields (`100` plates, `76,068` isolated flaws)

| Classifier (locked dev cutoff) | Stars kept | `iso20` flaws passed (`76,068`) | vs `plate_flaw_bamberg_v1` |
|---|---|---|---|
| APPLAUSE at `0.9` | `74.25%` | `25,065` (`32.95%`) | `-78.4%` flaws, `+19.1 pp` more stars |
| APPLAUSE matched-90% | `90.00%` | `39,158` (`51.48%`) | `-86.2%` flaws, `+3.3 pp` more stars |
| `gbdt_local_psf` (zero pixels, dev-90%) | `90.06%` | `10,184` (`13.39%`) | `-46.8%` flaws, `+3.3 pp` more stars |
| `frozen_second` (`78.8k`, 1-cutout, dev-90%) | `91.05%` | `9,171` (`12.06%`) | `-40.9%` flaws (`CI [0.538, 0.663]`), `+2.3 pp` more stars |
| `phase1_full` (`78.8k`, 1-cutout, dev-90%) | `90.86%` | `7,532` (`9.90%`) | `-28.1%` flaws, `+2.5 pp` more stars |
| **`plate_flaw_bamberg_v1` (`0.3446` locked)** | **`93.31%`** | **`5,417` (`7.12%`)** | **beat `second` and `phase1` on `11/11` fields** |
| `plate_flaw_bamberg_v1` (matched exact 90%) | `90.00%` | `4,188` (`5.51%`) | `-51.6%` vs `second`, `-89.3%` vs APPLAUSE |

- **Per station (`iso20`, locked `0.3446` vs `second` dev-90%):** South Africa `203` (`6.29%` vs `8.57%`, stars `93.5%`), New Zealand `204` (`7.55%` vs `14.25%`, stars `94.8%`), Argentina `205` (`9.15%` vs `19.64%`, `-53.4%`, stars `88.8%` vs `89.0%`).
- **Faint stars (`>= 11.5` mag):** `86.0%` kept vs `80.0%` for `second` (`+6.0 pp`) while flaws drop from `15.8%` to `12.1%`.

### Confirmation B (450 ecliptic plates, `473` SkyBoT asteroids) and Confirmation C (Hamburg zero-shot)

- **Point-like one-time objects (`< 5` px trail, `n = 171`):** `plate_flaw_bamberg_v1` keeps **`92.4%` (`158/171`)** vs `94.7%` (`162/171`) for `second` and `88.3%` (`151/171`) for APPLAUSE `0.9`. On `< 1.5` px stationary asteroids (`n = 40`), it keeps **`37/40` (`92.5%`)** vs `38/40` (`95.0%`) for `second` (one asteroid apart; sample size `n = 40` was too small to pass the formal `-3 pp` lower-95% CI gate).
- **Streaked trails (`>= 5` px, `n = 302`):** recall drops to `77.6%` (`5`–`8` px) and `60.3%` (`>= 8` px), confirming point-source specialization.
- **Hamburg `110/111` zero-shot (`7` fields, `55` plates, `45,967` flaws):** fails (`FAIL_BAMBERG_ONLY`). At Bamberg's cutoff, `plate_flaw_bamberg_v1` retains `38.7%` of Hamburg stars (`frozen_second`: `20.3%`), and ties APPLAUSE at matched 90% `iso20` (`70.1%` vs `69.0%`), whereas pixel-free `gbdt_local_psf` reaches `38.5%`.

## Pareto frontier

![Flaws vs parameter count](eval/pareto_flaws_vs_size.png)
![Flaws vs 1-core CPU latency](eval/pareto_flaws_vs_latency.png)

Downloadable assets: [pareto_metrics.csv](eval/pareto_metrics.csv) | [pareto_flaws_vs_size.svg](eval/pareto_flaws_vs_size.svg) | [pareto_flaws_vs_latency.svg](eval/pareto_flaws_vs_latency.svg).

## Repository layout

- `plate_flaw_bamberg_v1.onnx`: fused 3-seed ONNX ensemble (`338 KB`, primary inference artifact).
- `classify_plates.py`: standalone PEP 723 `uv run` CLI (`onnxruntime` + `numpy`).
- `config.json`, `CITATION.cff`, `LICENSE`, `NOTICE`, `PROVENANCE.md`, `SHA256SUMS`: release contract, citation metadata, credits, and checksums.
- `examples/bamberg_sample.npz`: `256 KB` worked example (200 real detections from sealed Confirmation A).
- `models/third/`: PyTorch weights of `plate_flaw_bamberg_v1` (`401 KB`; `models/first/` and `models/second/` keep prior baselines).
- `eval/`: sealed result summary ([eval/RESULTS.md](eval/RESULTS.md)) and Pareto visuals.
- `docs/experiments.md`: full preregistered plans, decision rules, Round 0–Phase 3 logs, and decision log.
- `spike/`: data pipeline, training, and single-use confirmation scripts (`spike/results/` holds raw JSON traces).

## Sources and citation

- Zenodo archive (`v1.0.0`): [doi:10.5281/zenodo.25520966](https://doi.org/10.5281/zenodo.25520966) (see [CITATION.cff](CITATION.cff))
- Hugging Face model: [13fragments/plate-flaw-classifier](https://huggingface.co/13fragments/plate-flaw-classifier)
- [APPLAUSE DR4](https://www.plate-archive.org/): scans and detections (CC0 1.0)
- [Gaia DR3](https://gea.esac.esa.int/archive/): star positions and magnitudes (ESA CC BY-NC 3.0 IGO)
- [SkyBoT](https://ssp.imcce.fr/webservices/skybot/), IMCCE: known asteroid positions and rates

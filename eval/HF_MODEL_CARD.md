---
license: cc-by-nc-4.0
library_name: onnx
pipeline_tag: image-classification
tags:
- astronomy
- astronomical-plates
- applause
- bamberg
- transient-detection
- plate-flaw
- onnx
- cpu
model-index:
- name: plate_flaw_bamberg_v1
  results:
  - task:
      type: image-classification
      name: Astronomical glass-plate star vs flaw classification
    dataset:
      name: Sealed Confirmation A — 11 unseen Bamberg South fields (100 plates, 76,068 flaws)
      type: custom
    metrics:
    - type: false_positive_rate
      value: 0.0712
      name: iso20 flaw pass rate at locked 0.3446 (93.31% stars kept)
    - type: recall
      value: 0.9331
      name: iso20 weighted star recall at locked 0.3446
    - type: false_positive_rate
      value: 0.0551
      name: iso20 flaw pass rate at exact 90% star recall
    - type: false_positive_rate
      value: 0.096
      name: iso60 flaw pass rate at exact 90% star recall
  - task:
      type: image-classification
      name: One-time physical object retention (SkyBoT asteroids)
    dataset:
      name: Sealed Confirmation B — 450 unused Bamberg near-ecliptic plates (473 asteroids)
      type: custom
    metrics:
    - type: recall
      value: 0.925
      name: Static-like (<1.5 px trail, n=40) at locked 0.3446
    - type: recall
      value: 0.924
      name: Sub-5 px point-like (<5.0 px trail, n=171) at locked 0.3446
    - type: recall
      value: 0.603
      name: Long trailed streaks (>=8.0 px, n=146, out of scope)
---

# plate-flaw-classifier (`plate_flaw_bamberg_v1`)

A `338 KB` (`82,707`-parameter) plate-aware classifier that separates static stars from dust, scratches, and emulsion flaws on digitized **Bamberg Southern Sky Patrol** glass plates ([APPLAUSE DR4](https://www.plate-archive.org/), archives `203`, `204`, and `205`, 1963 to 1976).

Runs end-to-end at **`2,753` cutouts/s** (`363 ms` per 1,000 cutouts) on **1 CPU core** via ONNX Runtime (`1,880` cutouts/s in PyTorch fused), with bit-exact singleton-vs-batch parity (`0.0` drift) and `1.9e-6` max logit difference between ONNX and PyTorch. Licensed under **CC BY-NC 4.0** (matching ESA [Gaia DR3](https://gea.esac.esa.int/archive/) CC BY-NC 3.0 IGO; code under MIT; see [LICENSE](LICENSE) and [NOTICE](NOTICE)).

```bash
uv run https://huggingface.co/13fragments/plate-flaw-classifier/resolve/main/classify_plates.py --example --json
```

## Scope

- **In scope:** Static and point-source transients (novae, stellar flares, uncataloged stars, and slow moving objects with `< 5` px trail) on **Bamberg Southern Sky Patrol** direct-imaging plates (`203` South Africa, `204` New Zealand, `205` Argentina).
- **Out of scope:**
  - **Trailed moving objects (`>= 5` px streak):** recall drops to `77.6%` (`5`–`8` px) and `60.3%` (`>= 8` px) because streaks diverge from the plate's circular local star profile.
  - **Zero-shot non-Bamberg telescopes:** failed on Hamburg `110/111` direct-imaging plates (`38.7%` star recall at Bamberg's cutoff; `70.1%` vs `69.0%` APPLAUSE flaws at matched 90% recall). For non-Bamberg APPLAUSE DR4 archives without FITS downloads, use the cross-archive sibling model [13fragments/plate-flaw-applause-tabular](https://huggingface.co/13fragments/plate-flaw-applause-tabular).
  - **Standalone isolated cutouts:** requires each plate's local `6x6x5` star-PSF reference grid and 9 dimensionless plate-relative SExtractor z-scores alongside each `32x32` cutout.

## Capability matrix

| Dimension | Specification |
|---|---|
| Target domain | Point-source star vs flaw on Bamberg Southern Sky Patrol (`18,566` solved plates) |
| Size and formats | `82,707` params (3-seed mean); `338 KB` fused ONNX (`plate_flaw_bamberg_v1.onnx`), `401 KB` PyTorch (`models/third/`) |
| Measured 1-core CPU speed | `2,753` cutouts/s (`363 ms`/1k) ONNX Runtime; `1,880` cutouts/s (`532 ms`/1k) PyTorch fused (incl. normalization) |
| Input and locked cutoff | `[cutout, local_psf, cutout - local_psf]` (`3x32x32`) + 9 plate-relative z-scores; locked cutoff `logit >= 0.3446` |
| License and attribution | Weights and sample: **CC BY-NC 4.0** (Gaia DR3 + APPLAUSE DR4 credits in `NOTICE`); code: **MIT** |

## Sealed evaluation results

All numbers come from single-use sealed confirmation sets scored once after freezing the weights and `0.3446` cutoff (chosen strictly on `dev_expanded`). Full metrics and confidence intervals live in [eval/RESULTS.md](eval/RESULTS.md) and [PROVENANCE.md](PROVENANCE.md).

### Confirmation A: 11 sealed unseen Bamberg fields (`100` plates, `76,068` flaws)

| Classifier (locked dev cutoff) | Stars kept | `iso20` flaws passed (`76,068`) | vs `plate_flaw_bamberg_v1` |
|---|---|---|---|
| APPLAUSE at `0.9` | `74.25%` | `25,065` (`32.95%`) | `-78.4%` flaws, `+19.1 pp` more stars |
| APPLAUSE matched-90% | `90.00%` | `39,158` (`51.48%`) | `-86.2%` flaws, `+3.3 pp` more stars |
| `gbdt_local_psf` (zero pixels, dev-90%) | `90.06%` | `10,184` (`13.39%`) | `-46.8%` flaws, `+3.3 pp` more stars |
| `frozen_second` (`78.8k`, 1-cutout, dev-90%) | `91.05%` | `9,171` (`12.06%`) | `-40.9%` flaws (`CI [0.538, 0.663]`), `+2.3 pp` more stars |
| `phase1_full` (`78.8k`, 1-cutout, dev-90%) | `90.86%` | `7,532` (`9.90%`) | `-28.1%` flaws, `+2.5 pp` more stars |
| **`plate_flaw_bamberg_v1` (`0.3446` locked)** | **`93.31%`** | **`5,417` (`7.12%`)** | **beat `second` and `phase1` on `11/11` fields** |
| `plate_flaw_bamberg_v1` (matched exact 90%) | `90.00%` | `4,188` (`5.51%`) | `-51.6%` vs `second`, `-89.3%` vs APPLAUSE |

### Confirmation B (450 ecliptic plates, `473` SkyBoT asteroids) and Confirmation C (Hamburg)

- **Point-like one-time objects (`< 5` px trail, `n = 171`):** `92.4%` (`158/171`) kept vs `94.7%` (`162/171`) for `second` and `88.3%` (`151/171`) for APPLAUSE `0.9`. On `< 1.5` px stationary asteroids (`n = 40`): `37/40` (`92.5%`) vs `38/40` (`95.0%`) for `second` (sample size too small to clear the formal `-3 pp` lower-95% CI bound).
- **Streaked trails (`>= 5` px, `n = 302`):** `77.6%` (`5`–`8` px) and `60.3%` (`>= 8` px).
- **Hamburg `110/111` zero-shot (`7` fields, `55` plates, `45,967` flaws):** `FAIL_BAMBERG_ONLY` (`38.7%` star recall at Bamberg cutoff; `70.1%` vs `69.0%` APPLAUSE at matched 90% `iso20`).

## Pareto frontier

![Flaws vs parameter count](eval/pareto_flaws_vs_size.png)
![Flaws vs 1-core CPU latency](eval/pareto_flaws_vs_latency.png)

Downloadable assets: [pareto_metrics.csv](eval/pareto_metrics.csv) | [pareto_flaws_vs_size.svg](eval/pareto_flaws_vs_size.svg) | [pareto_flaws_vs_latency.svg](eval/pareto_flaws_vs_latency.svg).

## Usage

### Standalone CLI (`uv run`, CPU ONNX)

```bash
# Score the real 200-cutout Bamberg sample from any empty folder
uv run https://huggingface.co/13fragments/plate-flaw-classifier/resolve/main/classify_plates.py --example --json

# Score local .npz bundles or a directory of bundles and write per-cutout JSON
uv run https://huggingface.co/13fragments/plate-flaw-classifier/resolve/main/classify_plates.py ./plates/ --threshold 0.3446 --out predictions.json
```

### Direct ONNX Runtime (Python)

```python
import numpy as np
import onnxruntime as ort

sess = ort.InferenceSession("plate_flaw_bamberg_v1.onnx", providers=["CPUExecutionProvider"])
# image_3ch: float32 (N, 3, 32, 32) = [cutout_norm, local_psf_norm, cutout_norm - local_psf_norm]
# z9:        float32 (N, 9)         = clipped [-15, 15] / 5.0 local-PSF SExtractor z-scores
logits = sess.run(["logit"], {"image_3ch": image_3ch, "z9": z9})[0]
is_star = logits >= 0.3446
```

## Sources and code

- Cross-archive zero-pixel sibling model (validated on Tartu `301` and Tautenburg `401`): [13fragments/plate-flaw-applause-tabular](https://huggingface.co/13fragments/plate-flaw-applause-tabular)
- GitHub repository (training code, sealed evaluation scripts, full experiment log): [13fragments/plate-flaw-classifier](https://github.com/13fragments/plate-flaw-classifier)
- Zenodo archive (`v1.0.0`): [doi:10.5281/zenodo.25520966](https://doi.org/10.5281/zenodo.25520966) ([CITATION.cff](CITATION.cff))
- Data attributions: [NOTICE](NOTICE) (Gaia DR3 ESA/DPAC, APPLAUSE DR4, SkyBoT IMCCE)

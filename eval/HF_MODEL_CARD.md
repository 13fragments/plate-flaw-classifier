---
license: cc-by-nc-4.0
library_name: onnx
pipeline_tag: image-classification
tags:
- astronomy
- astronomical-plates
- applause
- bamberg
- plate-flaw
- onnx
- cpu
model-index:
- name: plate_flaw_bamberg_v1
  results:
  - task:
      type: image-classification
      name: Astronomical glass-plate repeat stars vs proxy flaws
    dataset:
      name: Sealed Confirmation A — 11 unseen Bamberg South fields (100 plates, 76,068 proxy flaws)
      type: custom
    metrics:
    - type: false_positive_rate
      value: 0.0712
      name: iso20 proxy flaw pass rate at locked 0.3446 (93.31% stars kept)
    - type: recall
      value: 0.9331
      name: iso20 weighted star recall at locked 0.3446
    - type: false_positive_rate
      value: 0.0551
      name: iso20 proxy flaw pass rate at matched 90% star recall
    - type: false_positive_rate
      value: 0.096
      name: iso60 proxy flaw pass rate at matched 90% star recall
  - task:
      type: image-classification
      name: Moving-object retention (SkyBoT asteroids)
    dataset:
      name: Sealed Confirmation B — 450 unused Bamberg near-ecliptic plates (473 detections of 194 asteroids)
      type: custom
    metrics:
    - type: recall
      value: 0.925
      name: Primary comparison missed its lower bound (<1.5 px trail, n=40) at locked 0.3446
    - type: recall
      value: 0.924
      name: Supplementary comparison (<5.0 px trail, n=171) at locked 0.3446
    - type: recall
      value: 0.603
      name: Long trailed streaks (>=8.0 px, n=146, out of scope)
---

# Bamberg plate classifier

`plate_flaw_bamberg_v1` compares a cutout with a nearby star profile on the same photographic plate. The 330 KiB ONNX network processed **2,753 cutouts/s** on one CPU core, including normalization and residual construction.

**The combined primary test failed.** The model passed the field comparison on Bamberg but missed the slow-asteroid requirement. Its locked cutoff kept just 38.74% of stars on Hamburg 110 and 111.

## Scope

Use for research on [APPLAUSE DR4](https://www.plate-archive.org/) Bamberg Southern Sky Patrol direct exposures from South Africa, New Zealand, and Argentina. Labels come from catalog matches and repeat observations. A genuine one-time source can meet the proxy flaw definition. These data cannot establish completeness for novae, flares, or moving objects. Avoid transfer to other telescopes and cutouts without plate context.

| Property | Specification |
|---|---|
| Domain | Bamberg South archives 203, 204, and 205, 1963–1976 |
| Format | Three-network ensemble, 82,707 parameters, 338,140-byte ONNX model and PyTorch weights |
| One CPU core | ONNX 2,753 cutouts/s, fused PyTorch 1,880/s |
| Input and decision | 32 × 32 cutout, 6 × 6 × 5 local point-spread function grid, and nine plate-relative measurements. Keep logit ≥ 0.3446 |
| License | CC BY-NC 4.0 for weights and sample, MIT for code. See [LICENSE](LICENSE) and [NOTICE](NOTICE) |

## Held-out evaluation

We trained on 22 Bamberg fields and chose the cutoff on twelve other development fields. For the primary claim we required both A and B to pass.

### A. Field comparison passed

Eleven fields contributed 100 plates and 76,068 isolated proxy flaws under the 20 arcsecond isolation cut. The proxy labels required ten covering reference plates and omitted the brightness limit used in the later catalog study. The table shows the fraction of labeled stars and proxy flaws each filter kept.

| Rule | Stars | Proxy flaws |
|---|---:|---:|
| APPLAUSE ≥ 0.90 | 74.25% | 32.95% |
| Single-cutout network, development cutoff | 91.05% | 12.06% |
| Plate-aware network, locked cutoff | 93.31% | 7.12% |
| APPLAUSE, cutoff fitted on test labels | 90.00% | 51.48% |
| Plate-aware network, cutoff fitted on test labels | 90.00% | 5.51% |

At the development cutoffs, the pass-rate ratio against the single-cutout model was 0.591 (paired field-bootstrap 95% interval 0.538–0.663). The plate-aware network passed fewer proxy flaws in each of the eleven fields.

### B. Slow-asteroid comparison failed

Among 473 detections of 194 asteroids on 450 near-ecliptic plates, 40 detections met the primary trail limit of less than 1.5 pixels. The model kept 37 versus 38 for the single-cutout model. The one-sided 95% lower bound was −10.26 percentage points, below the required −3. The supplementary sample below 5 pixels included these observations and gave 158/171. Retention fell to 77.6% for 5 to under 8 pixels and 60.3% for longer trails.

### C. Transfer to Hamburg failed

Seven fields contributed 55 plates. At a cutoff fitted to retain 90% of stars, the CNN passed 70.10% of proxy flaws, compared with 69.02% for APPLAUSE. We did not isolate the cause. See [evaluation results](https://github.com/13fragments/plate-flaw-classifier/blob/main/eval/RESULTS.md) and [provenance](https://github.com/13fragments/plate-flaw-classifier/blob/main/PROVENANCE.md) for details.

On the 4,096-cutout CPU benchmark, ONNX and unfused PyTorch logits differed by at most 1.9 × 10⁻⁶.

## Pareto frontier

![Proxy flaws vs parameter count](eval/pareto_flaws_vs_size.png)
![Proxy flaws vs 1-core CPU latency](eval/pareto_flaws_vs_latency.png)

Downloadable assets live in [pareto_metrics.csv](eval/pareto_metrics.csv), [pareto_flaws_vs_size.svg](eval/pareto_flaws_vs_size.svg), and [pareto_flaws_vs_latency.svg](eval/pareto_flaws_vs_latency.svg).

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
keep = logits >= 0.3446
```

## Sources and code

For catalog scoring on APPLAUSE DR4, see [13fragments/plate-flaw-applause-tabular](https://huggingface.co/13fragments/plate-flaw-applause-tabular).

Training code, sealed evaluation scripts, and experiment logs live on GitHub at [13fragments/plate-flaw-classifier](https://github.com/13fragments/plate-flaw-classifier). The Zenodo archive for `v1.0.0` is [doi:10.5281/zenodo.25520966](https://doi.org/10.5281/zenodo.25520966) (all versions [doi:10.5281/zenodo.25520965](https://doi.org/10.5281/zenodo.25520965), metadata in [CITATION.cff](CITATION.cff)). Data attributions appear in [NOTICE](NOTICE).

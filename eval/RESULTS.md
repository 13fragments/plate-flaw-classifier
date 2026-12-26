# Sealed Phase 3 evaluation results

All numbers below come from single-use sealed confirmation sets scored once after freezing the model weights (`models/third/network_{0,1,2}.pt` / `plate_flaw_bamberg_v1.onnx`) and locked threshold (`logit >= 0.3446`, chosen strictly on `dev_expanded`). Full JSON traces live in `spike/results/phase3_confirm_*.json`, and the complete experimental log lives in `docs/experiments.md`.

## Confirmation A: 11 sealed unseen Bamberg fields (`100` plates, `76,068` `iso20` flaws)

Field `f_16_m26` (`203`-only) had `0` reference plates pass the `>= 65%` astrometric check and was excluded automatically.

| Classifier (locked dev cutoff) | `iso20` stars kept | `iso20` flaws (`76,068`) | `iso60` stars kept | `iso60` flaws (`34,492`) |
|---|---|---|---|---|
| APPLAUSE at `0.9` | `74.25%` | `25,065` (`32.95%`) | `80.44%` | `19,309` (`55.98%`) |
| APPLAUSE matched-90% (exact on Confirmation A) | `90.00%` | `39,158` (`51.48%`) | `90.00%` | `23,535` (`68.23%`) |
| `gbdt_local_psf` (zero pixels, dev-90%) | `90.06%` | `10,184` (`13.39%`) | `90.89%` | `6,433` (`18.65%`) |
| `frozen_second` (`78.8k`, 1-cutout, dev-90%) | `91.05%` | `9,171` (`12.06%`) | `91.95%` | `6,612` (`19.17%`) |
| `phase1_full` (`78.8k`, 1-cutout, dev-90%) | `90.86%` | `7,532` (`9.90%`) | `91.39%` | `5,736` (`16.63%`) |
| **`plate_flaw_bamberg_v1` (`0.3446` locked)** | **`93.31%`** | **`5,417` (`7.12%`)** | **`94.47%`** | **`4,418` (`12.81%`)** |
| `plate_flaw_bamberg_v1` (matched exact 90%) | `90.00%` | `4,188` (`5.51%`) | `90.00%` | `3,312` (`9.60%`) |

- **Paired field-clustered 95% CIs (`iso20`, locked `0.3446`):**
  - vs `frozen_second` (dev-90%): `-40.93%` flaws (`ratio 0.5907`, CI `[0.5376, 0.6628]`), `+2.27` pp stars kept (CI `[+1.51, +3.23]`).
  - vs `phase1_full` (dev-90%): `-28.08%` flaws (`ratio 0.7192`, CI `[0.6629, 0.7767]`), `+2.46` pp stars kept.
  - vs APPLAUSE `0.9`: `-78.39%` flaws (`ratio 0.2161`, CI `[0.1807, 0.2484]`), `+19.06` pp stars kept.
  - At matched exact 90% star recall: `-51.61%` vs `frozen_second` (CI `[0.4392, 0.5452]`) and `-89.30%` vs APPLAUSE.
- **Per-station (`iso20`, locked `0.3446` vs `frozen_second` dev-90%):**
  - South Africa (`203`, `39,081` flaws): `6.29%` vs `8.57%` (`-26.6%`), stars `93.5%` vs `90.5%`.
  - New Zealand (`204`, `26,777` flaws): `7.55%` vs `14.25%` (`-47.0%`), stars `94.8%` vs `92.7%`.
  - Argentina (`205`, `10,210` flaws): `9.15%` vs `19.64%` (`-53.4%`), stars `88.8%` vs `89.0%`.
- **Every sealed field (`11/11`) beat `frozen_second` and `phase1_full`.**

## Confirmation B: 450 unused Bamberg near-ecliptic plates (`473` SkyBoT asteroids, `0.019%` chance rate)

| Expected trail (`3,600 s` exposure) | `n` | `plate_flaw_bamberg_v1` (`0.3446`) | `frozen_second` (`0.308`) | APPLAUSE `0.9` | `gbdt_local_psf` |
|---|---|---|---|---|---|
| `< 1.5` px (static-like, primary) | `40` | `92.5%` (`37`) | `95.0%` (`38`) | `95.0%` (`38`) | `90.0%` (`36`) |
| `1.5` to `3.0` px | `51` | `90.2%` (`46`) | `94.1%` (`48`) | `78.4%` (`40`) | `86.3%` (`44`) |
| `3.0` to `5.0` px | `80` | `93.8%` (`75`) | `95.0%` (`76`) | `91.2%` (`73`) | `87.5%` (`70`) |
| **Pooled `< 5.0` px** | **`171`** | **`92.4%` (`158`)** | **`94.7%` (`162`)** | **`88.3%` (`151`)** | **`87.7%` (`150`)** |
| `5.0` to `8.0` px (trailed) | `156` | `77.6%` (`121`) | `91.7%` (`143`) | `85.9%` (`134`) | `63.5%` (`99`) |
| `>= 8.0` px (long streak) | `146` | `60.3%` (`88`) | `90.4%` (`132`) | `69.9%` (`102`) | `47.3%` (`69`) |

On the `n = 40` `< 1.5` px slice, the `-2.5` pp difference (`37/40` vs `38/40`) had a wide plate-clustered lower 95% bound (`-10.26` pp), formally missing our `-3` pp statistical bound due to sample size. Past `5` px, recall drops cleanly as trailed asteroids diverge from the circular local star PSF.

## Confirmation C: Hamburg `110/111` zero-shot transfer (`FAIL_BAMBERG_ONLY`)

Across `7/8` usable Hamburg fields (`55` plates, `45,967` `iso20` flaws), zero-shot transfer fails across all Bamberg-trained CNNs due to higher star-center contrast (`-50.0` vs Bamberg `-35`) and different Schmidt/astrograph plate grain:

| Classifier | `iso20` keep at Bamberg cutoff | `iso20` fpr at matched 90% Hamburg recall | `iso60` fpr at matched 90% Hamburg recall |
|---|---|---|---|
| APPLAUSE (`0.9` / matched 90%) | `70.48%` | `69.02%` | `74.82%` |
| `gbdt_local_psf` (zero pixels) | `49.05%` | `38.46%` | `43.58%` |
| `frozen_second` (Bamberg CNN) | `20.33%` | `88.75%` | `81.50%` |
| `phase1_full` (Bamberg CNN) | `21.62%` | `86.50%` | `75.17%` |
| `plate_flaw_bamberg_v1` | `38.74%` | `70.10%` | `52.29%` |

## Pre-release blind visual spot-check (`100` Confirmation A errors)

We inspected `100` shuffled Confirmation A errors side-by-side with their local star-PSF templates (`50` passed flaws + `50` rejected stars across all `11` fields; `spike/results/confirm_a_review_sheet.png` and `confirm_a_review_key.json`) before revealing labels. No pipeline or label-inversion defects appeared:

- **Passed flaws (`50` cells, median `mag_auto = 10.96`):** `39/50` (`78%`) are faint (`>= 10.5` mag) compact emulsion grains near the single-exposure limit; `6/50` have high confidence (`logit >= 3.0`), including star-like detections matching the local PSF shape (`#23` mag `8.91`, `#59` mag `7.69`), consistent with `< 10%` uncataloged or blended sources in the `iso20` flaw pool.
- **Rejected stars (`50` cells, median `mag_auto = 10.00`):** `21/50` are faint (`>= 10.5` mag) low-SNR or bright-halo detections, `13/50` sit near the `0.3446` boundary (`logit` in `[0.0, 0.345)`), and `10/50` are bright saturated stars (`< 8.5` mag), including `4`th-magnitude cores with scanner readout banding (`#56`, `#83`, `#96`).

## Measured local single-core CPU speed and ONNX parity

Measured on a Hetzner x86_64 CPU (`1` thread, end-to-end including deterministic `normalize_patch_i8()` and 3-channel residual construction across `4,096` cutouts):

- **ONNX Runtime (`plate_flaw_bamberg_v1.onnx`, `338 KB`):** `2,753` cutouts/s (`363.2 ms` per 1,000 cutouts). Max logit difference vs unfused PyTorch: `1.9e-6`. Singleton-vs-batch max difference: `0.0`.
- **PyTorch fused (`models/third/network_{0,1,2}.pt`, `401 KB`):** `1,880` cutouts/s (`531.9 ms` per 1,000 cutouts).
- Pareto plots and CSV: `eval/pareto_metrics.csv`, `eval/pareto_flaws_vs_size.{png,svg}`, and `eval/pareto_flaws_vs_latency.{png,svg}`.

# Cycle 2 sealed cross-archive results (`plate_flaw_applause_tabular_v1`)

All numbers below come from freezing `T2_multi` (`spike/data/phase1/cycle2/t1_phase1/models/t2_multi.joblib`, SHA-256 `7c226b29c149957aaca59959a8e77c139cd975c42a66c941a13e6f36419993c1`) after Phase 1 development on `106` (Hamburg AG), `102` (Hamburg Grosser Schmidt), and Bamberg `dev_expanded`, then running a single-use sealed confirmation on `301` (Tartu Old Observatory) and `401` (Tautenburg 2m Schmidt, 5 overlapping strips/plate) with zero FITS downloads and zero threshold changes. Full JSON traces live in `spike/results/cycle2_track1_phase1_eval.json` and `spike/results/cycle2_confirm_301_401_eval.json`.

## Single-use sealed confirmation (`301` Tartu and `401` Tautenburg, verdict `PASS_PORTABLE_APPLAUSE`)

| Sealed observatory | Usable fields (plates) | Isolated stars / flaws | Contam | `APPLAUSE` (90%) | `T0_bamberg` (22f) | `T1_multi` (9r) | `plate_flaw_applause_tabular_v1` | Reduction vs `APPLAUSE` (95% CI) | Wins |
|---|---|---|---:|---:|---:|---:|---:|---|---:|
| `301` Tartu (all `12` fields) | `12/12` (`42/48`) | `55,795` / `13,537` | `0.02%` | `53.21%` | `26.48%` | `29.74%` | **`14.77%`** | **`-72.25%`** (`[0.177, 0.398]`) | **`12/12`** |
| `301` Tartu (`5` pure native) | `5/5` (`18/20`) | `28,905` / `5,333` | `0.04%` | `58.30%` | `23.48%` | `23.29%` | **`9.60%`** | **`-83.53%`** (`[0.142, 0.238]`) | **`5/5`** |
| `401` Tautenburg (`5`-strip) | `12/12` (`48/48`, `239` strips) | `800,399` / `8,768` | `1.46%` | `43.15%` | `18.02%` | `13.15%` | **`9.95%`** | **`-76.95%`** (`[0.149, 0.311]`) | **`12/12`** |

### Deployed zero-label operating points (`301` and `401`)

| Sealed archive | `APPLAUSE >= 0.90` (star / faint / flaw / fl/pl / ops) | `T0_bamberg` fixed (star / faint / flaw) | `high-precision` fixed `>= 0.1959` (star / faint / flaw / fl/pl / ops) | `recall-safe` shrunk upper-mode (PRIMARY) |
|---|---|---|---|---|
| `301` Tartu (`42` plates) | `83.9%` / `74.0%` / `39.9%` / `129` / `600` | `49.1%` / `16.9%` / `4.8%` | **`89.7%` / `84.3%` / `14.5%` / `47` / `480`** | **`92.5%` / `88.0%` / `24.1%` / `78` / `559`** |
| `301` Tartu (`5` native, `18` pl) | `81.4%` / `72.2%` / `40.5%` / `120` / `352` | `41.6%` / `10.4%` / `3.2%` | **`89.0%` / `84.2%` / `8.9%` / `26` / `163`** | **`92.5%` / `89.0%` / `13.0%` / `39` / `205`** |
| `401` Tautenburg (`48` plates) | `94.8%` / `94.0%` / `48.8%` / `89` / `1,369` | `61.6%` / `39.7%` / `6.3%` | **`94.9%` / `91.8%` / `14.6%` / `27` / `1,314`** | **`98.1%` / `97.5%` / `22.6%` / `41` / `1,578`** |

- Equal-archive mean star retention under `recall-safe` mode: **`95.29%`** (`>= 90%` gate passed).
- Cross-strip deduplication on `401` (`2.0"` sky KD-tree keeping larger `dist_edge`) removed `273,791` seam duplicates across `239` solved strips.

## Unseen development archives (Cycle 2 Phase 1)

| Development set | `APPLAUSE` (90%) | `T0_bamberg` (22f) | `T1_multi` (9r) | `plate_flaw_applause_tabular_v1` | Reduction vs `APPLAUSE` (95% CI) |
|---|---:|---:|---:|---:|---|
| `106` Hamburg AG (`8` fields, `28` usable pl) | `61.8%` | `56.3%` | `53.8%` | **`33.1%`** | **`-46.5%`** (`[0.420, 0.737]`) |
| `102` Hamburg Gr. Schmidt (`8` deep fields, `32` pl) | `49.7%` | `19.8%` | `18.5%` | **`9.4%`** | **`-81.2%`** (`[0.150, 0.276]`) |
| Bamberg `dev_expanded` (`12` fields, `90` pl) | `37.4%` | `9.7%` | `19.7%` | **`6.7%`** | **`-82.1%`** (`[0.156, 0.200]`) |

## Measured local single-core CPU speed and ONNX parity (`plate_flaw_applause_tabular_v1.onnx`)

Measured on a Hetzner x86_64 CPU (`1` thread) on full 5-strip Tautenburg plate `p71826` (`131,275` deduplicated detections):

- **ONNX Runtime (`plate_flaw_applause_tabular_v1.onnx`, `481 KB`):** `16,747` candidates/s end-to-end (`59.7 ms` per 1,000 candidates: `7.015 s` feature extraction + `0.824 s` scoring; `159,394` candidates/s score-only).
- **Exact parity vs frozen `scikit-learn` (`t2_multi.joblib`):** max logit difference `5.83e-6`, `0` classification flips across `131,275` detections, `3.87e-6` max difference under 15% random `NaN` stress, and `0.0` singleton-vs-batch difference.
- Pareto plots and CSV: `eval/pareto_applause_tabular_metrics.csv`, `eval/pareto_cross_archive_flaws.{png,svg}`, and `eval/pareto_cross_archive_latency.{png,svg}`.

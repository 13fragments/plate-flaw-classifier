# Evaluation results

The catalog model (T2) separated recurring Gaia matches from isolated, nonrepeating detections on selected plates from two held-out archives. **A real outburst can meet the flaw definition.** These tests cannot estimate how many physical defects, transients, or unique objects the filter removes.

## Catalog model on Tartu and Tautenburg

Training for `plate_flaw_applause_tabular_v1` used Bamberg and Hamburg catalogs. To choose the model and operating rules we used Hamburg 106 and 102 and the expanded Bamberg development set. Before confirmation we screened archive metadata. Both confirmation sets are now retired. [Provenance](../PROVENANCE.md) covers training, selection, and possible sharing of reference plates.

### Which detections count?

On solved direct exposures, we divided the scan into a 6 × 6 grid. Each usable cell had to recover at least 65% of bright Gaia stars and have coverage from at least eight primary reference plates, or all of them if fewer were available. After excluding edges and nonfinite magnitudes, the [evaluator](../spike/run_cycle2_confirm_301_401.py) assigned three labels.

- **STAR** requires a Gaia DR3 match at the plate epoch and a detection on at least 30% of covering primary references.
- **FLAW** requires no Gaia source within the veto radius, no nearby detection on a primary reference, and a magnitude at least as bright as the 95th percentile of matched detections on the plate. This is a proxy for a defect.
- **OPEN** covers the remaining usable detections, including ambiguous matches and faint sources.

Matching distances depend on the scan. Let `p` denote arcseconds per pixel and `σ` the astrometric error in arcseconds, using `p` when the error is missing. The match radius is `max(5σ, 2.5p)` clipped to 2.5–30 arcseconds. The veto radius is the larger of 1.5 times the match radius and `4p`, capped at 40 arcseconds.

For isolation, the evaluator takes four times the median flux radius in angular units, clipped to 5–25 arcseconds. It permits no second detection and at most one Gaia source inside that radius.

We restricted STAR and FLAW to isolated detections. Per plate we sampled up to 5,000 isolated STAR, 8,000 isolated FLAW, and 3,500 usable OPEN rows. Each row represents its eligible class count divided by its sample count. Rates pool these weights.

The eligible counts below precede sampling. For example, at most 240,000 of the 800,399 eligible Tautenburg star rows entered the comparison. One object can contribute many rows.

| Archive | Fields | Contributing plates | Mean fraction of valid cells passing | Eligible STAR | Eligible FLAW | Mean excess recurrence estimate |
|---|---:|---:|---:|---:|---:|---:|
| Tartu 301 | 12 | 42/48 | 35.7% | 55,795 | 13,537 | 0.02% |
| Tartu same-archive subset | 5 | 18/20 | — | 28,905 | 5,333 | 0.04% |
| Tautenburg 401 | 12 | 48/48 | 68.3% | 800,399 | 8,768 | 1.46% |

Six Tartu plates had no usable cells. Fractions count grid cells without weighting for sky area. Of the twelve Tartu fields, five used only same-archive references and seven allowed reference candidates from training archives.

Two additional reference plates check whether proxy flaws recur. The audit subtracts chance matches estimated at eight shifted positions, clips negative excess to zero, and divides by repeat-star detection efficiency with a floor of 0.2. Plates with no covered flaws contribute zero to the plate mean. Tautenburg field `c401_f04` averaged 11.86%, with one plate at 24.95%. **This audit cannot detect a genuine one-time event.** There is no independent estimate of label purity.

### Ranking at nominal 90% star retention

For each method and archive we used labeled stars to find the weighted 10th percentile of scores. Scores equal to the threshold pass, so ties can raise retention. T2 thresholds were 0.1652 in Tartu and 0.6618 in Tautenburg. The archived results round thresholds to four decimals, including a Tartu APPLAUSE threshold displayed as 0.0000. Do not use these rounded values to reproduce decisions.

Each percentage below is the fraction of proxy flaws passing. APPLAUSE supplies `model_prediction`. T0 uses 22 features and Bamberg training. T1 uses 9 features and the same training archives as the 64-feature T2.

| Archive | APPLAUSE | T0 | T1 | T2 | Relative reduction vs APPLAUSE | T2/APPLAUSE ratio (95% CI) |
|---|---:|---:|---:|---:|---:|---:|
| Tartu | 53.21% | 26.48% | 29.74% | **14.77%** | 72.25% | 0.278 (0.177–0.398) |
| Tartu same-archive subset | 58.30% | 23.48% | 23.29% | **9.60%** | 83.53% | 0.165 (0.142–0.238) |
| Tautenburg | 43.15% | 18.02% | 13.15% | **9.95%** | 76.95% | 0.231 (0.149–0.311) |

To estimate uncertainty, the [paired bootstrap](../spike/eval_cycle2_track1.py) resampled whole fields 2,000 times and refit both thresholds in each draw. Intervals run from the 2.5th to the 97.5th percentile of the pass-rate ratio. Only variation across the selected fields within each archive enters these estimates. Label uncertainty and differences between instruments remain outside their scope.

The absolute gaps are 38.44 and 33.20 percentage points. At fixed star samples and cutoffs, removing one mislabeled row can reduce the difference in passed weight by at most that row's weight. Erasing the gaps by exclusion alone would require removing at least 38.44% and 33.20% of the respective weighted flaw pools, all in the most adverse direction. Even a gap this large could coexist with complete loss of a rare subclass.

A separate calculation refit both thresholds **inside each labeled field**. T2 passed fewer proxy flaws than APPLAUSE in 12 of 12 Tartu and 12 of 12 Tautenburg fields. The 24 comparisons say how well the scores rank detections. They give no win count for either CLI mode.

### Operating rules without test labels

The study compares APPLAUSE `model_prediction >= 0.90` with two T2 rules. The adaptive rule (`recall-safe`) estimates a threshold from likely stars on the plate. The fixed rule (`high-precision`) uses logit ≥ 0.1959. The mode names promise no minimum recall or precision. Faint stars have magnitude rank ≥ 0.75 relative to the anchor distribution.

**Load** estimates how many isolated FLAW and usable OPEN rows survive per contributing plate. It excludes STAR and nonisolated labeled rows. It measures neither all survivors nor time spent reviewing them. The 95th percentiles are descriptive statistics for 42 and 48 plates.

| Archive | Rule | Stars kept | Faint stars kept | Proxy flaws passed | Mean load | 95th percentile |
|---|---|---:|---:|---:|---:|---:|
| Tartu | APPLAUSE ≥ 0.90 | 83.85% | 74.04% | 39.91% | 599.7 | 2,407.1 |
| Tartu | Adaptive T2 | 92.46% | 88.00% | 24.11% | 558.7 | 4,276.8 |
| Tartu | Fixed T2 | 89.67% | 84.33% | 14.46% | 479.9 | 2,835.1 |
| Tautenburg | APPLAUSE ≥ 0.90 | 94.81% | 94.00% | 48.76% | 1,368.8 | 3,985.6 |
| Tautenburg | Adaptive T2 | 98.13% | 97.45% | 22.64% | 1,577.6 | 4,742.7 |
| Tautenburg | Fixed T2 | 94.86% | 91.79% | 14.61% | 1,313.6 | 3,898.6 |

Adaptive T2 lowered the proxy flaw pass rate by 39.6% and 53.6% relative to APPLAUSE at different star retentions. Mean load fell 6.8% in Tartu and rose 15.3% in Tautenburg. The 95th percentile rose 77.7% and 19.0%, respectively. Fixed T2 on Tautenburg kept a similar fraction of stars overall while losing 2.21 percentage points among faint stars. We lack paired intervals for these operating comparisons.

The [confirmation results](../spike/results/cycle2_confirm_301_401_eval.json) met the [December 23 protocol](../docs/experiments.md) for the recurrence audit, ranking, adaptive retention and proxy flaw rate, and speed. Adaptive star retention averaged 95.29% with equal archive weights. The protocol imposed no limit on OPEN workload.

### Where the CLI differs

The evaluator computed features per strip, removed 273,791 duplicate detections across 239 solved Tautenburg strips within 2 arcseconds, retained the detection farther from an edge, and sampled up to 2,500 anchors per physical plate to set the adaptive threshold. The [CLI](../classify_applause_catalog.py) uses all anchors in each file. Separate strips get separate thresholds. Combining raw strips before feature extraction puts unrelated pixel coordinates in the same neighbor search.

Changing the anchor sample changed up to 5.733% of decisions on one Hamburg 106 development plate and 3.869% on Hamburg 102. The effect on confirmation archives is unknown. Anchor sampling for the threshold does not affect the ranking comparison or fixed cutoff. On the [worked Tartu example](../config_applause_tabular.json), the recorded star retention was 86.21% adaptive and 61.49% fixed.

### Development results at matched retention

| Development set | `APPLAUSE` (90%) | `T0_bamberg` (22f) | `T1_multi` (9r) | `plate_flaw_applause_tabular_v1` | Change vs APPLAUSE (95% CI for ratio) |
|---|---:|---:|---:|---:|---|
| `106` Hamburg AG (`8` fields, `28` usable pl) | `61.8%` | `56.3%` | `53.8%` | **`33.1%`** | **`-46.5%`** (`[0.420, 0.737]`) |
| `102` Hamburg Gr. Schmidt (`8` deep fields, `32` pl) | `49.7%` | `19.8%` | `18.5%` | **`9.4%`** | **`-81.2%`** (`[0.150, 0.276]`) |
| Bamberg `dev_expanded` (`12` fields, `90` pl) | `37.4%` | `9.7%` | `19.7%` | **`6.7%`** | **`-82.1%`** (`[0.156, 0.200]`) |

The [development evaluator](../spike/eval_cycle2_track1.py) omitted workload and faint retention from its automated verdict. On Hamburg 102 the adaptive rule increased mean load from 9,993 to 12,540 rows per plate (+25.5%), failing the written workload condition. The earlier all-pass summary was incorrect. The later confirmation used a separate protocol. See the [development results](../spike/results/cycle2_track1_phase1_eval.json).

### CPU measurement and export check

On Tautenburg plate `p71826`, the [export script](../spike/package_applause_tabular.py) combined an earlier 7.015 s feature measurement with 0.824 s of ONNX scoring for 131,275 rows on one x86-64 CPU core. That gives 16,747 detections/s for features plus scoring and 159,394/s for scoring alone. Retrieval, cross-matching, seam handling, routing, and file I/O fall outside that estimate.

On those precomputed features, ONNX and scikit-learn logits differed by at most 5.83 × 10⁻⁶ with zero decision changes at 0.1959. The maximum difference with 15% random missing inputs was 3.87 × 10⁻⁶. This check covers the score export only. See the [catalog comparison data](pareto_applause_tabular_metrics.csv).

## Bamberg pixel model

**The combined primary test failed.** The plan required both the field comparison (A) and the slow-asteroid comparison (B) to pass. The CNN passed A and missed B. The separate Hamburg transfer test (C) also failed. All three sets are retired. See the [experiment log](../docs/experiments.md) and [saved results](../spike/results/).

### A. Bamberg Southern Sky Patrol

Eleven of twelve fields contributed 100 plates. No reference plate in `f_16_m26` passed the 65% astrometric check. The columns use 20 and 60 arcsecond isolation cuts. The [Bamberg labeler](../spike/build_phase1_data.py) required ten covering references and omitted the later T2 magnitude limit for proxy flaws.

We selected the CNN cutoff of 0.3446 on development data. Rows marked matched use confirmation labels. Unlike the catalog analysis, the Bamberg bootstrap held matched thresholds fixed during resampling.

| Classifier and cutoff | `iso20` stars kept | `iso20` flaws (`76,068`) | `iso60` stars kept | `iso60` flaws (`34,492`) |
|---|---|---|---|---|
| APPLAUSE at `0.9` | `74.25%` | `25,065` (`32.95%`) | `80.44%` | `19,309` (`55.98%`) |
| APPLAUSE matched-90% (exact on Confirmation A) | `90.00%` | `39,158` (`51.48%`) | `90.00%` | `23,535` (`68.23%`) |
| `gbdt_local_psf` (zero pixels, dev-90%) | `90.06%` | `10,184` (`13.39%`) | `90.89%` | `6,433` (`18.65%`) |
| `frozen_second` (`78.8k`, 1-cutout, dev-90%) | `91.05%` | `9,171` (`12.06%`) | `91.95%` | `6,612` (`19.17%`) |
| `phase1_full` (`78.8k`, 1-cutout, dev-90%) | `90.86%` | `7,532` (`9.90%`) | `91.39%` | `5,736` (`16.63%`) |
| **`plate_flaw_bamberg_v1` (`0.3446` locked)** | **`93.31%`** | **`5,417` (`7.12%`)** | **`94.47%`** | **`4,418` (`12.81%`)** |
| `plate_flaw_bamberg_v1` (matched 90%) | `90.00%` | `4,188` (`5.51%`) | `90.00%` | `3,312` (`9.60%`) |

- **Paired field-clustered 95% CIs (`iso20`, locked `0.3446`):**
  - vs `frozen_second` (dev-90%): `-40.93%` flaws (`ratio 0.5907`, CI `[0.5376, 0.6628]`), `+2.27` pp stars kept (CI `[+1.51, +3.23]`).
  - vs `phase1_full` (dev-90%): `-28.08%` flaws (`ratio 0.7192`, CI `[0.6629, 0.7767]`), `+2.46` pp stars kept.
  - vs APPLAUSE `0.9`: `-78.39%` flaws (`ratio 0.2161`, CI `[0.1807, 0.2484]`), `+19.06` pp stars kept.
  - At matched 90% star recall: `-51.61%` vs `frozen_second` (CI `[0.4392, 0.5452]`) and `-89.30%` vs APPLAUSE.
- **Per-station (`iso20`, locked `0.3446` vs `frozen_second` dev-90%):**
  - South Africa (`203`, `39,081` flaws): `6.29%` vs `8.57%` (`-26.6%`), stars `93.5%` vs `90.5%`.
  - New Zealand (`204`, `26,777` flaws): `7.55%` vs `14.25%` (`-47.0%`), stars `94.8%` vs `92.7%`.
  - Argentina (`205`, `10,210` flaws): `9.15%` vs `19.64%` (`-53.4%`), stars `88.8%` vs `89.0%`.
- **The CNN passed fewer proxy flaws in all 11 fields than `frozen_second` and `phase1_full`.**

### B. Moving objects on 450 near-ecliptic plates

The 473 matched detections represent 194 asteroids. The estimated chance match rate was 0.019%. The primary comparison used only predicted trails shorter than 1.5 pixels.

| Expected trail (`3,600 s` exposure) | `n` | `plate_flaw_bamberg_v1` (`0.3446`) | `frozen_second` (`0.30764`) | APPLAUSE `0.9` | `gbdt_local_psf` |
|---|---|---|---|---|---|
| `< 1.5` px (static-like, primary) | `40` | `92.5%` (`37`) | `95.0%` (`38`) | `95.0%` (`38`) | `90.0%` (`36`) |
| `1.5` to `3.0` px | `51` | `90.2%` (`46`) | `94.1%` (`48`) | `78.4%` (`40`) | `86.3%` (`44`) |
| `3.0` to `5.0` px | `80` | `93.8%` (`75`) | `95.0%` (`76`) | `91.2%` (`73`) | `87.5%` (`70`) |
| **Pooled `< 5.0` px** | **`171`** | **`92.4%` (`158`)** | **`94.7%` (`162`)** | **`88.3%` (`151`)** | **`87.7%` (`150`)** |
| `5.0` to `8.0` px (trailed) | `156` | `77.6%` (`121`) | `91.7%` (`143`) | `85.9%` (`134`) | `63.5%` (`99`) |
| `>= 8.0` px (long streak) | `146` | `60.3%` (`88`) | `90.4%` (`132`) | `69.9%` (`102`) | `47.3%` (`69`) |

The CNN kept 37/40 versus 38/40 for `frozen_second`. The difference was −2.5 percentage points. The one-sided 95% plate-clustered lower bound was −10.26 points, below the required −3. The 158/171 result below 5 pixels is supplementary. It cannot replace the primary comparison. This experiment provides no moving-object result for T2.

### C. Transfer to Hamburg 110 and 111

Seven of eight fields contributed 55 plates and 45,967 isolated proxy flaws. On December 21, [amendment 905ed58](https://github.com/13fragments/plate-flaw-classifier/commit/905ed584e219df612eef3d0346bf580c4cffcbc6) adapted the grid to the smaller Hamburg field, including circular Schmidt plates. It reduced the required fraction of good cells for references from 0.80 to 0.55 and the fallback from 0.65 to 0.40. The image threshold fell from 0.30 to 0.25. The record does not establish which interim results were visible when these limits changed.

The locked CNN retained only 38.74% of stars. At matched retention it passed more proxy flaws than APPLAUSE under the 20 arcsecond cut.

The tree baseline here predates T2. Contrast, scanner response, and grain are possible explanations for the difference between archives. This experiment did not isolate a cause.

| Classifier | `iso20` keep at Bamberg cutoff | `iso20` flaw pass rate at matched 90% Hamburg recall | `iso60` flaw pass rate at matched 90% Hamburg recall |
|---|---|---|---|
| APPLAUSE (`0.9` / matched 90%) | `70.48%` | `69.02%` | `74.82%` |
| `gbdt_local_psf` (zero pixels) | `49.05%` | `38.46%` | `43.58%` |
| `frozen_second` (Bamberg CNN) | `20.33%` | `88.75%` | `81.50%` |
| `phase1_full` (Bamberg CNN) | `21.62%` | `86.50%` | `75.17%` |
| `plate_flaw_bamberg_v1` | `38.74%` | `70.10%` | `52.29%` |

### Error inspection and CPU measurement

We inspected 50 passed proxy flaws and 50 rejected stars from A in shuffled order before revealing their labels. Of the 50 passed flaws, 39 had `mag_auto >= 10.5` and six scored at least 3.0. Of the 50 rejected stars, 21 had `mag_auto >= 10.5` and ten were brighter than 8.5. This selected error sample cannot estimate contamination in the full label pool.

On 4,096 cutouts, one x86-64 CPU core processed 2,753 cutouts/s with the 338,140-byte ONNX model and 1,880/s with fused PyTorch. The measurement included normalization and residual construction. The maximum ONNX logit difference from unfused PyTorch was 1.9 × 10⁻⁶. See the [Bamberg comparison data](pareto_metrics.csv).

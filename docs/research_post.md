# Sorting dust from stars on century-old glass plates

Between 1893 and 1998, astronomers exposed hundreds of thousands of photographic glass plates across Europe and the southern hemisphere. Today those plates sit online as high-resolution scans and source catalogs inside APPLAUSE DR4 [1]. Before anyone can search those archives for fading stars, historical novae, or moving bodies, software has to separate real astronomical sources from dust specks, scratches, and emulsion blemishes.

We built and released two small open-weight classifiers for that task and tested both on single-use sealed plate fields across four observatories: Bamberg, Hamburg, Tartu, and Tautenburg. Our second model reads only the existing SExtractor catalog columns in APPLAUSE DR4 and never downloads a pixel scan. On two unseen observatories held out until final testing, that 481 KiB tabular model cut labeled flaws at matched 90% star retention by 72.3% at Tartu and 77.0% at Tautenburg, winning every sealed field while running at 16,747 detections per second on one CPU core.

The failures shaped our tools just as much as the wins did. Our first pixel-based neural network cut flaws deeply on Bamberg but collapsed to 38.7% star retention when moved zero-shot to Hamburg. A separate streak detector for trailed asteroids failed its workload gate and was stopped early. Even on development plates where our tabular model kept 151 of 158 detected variable-star epochs, simple cross-epoch swing ranking still placed zero targets in the top ten slots per field because flagged sources and bright stars crowd the top ranks.

## 1.0 The problem

Every historical photographic plate holds two overlapping populations of bright spots. One population consists of real stars and solar-system bodies recorded in silver halide grains during the night. The other consists of physical defects on the glass or emulsion, including dust, lint, drying marks, scratches, and scanning artifacts that mimic faint stars to an automated source extractor.

APPLAUSE DR4, maintained by the Leibniz Institute for Astrophysics Potsdam together with its partner observatories, includes a per-detection neural score called `nn_class` for every cataloged object [1]. At its standard cutoff, that baseline removes obvious scratches and long streaks, yet it still lets through a third to two-thirds of isolated bright flaws across the archives we measured. Manually inspecting tens of thousands of single-epoch false positives per sky field makes archival surveys slow for small research teams.

Our work tested three practical questions in sequence. First, we checked whether a small model comparing each detection against the typical star shape on the same plate could cut flaw rates far below `nn_class` without dropping real stars. Second, we tested whether that filter could survive a move to an unseen telescope, emulsion, and scanner without retraining or downloading multi-gigabyte FITS scans. Third, once a filter finishes scoring a field, we audited what remains in the candidate list when an astronomer inspects real historical plates.

To keep every measurement trustworthy, we separated development fields from single-use sealed confirmation fields throughout the study. After early setup runs in Phase 0, where the initial `test_cen` field was inspected more than once while stabilizing our definitions, every confirmation split in Phase 3 and Cycle 2 was preregistered with fixed code, locked cutoffs, and explicit pass rules before touching the sealed data [8].

## 2.0 First attempt: a pixel model for Bamberg

A glass plate is never a uniform digital sensor. Guiding drift, optical distortion near the corners, focus shifts, and night-to-night seeing give each plate its own star profile. A single-cutout neural network views one small pixel stamp in isolation and has to guess whether a slightly elongated spot is a dust grain or a real star on a badly tracked night.

Our first release, `plate_flaw_bamberg_v1`, removes that guesswork by building a local star reference right on the plate [2]. For every candidate stamp, the pipeline selects clean neighboring stars from the same corner of the plate, aligns them at subpixel precision, and stacks them into a registered median reference image (`spike/preprocessing.py`). The network inspects that local median reference alongside the target cutout and nine summary numbers describing local star shape and size. It combines three independent seeds of a fused depthwise-separable convolutional network totaling 82,707 parameters, taking 330 KiB on disk in ONNX format and scoring 2,753 cutouts per second on a single CPU core.

We locked the operating cutoff on Bamberg development fields and tested the ensemble once on `sealed_confirm_a_bamberg`, covering eleven usable sky fields across Bamberg stations in South Africa, New Zealand, and Argentina. One of twelve candidate fields was dropped before scoring because its astrometry failed. At the locked cutoff, the plate-aware network raised star retention above both baselines while dropping labeled flaw pass rates to 7.12%, beating the single-cutout network on every single field and cutting APPLAUSE's flaw rate by more than three-quarters. At exact matched 90% star recall on those same sealed fields, the plate-aware network passed 5.51% of flaws against 11.38% for the single-cutout CNN, 13.36% for a pixel-free local-PSF boosted tree, and 51.48% for APPLAUSE DR4. Across its three training seeds, matched-90% flaw pass rates sat tightly between 5.98% and 6.15%.

| Sealed Bamberg test | Model / operating point | Star or asteroid kept | Flaw pass rate | Key check |
|---|---|---:|---:|---|
| Confirm A (11 fields, 100 plates, locked) | Plate-aware CNN (`0.3446`, `330 KiB` ONNX / `392 KiB` PyTorch) | 93.31% | 7.12% (`5,417 / 76,068`) | Won 11/11 fields vs single-cutout (`-40.93%`, CI `0.538–0.663`) |
| Confirm A (11 fields, locked) | Single-cutout CNN / APPLAUSE `>= 0.90` | 91.05% / 74.25% | 12.06% / 32.95% | Star gain `+2.27 pp` (CI `+1.51` to `+3.23`) vs single-cutout; `-78.39%` flaws vs APPLAUSE |
| Confirm A (matched 90% star recall) | Plate-aware / single-cutout / local-PSF GBDT / APPLAUSE | 90.00% | 5.51% / 11.38% / 13.36% / 51.48% | `-89.30%` vs APPLAUSE (`-51.61%` vs single-cutout, CI `0.439–0.545`) |
| Confirm A stations (`203` / `204` / `205`) | Plate-aware CNN (`0.3446`) | 93.50% / 94.78% / 88.75% | 6.29% / 7.55% / 9.15% | South Africa / New Zealand / Argentina |
| Confirm B primary (`< 1.5` px, `n = 40`, 19 bodies) | Plate-aware vs single-cutout & APPLAUSE | 92.5% (`37/40`) vs 95.0% (`38/40`) | — | **Primary gate failed** (`confirm_b_passed: false`, lower CI `-10.26 pp` vs `-3 pp`) |
| Confirm B supplementary (`1.5–5` / `< 5` px) | Plate-aware vs APPLAUSE | 92.4% (`121/131`) / 92.4% (`158/171`) | — | APPLAUSE: `86.3%` (`113/131`) / `88.3%` (`151/171`); single-cutout `94.7%` |
| Confirm B streaks (`5–8` / `>= 8` px) | Plate-aware (`n = 156` / `n = 146`) | 77.6% / 60.3% | — | Pooled `>= 1.5` px: `76.21%` (`330/433`) vs single-cutout `92.15%` (`399/433`) |

Two companion sealed tests revealed where the pixel approach breaks down. In Confirmation B, we queried IMCCE SkyBoT [5] across 450 sealed near-ecliptic Bamberg plates and matched 473 observations of 194 distinct asteroids, with a tiny shifted-position chance rate across more than ten thousand trials. Our preregistered primary gate tested slow asteroids moving under one and a half pixels during exposure (`n = 40` observations of 19 distinct asteroids across 23 plates). Even though the locked model kept 37 of 40 observations against 38 of 40 for both baselines, the small sample gave a wide one-sided lower confidence bound of `-10.26` percentage points against our `-3` percentage point noninferiority floor, so Confirmation B failed its primary gate (`confirm_b_passed: false`).

A supplementary breakdown by predicted trail length explains why. Retention held steady near 92.4% below five pixels of motion, then fell to 77.6% on moderate streaks and 60.3% on long streaks of eight pixels or more. Because the plate-aware network checks each candidate against round stars on the same plate, it penalizes asteroids that stretch away from the local star profile.

Confirmation C hit a harder wall. When we ran the frozen Bamberg pixel network zero-shot on seven usable sealed Hamburg fields from archives 110 and 111 (55 plates and 45,967 isolated flaws), locked star retention collapsed to 38.7%. Even after re-tuning the cutoff to exact matched 90% star recall, the pixel CNN passed 70.1% of flaws against 69.0% for APPLAUSE. On those exact same Hamburg plates, our simple pixel-free local-PSF boosted tree passed just 38.5% of flaws. Pixel stamps had overfit Bamberg's scanner tone curve and emulsion grain, whereas relative shape ratios from the catalog survived the jump to a different telescope.

## 3.0 Going zero-pixel across observatories

In Cycle 2 we discarded pixel images altogether and built `plate_flaw_applause_tabular_v1` directly on the standard SExtractor measurement columns already published in APPLAUSE DR4 [3]. Leaving FITS scans behind removed two bottlenecks at once. Scoring a plate no longer requires downloading hundreds of megabytes of image files over the network, and replacing raw pixel values with dimensionless plate-relative ratios strips away telescope focal length, pixel scale, exposure depth, and scanner gain before a decision tree ever sees a row.

For each plate, the feature pipeline runs an unsupervised anchor pass that needs no labels and no external star catalog. It identifies clean interior detections inside the main star size-and-shape locus, computes local sky-cell medians and interquartile spreads on a coarse spatial grid, and describes every detection using 64 strictly unit-free features. Those features cover axis ratios, aperture flux concentration ratios, local star-profile z-scores, sky-contrast ratios, and within-plate brightness ranks.

We trained a 250-tree gradient-boosted model on three labeled archives: Bamberg South, Bamberg North, and Hamburg Lippert. Exported as a single 481 KiB ONNX `TreeEnsembleRegressor`, it reproduces scikit-learn scores within floating-point noise with zero classification flips and runs end-to-end at 16,747 detections per second on one CPU core (taking under 60 milliseconds per thousand detections on a dense Tautenburg plate).

Even unit-free features see score shifts when an unseen archive has noisier backgrounds or sharper optics. On our authorized development transfer sets (Bamberg `dev_expanded`, Hamburg Grosser Schmidt, and Hamburg AG), a fixed cutoff from raw-unit Bamberg training (`T0`) collapsed, while our unit-free multi-archive model (`T2`) cut matched-90% flaws sharply across every archive (`-82.1%` on Bamberg `dev_expanded`, `-81.2%` on archive 102, and `-46.5%` on archive 106). To deploy with zero calibration labels on a brand-new observatory, we froze two operating modes:

- **Recall-safe (primary):** adapts the cutoff per plate from the empirical-Bayes shrunk upper quartile logit of its unsupervised clean anchor stars (`tau_p = 0.1959 + 0.50 * (mu_p - 5.1125)`, shrinkage `n0 = 100`). Lower-contrast plates automatically get a gentler cutoff so faint stars survive.
- **High-precision:** keeps a fixed logit cutoff at `0.1959` for the leanest review queue when archival contrast is strong.

Separately, during our Round 0 scan audit on Hamburg archive 106, we observed flat scanner backgrounds (`bg_std = 0.0`) pinning star cores near the `-8.0` arcsinh clip (median `-7.94`). We record that scanner-shift finding strictly for archive 106; we did not measure `bg_std` on Hamburg 110 and 111, so archive 106 clipping is not stated as the proven cause of Confirmation C's pixel collapse.

## 4.0 Sealed test on two unseen observatories

Two European observatories inside APPLAUSE DR4 remained strictly sealed throughout Cycle 2 training and threshold selection: Tartu Old Observatory in Estonia (archive 301) and the two-meter Alfred Jensch Schmidt telescope in Tautenburg, Germany (archive 401, where each plate is scanned in five strips whose seam overlaps are deduplicated within two arcseconds). Neither observatory appeared anywhere in training or development.

We froze the weights, anchor builder, and both deployment cutoffs, preregistered three explicit pass gates in `docs/experiments.md`, and evaluated Tartu and Tautenburg one time. Both sealed observatories cleared every gate (`PASS_PORTABLE_APPLAUSE`), with `T2` winning all twenty-four sealed fields.

| Sealed archive (unseen, retired) | Data and contamination | Fields won | APPLAUSE DR4 | T0 raw units | T2 unit-free | Reduction vs APPLAUSE (95% CI ratio) |
|---|---|---:|---:|---:|---:|---:|
| Tartu `301`, all 12 fields (`42` plates) | `55,795` stars / `13,537` flaws (`0.02%` contam) | 12 / 12 | 53.21% | 26.48% | 14.77% | -72.25% (`0.177` to `0.398`) |
| Tartu `301`, 5 native fields (`18` plates) | `28,905` stars / `5,333` flaws (`0.04%` contam) | 5 / 5 | 58.30% | — | 9.60% | -83.53% (`0.142` to `0.238`) |
| Tautenburg `401`, 12 fields (`48` pl, `239` strips) | `800,399` stars / `8,768` flaws (`273,791` seam dedup, `1.46%` contam) | 12 / 12 | 43.15% | 18.02% | 9.95% | -76.95% (`0.149` to `0.311`) |

Ranking at matched recall only tells half the story. An astronomer downloading a model wants to know what happens when they press run with zero labels on an unseen archive. The table below compares APPLAUSE at its standard cutoff, raw-unit `T0`, and both zero-label modes of `T2` on those exact sealed fields.

| Sealed archive and mode | Star kept | Faint star kept | Flaw pass | Flaws / plate | Total ops / plate |
|---|---:|---:|---:|---:|---:|
| Tartu `301` · APPLAUSE `>= 0.90` | 83.9% | 74.0% | 39.9% | 129 | 600 |
| Tartu `301` · T0 fixed (collapsed) | 49.1% | 16.9% | 4.8% | — | — |
| Tartu `301` · T2 recall-safe (primary) | 92.5% | 88.0% | 24.1% | 78 | 559 |
| Tartu `301` · T2 high-precision | 89.7% | 84.3% | 14.5% | 47 | 480 |
| Tartu `301` pure native (5 fields) · T2 recall-safe vs APPLAUSE | 92.5% vs 81.4% | 89.0% vs 72.2% | 13.0% vs 40.5% | 39 vs 120 | 205 vs 352 |
| Tautenburg `401` · APPLAUSE `>= 0.90` | 94.8% | 94.0% | 48.8% | 89 | 1,369 |
| Tautenburg `401` · T0 fixed (collapsed) | 61.6% | 39.7% | 6.3% | — | — |
| Tautenburg `401` · T2 recall-safe (primary) | 98.1% | 97.5% | 22.6% | 41 | 1,578 |
| Tautenburg `401` · T2 high-precision | 94.9% | 91.8% | 14.6% | 27 | 1,314 |

Both `T2` modes beat APPLAUSE on star retention and flaw rejection together, while unnormalized `T0` collapsed to under half of stars at Tartu and three-fifths at Tautenburg. On Tautenburg, one clear operational trade-off appeared: pushing star retention up to 98.1% let more uncategorized `OPEN` detections survive (1,536 vs 1,280), nudging total workload slightly above APPLAUSE even as labeled flaws fell by more than half. Switching to `T2 high-precision` matched APPLAUSE's star retention while cutting flaws to 27 per plate and bringing total operations below APPLAUSE.

Not every optical design fits inside this scope. During our Stage 0B cross-archive audit (`docs/experiments.md`), Hamburg archive 103 (a one-meter parabolic reflector with strong off-axis coma) retained only 27.1% astrometrically usable sky area under `Gaia -> plate` recovery and was excluded.

## 5.0 What we tried and stopped

Because Confirmation B showed that `plate_flaw_bamberg_v1` dropped to 60.3% retention on long asteroid streaks, we ran a dedicated Track 2 pilot asking whether a separate detector could isolate trailed asteroids on Bamberg plates well enough for manual review. We drew thirty-two unbiased near-ecliptic plates across twenty-seven night groups, finding fifteen matched isolated trails of at least five pixels spread across eleven non-empty plates alongside twenty-one plates with zero trails (nine moderate trails and six long streaks).

Two measurements stopped Track 2 before we touched our held-out `dev_64` or `sealed_confirm_360` splits. First, eight of the nine moderate trails looked nearly round on Bamberg's coarse pixel scale and were already kept by `plate_flaw_bamberg_v1`. Second, at 80% conditional cross-validated recall (which equals 17.65% unconditional recall across all near-ecliptic asteroids), our physics-feature boosted tree (`phys_gbdt`) still left 9,351 pre-Gaia candidates per plate (5,079 star false alarms per ten thousand stars) and 1,567 post-Gaia survivors per plate. Even when restricted strictly to long streaks of eight pixels or more, combining `frozen_second` with elongation rules kept all six streaks while leaving 363 non-Gaia survivors per plate (including 133 blended stars and 70 flaws) against our target of at most ten candidates and our advance gate of at most thirty. We recorded `STOP_DIAGNOSE_HIGH_WORKLOAD` and closed Track 2 on Bamberg, keeping `sealed_confirm_360` untouched.

## 6.0 Variable stars on development plates

Sealed star-versus-flaw metrics measure ordinary field stars. Variable and eruptive stars behave differently as they brighten and fade over decades, often sitting near the detection limit on older plates. In Cycle 3 we ran an exploratory audit strictly on our three authorized development archives (Hamburg Grosser Schmidt 102, Hamburg AG 106, and Bamberg `dev_expanded`, covering twenty-eight fields and 154 plates) without retraining any model, tuning any cutoff, or touching any retired confirmation archive.

We queried the AAVSO Variable Star Index (`B/vsx/vsx` via VizieR [6]) for 435 known high-amplitude variable and eruptive stars. Those stars crossed interior footprints 557 times, and 399 crossings had no associated SExtractor detection in APPLAUSE DR4 because the star was fainter than the plate limit or blended with a neighbor during that epoch. That left 158 detected epochs across 45 unique variable stars, with very low shifted-position chance match rates across all three archives.

| Authorized dev archive | Footprint crossings | SExtractor detections (stars) | Shifted `+45"` chance rate | APPLAUSE `>= 0.90` kept | Frozen `T2 recall-safe` kept |
|---|---:|---:|---:|---:|---:|
| Hamburg Gr. Schmidt `102` (`32` pl) | 213 | 68 (`21` stars) | 1.06% | 91.18% | 92.65% |
| Hamburg AG `106` (`32` pl) | 10 | 3 (`1` star, `NSV 6878`) | 0.00% | 33.33% (`1/3`) | 100.00% (`3/3`) |
| Bamberg `dev_expanded` (`90` pl) | 334 | 87 (`23` stars) | 0.41% | 89.66% | 97.70% |
| Pooled authorized dev (`154` pl) | 557 | 158 (`45` stars) | — | 89.24% (`141/158`) | 95.57% (`151/158`) |
| Sensitivity excluding `NSV 6878` | 547 | 155 (`44` stars) | — | 90.32% (`140/155`) | 95.48% (`148/155`) |

Conditional on SExtractor detection, frozen `T2 recall-safe` kept 151 of 158 epochs (95.57%) compared with 141 of 158 (89.24%) for APPLAUSE, and on the ten-epoch subset scored by our Bamberg pixel CNN, the pixel model kept all ten. Looking star by star shows the statistical uncertainty clearly. Both models kept 135 epochs, `T2` alone rescued sixteen epochs across twelve stars (including faint epochs of `HD 5980`, `KX Cas`, `V0397 Cas`, and `ST Crv`), APPLAUSE alone kept six epochs across three stars (`V1111 Cep`, `V0614 Cep`, and `MU Pup`), and both missed one epoch (`V0575 Mon`). Because four of `T2`'s seven misses clustered on a single target (`V1111 Cep`, where catalog centroids shift toward a visible neighbor, suggesting blending), the object-clustered 95% bootstrap confidence interval runs from `-1.89` to `+13.82` percentage points and crosses zero (while the field-clustered interval is `+2.73` to `+11.11` percentage points).

A sky-overlap audit also found one training-archive coincidence that we report plainly. The sole archive 106 target, `NSV 6878`, sits within two arcseconds of detections on three archive 208 training plates, and reference plate `94239` appears in reference pools of both a training field and two development fields (never as a scored image). Zero of the other forty-four targets overlap any training archive, and dropping `NSV 6878` leaves conditional retention nearly unchanged at 95.48% versus 90.32%. We also note that `V1515 Cyg` was inspected during pre-work before the full query ran.

Inspecting real cutouts from these fields illustrates errors in both directions. On Hamburg Schmidt plate `GS05117`, `T2` rejected a sharp suspected artifact that APPLAUSE scored `1.00`, yet `T2` passed a compact round suspected artifact elsewhere on the same plate that disappeared eleven days earlier. On `V1111 Cep`, `T2` rejected every epoch, showing that blended pairs remain a weakness for single-source catalog features.

## 7.0 Two queues without downloading FITS images

Even after a strong classifier removes most labeled flaws, real archival catalogs still leave a large `OPEN` pile. On twenty-eight Hamburg Schmidt plates during Phase 1B, `T2 recall-safe` left 473,789 surviving `OPEN` detections. Before adding any downstream rules, we broke down what sat inside that pile and checked the non-Gaia slices against MAST Pan-STARRS1 DR2 [7] (a smaller balanced check of 105 science positions plus 40 shifted controls on MAST DR2 rather than our initial plan of 400 VizieR DR1 positions).

| Phase 1B `OPEN` bucket (`473,789` survivors on 28 `102` plates) | Share of `OPEN` | Count | MAST Pan-STARRS1 DR2 match (`3.5"`) | Interpretation |
|---|---:|---:|---:|---|
| `gaia_low_repeat` (matches Gaia DR3) | 95.58% | 452,849 | — | Real Gaia stars with too few ref repeats for training labels |
| `faint_beyond_mag_comp` | 2.75% | 13,028 | 22.9% (`8/35`, med `21.4` mag) | Below shifted sky chance (`37.5%`, `15/40`); noisy faint tail |
| `gaia_blend_or_halo` | 1.14% | 5,415 | 65.7% (`23/35`, med `19.2` mag) | Crowded wings and bright-star diffraction halos |
| `sub_gaia_real_repeater` | 0.42% | 1,996 | 94.3% (`33/35`, med `15.0` mag) | Multi-plate sources matching modern optical counterparts |
| `near_ref_ambiguous` | 0.11% | 501 | — | Single-reference ambiguous neighbor |
| `unexplained_isolated_single_epoch` | 0.00% | 0 | — | Zero by construction (`FLAW` already covers bright isolated hits) |

Those Pan-STARRS1 match rates measure modern optical counterparts without proving the physical identity of individual unmatched spots, and zero isolated bright single-epoch `OPEN` hits holds by construction because our `FLAW` label already captures every usable isolated detection outside the Gaia veto radius and brighter than `mag_comp`. Even so, the split pointed straight to a deterministic zero-pixel router needing no FITS images and no new training.

We placed the canonical router inside `rank_applause_candidates.py` and verified exact zero-mismatch parity against our evaluation script on two multi-plate fields across thresholds, completeness limits, queue counts, and all top-50 ranks (`cycle3_cli_parity.json`). Surviving interior detections split into three queues:

- **Queue A (Gaia DR3 variability):** detections matched to a proper-motion-propagated Gaia DR3 star [4], breaking same-plate ties by nearest angular separation and ranking stars by cross-epoch magnitude swing (`A_multi`) or per-plate residual (`A_single`).
- **Queue B (uncatalogued candidates):** clean unflagged non-Gaia detections brighter than `mag_comp` (requiring at least twenty distinct matched Gaia stars to mark completeness valid), split into multi-plate repeaters (`B1`, requiring at least two distinct physical plates) and isolated single-epoch transients (`B2`, requiring zero neighbors across all covering independent reference plates, with at least one covering reference; detections with zero covering references are labeled `B_unverified_single_plate` with isolation marked unverified).
- **Queue C (suppressed):** faint-tail detections beyond `mag_comp`, bright-star halos and Gaia blends, ambiguous single-reference detections, and flagged sources.

To separate what the router does from what `T2` contributes, we reconciled counts across both catalog caches (all thirty-two usable archive 102 plates including `t1_a102_f00`, and twenty-seven usable plus five astrometrically empty archive 106 plates under wrap-safe sky footprint checks) and ran the exact same router on both `T2 recall-safe` and `APPLAUSE >= 0.90` survivors.

| Authorized dev archive | Raw T2 (FLAW+OPEN / non-Gaia) | T2 + Router Queue B (p95) | T2 total / non-Gaia drop | APPLAUSE + Router Queue B (p95) | T2 + Router vs APPLAUSE + Router |
|---|---:|---:|---:|---:|---:|
| Hamburg Gr. Schmidt `102` (`32 / 0` pl) | `12,768.3` / `1,207.5` | `470.6` (`1,730.9`) | `-96.31%` / `-61.03%` | `1,225.7` (`5,787.9`) | `-61.60%` (`2.6x` smaller) |
| Hamburg AG `106` (`27 / 5` excl. pl) | `655.6` / `630.4` | `424.2` (`2,166.1`) | `-35.30%` / `-32.71%` | `439.0` (`2,240.4`) | `-3.37%` |
| Bamberg `dev_expanded` (`90` pl, single-pl) | — / `2,113.0` | `754.7` (`4,192.8`) | — / `-64.28%` | `886.6` | `-14.88%` |

On Hamburg Grosser Schmidt, most of the 96.3% headline drop comes from routing Gaia-associated `OPEN` sources into Queue A (`11,560.8` out of `109,252.4` Gaia detections per plate). Looking strictly at non-Gaia sources, `T2` starts at half the load of APPLAUSE, and after the identical router runs, `T2 + Router` cuts Queue B by 61.6% in mean workload (`470.6` vs `1,225.7`, split into `20.7` repeaters and `450.0` isolated) and 70.1% at p95 compared with `APPLAUSE + Router`. The twenty-eight-plate `f01..f07` subset tracks identically, and on Bamberg `dev_expanded`, our earlier Phase 1 table (`173` vs `407`) came from a sampled `<= 200`-`OPEN` cap rather than full single-plate counts.

Routing carried 150 of the 151 retained VSX epochs into Queue A and dropped only one epoch into Queue C (`94.94%` conditional retention). Across all 158 detected VSX epochs, 150 entered Queue A, one fell into Queue C, seven were rejected upstream, and zero entered Queue B.

| Queue A non-circular ranking (`45` VSX stars, zero VSX tuning) | Top 10 | Top 50 | Top 100 | Top 500 | Notable hits and archive behavior |
|---|---:|---:|---:|---:|---|
| `T2 + A_multi` pooled (`8` fields) | `0/45` (`0.0%`) | `5/45` (`11.11%`) | `7/45` (`15.56%`) | `8/45` (`17.78%`) | `92.8x` over `0.120%` random at `@50` (logit-only `2.22%`) |
| `APPLAUSE + A_multi` pooled | `0/45` (`0.0%`) | `4/45` (`8.89%`) | `5/45` (`11.11%`) | `7/45` (`15.56%`) | Missed `NSV 6878` at `@50` and `KX Cas` at `@500` |
| Bamberg `dev_expanded` (`23` stars, `22k–129k`/field) | `0/23` | `4/23` (`152.8x`) | `6/23` | `6/23` | `SV Vir` `#11`, `ST Crv` `#12`, `HD 5980` `#31`, `U Tuc` `#36`, `RS Hyi` `#58`, `RY Hyi` `#89` |
| Hamburg AG `106` (`1` star, `2,392`/field) | `0/1` | `1/1` | `1/1` | `1/1` | `NSV 6878` `#45 / 2,392` (vs `0/1` APPLAUSE) |
| Hamburg Gr. Schmidt `102` (`21` stars, `63k–362k`/field) | `0/21` | `0/21` | `0/21` | `1/21` | First hit `KX Cas` `#196 / 205,344` (`0/21` APPLAUSE) |
| Per-exposure `A_single` (`158` epochs; `T2` vs `APPLAUSE`) | — | `3.16%` vs `3.16%` | `7.59%` vs `5.70%` | `18.99%` vs `15.19%` | Random baseline `3.68%` at `@500` |

Ranking Queue A by cross-epoch magnitude swing with a single-epoch `0.5 * max(|z_gaia|)` fallback (`A_multi`, compared against a target-weighted random baseline averaging `min(1, K / N_field_i)` across each target's field) yielded strong enrichment on Bamberg and archive 106, yet failed to surface a single star inside the top hundred on dense archive 102 fields (field sizes `62,979` to `362,181` stars, versus `22,306` to `129,009` on Bamberg). Excluding the overlapping target `NSV 6878` makes pooled field recall at top 50 equal at four of 44 for both `T2 + A_multi` and `APPLAUSE + A_multi` (six of 44 versus five of 44 at top 100). Even more tellingly, both models placed zero targets inside the top ten per field. Auditing all 280 top-10 Queue A slots across our twenty-eight development fields showed that 185 slots (66.1%) carried nonzero `sextractor_flags` on at least one epoch (including failed-photometry sentinel values that inflate apparent swings) and 45 slots (16.1%) were bright stars with `G < 11` (across 1,400 top-50 slots, 51.9% were flagged and 15.9% were bright). Dropping flagged sources blindly is not a free fix because real crowded variables like `HD 5980` (all six epochs flagged in the Small Magellanic Cloud) and `KX Cas` (three of four epochs flagged) carry flags themselves. Cleaner top-10 Queue A ranking will need photometry-aware blend and saturation modeling.

## 8.0 Limitations

- **No confirmed astronomical discoveries:** Every variable-star example in this study is a known cataloged VSX object used to measure retention. This work did not discover the Cen X-4 eruption or any new transient, and no astronomer has confirmed a novel discovery from these outputs.
- **Development versus sealed evidence:** Single-use sealed confirmation covers Bamberg Confirmation A, Bamberg asteroids Confirmation B (primary gate failed), Hamburg Confirmation C (failed), and Tartu plus Tautenburg (`PASS_PORTABLE_APPLAUSE`). All Cycle 3 variable-star retention, two-queue routing, and Queue A ranking numbers come from authorized development archives and remain exploratory until confirmed on fresh sealed fields.
- **Queue B uncatalogued recall remains untested directly:** Every retained VSX variable star matched Gaia DR3 and routed into Queue A. Our Cycle 3 pilot measures Queue B workload reduction, leaving Queue B transient recall to be measured on uncatalogued moving or bursting sources.
- **Trailed moving objects and blended stars:** Both released models target point-like sources. On Confirmation B, `plate_flaw_bamberg_v1` dropped to 60.3% retention on long asteroid streaks. On development plates, `T2` missed all four epochs of blended `V1111 Cep`, producing an object-clustered 95% confidence interval (`-1.89` to `+13.82` percentage points) that crosses zero.
- **Optics and scanner boundaries:** Coma-heavy parabolic reflectors such as Hamburg archive 103 sit outside the validated scope of `plate_flaw_applause_tabular_v1`. The pixel model `plate_flaw_bamberg_v1` is validated only on Bamberg plates.
- **Dense-field Queue A crowding:** Un-tuned cross-epoch swing ranking placed zero targets in the top ten per field (with two-thirds of top-10 slots carrying SExtractor flags) and zero archive 102 targets in the top hundred.

## 9.0 Using the models and blink tool

Both frozen ONNX models, inference scripts, and our standalone zero-pixel queue ranker are open-weight under CC BY-NC 4.0 and run on a laptop CPU without a GPU.

Readers can inspect real historical plate pairs interactively in our [Glass-Plate Blink Comparator Space](https://huggingface.co/spaces/13fragments/plate-flaw-blink-comparator). It pairs eleven curated authorized-development cases across Bamberg, Hamburg Schmidt, and Hamburg AG (eight blind-identification quiz cases with randomized target positions across all quadrants, two failure-gallery cases including `V1111 Cep` and the compact `GS05117` false positive, and one reference comparison) with blink, wipe, and side-by-side views.

To score any APPLAUSE DR4 catalog CSV without downloading FITS scans, run `classify_applause_catalog.py` or pass multi-epoch catalogs directly into `rank_applause_candidates.py` via `uv run`:

```bash
uv run https://raw.githubusercontent.com/13fragments/plate-flaw-classifier/main/rank_applause_candidates.py \
  plate_a.csv plate_b.csv \
  --epochs 1966.72,1969.63 \
  --gaia gaia_field.csv \
  --out ranked_candidates.json
```

Model downloads and archival DOIs:

- **Zero-pixel cross-archive classifier (`v2.0.0`, 481 KiB ONNX):** [13fragments/plate-flaw-applause-tabular](https://huggingface.co/13fragments/plate-flaw-applause-tabular) · Zenodo [10.5281/zenodo.25651874](https://doi.org/10.5281/zenodo.25651874)
- **Bamberg pixel classifier (`v1.0.0`, 330 KiB ONNX):** [13fragments/plate-flaw-classifier](https://huggingface.co/13fragments/plate-flaw-classifier) · Zenodo [10.5281/zenodo.25520966](https://doi.org/10.5281/zenodo.25520966)
- **Interactive blink demo:** [13fragments/plate-flaw-blink-comparator](https://huggingface.co/spaces/13fragments/plate-flaw-blink-comparator)
- **Code, preregistered experiment log, and SHA-256 checksums:** [github.com/13fragments/plate-flaw-classifier](https://github.com/13fragments/plate-flaw-classifier)

## A.1 Disclosures

- **Single-use rule history:** Early Phase 0 exploration inspected `test_cen` more than once while stabilizing labeling definitions. Every subsequent confirmation split (`sealed_confirm_a_bamberg`, `confirm_b_plates`, `confirm_c_hamburg_fields`, and the Tartu and Tautenburg sealed manifest) was preregistered before execution and retired after one run.
- **Confirmation B primary gate failure:** Confirmation B failed its preregistered primary check (`confirm_b_passed: false`; lower 95% CI `-10.26` percentage points vs `-3` percentage point floor on `n = 40` slow asteroids). The `< 5` pixel summary (`158/171`, 92.4%) is a supplementary breakdown rather than a primary pass.
- **Pan-STARRS1 DR2 audit departure:** Our Phase 1B plan specified querying 400 positions in VizieR DR1 (`II/349/ps1`). The executed check queried MAST Pan-STARRS1 DR2 (`nDetections >= 2`, `3.5"` radius) on 105 science positions (`35` per non-Gaia bucket) plus 40 `+45"` controls.
- **Training-archive sky overlap:** During Cycle 3 development auditing, we discovered that `NSV 6878` (the sole archive 106 VSX target, three of 158 epochs) lies `0.47"` to `1.59"` from detections on archive 208 training images (`p90873`, `p94719`, and `p94767`), and reference plate `94239` appears in reference pools of both train field `t1_a208_f06` and dev fields `t1_a106_f04` and `f07`. Excluding `NSV 6878` yields `148/155` (95.48%) for `T2` vs `140/155` (90.32%) for APPLAUSE, and equal field recall at top 50 (`4/44` for both methods, `6/44` vs `5/44` at top 100). Zero of the other forty-four VSX stars overlap any training archive.
- **Pre-work target inspection:** `V1515 Cyg` was inspected during Cycle 3 pre-work before the full 435-star VSX query ran.
- **Reconciliation and parity verification:** An earlier Cycle 3 draft omitted ten cached Stage 0B reference plates for `t1_a102_f00`, included five astrometrically empty archive 106 plates (`p60114`, `p60087`, `p60378`, `p60365`, `p60012`), and had routing differences between the evaluator and standalone CLI. Phase 2B unified the router inside `rank_applause_candidates.py`, added automated zero-mismatch CLI subprocess and manifest parity checks plus five edge-case guards, and reconciled all figures in this post.
- **AI assistance:** Large language models (Gemini and Codex) assisted with writing evaluation scripts, checking statistical pitfalls, and drafting this post. All metrics were computed programmatically from APPLAUSE DR4, Gaia DR3, SkyBoT, VSX, and Pan-STARRS1 DR2 data and checked against saved JSON artifacts.

## A.2 How we checked this post

Every chart SVG in the published web post is generated directly from saved JSON result files under `spike/results/` via `spike/render_blog_svgs.py`, preventing chart drift. We verified all twenty-seven SHA-256 checksums across both frozen model releases (`SHA256SUMS`), ran automated zero-mismatch parity tests between `rank_applause_candidates.py` and `spike/eval_cycle3_contextual_ranker.py` (`cycle3_cli_parity.json`), verified every numeric claim against `docs/blog_evidence_ledger.md` using `copy-review`, checked markdown prose with `slopless`, and ran an independent adversarial review before publication.

## A.3 Where each number comes from

| Number family | Source file in repository | Evaluation status |
|---|---|---|
| Bamberg pixel CNN (`v1.0.0`) speed, size, checksums | `config.json`, `SHA256SUMS` | Released artifact |
| Bamberg Confirm A (11 fields, 100 plates, 76,068 flaws) | `spike/results/phase3_confirm_a_bamberg.json` | Single-use sealed (retired) |
| Near-ecliptic asteroids Confirm B (473 obs, 194 names) | `spike/results/phase3_confirm_b_asteroids.json` | Single-use sealed (retired; primary failed) |
| Zero-shot Hamburg 110/111 Confirm C (7 fields, 55 plates) | `spike/results/phase3_confirm_c_hamburg.json` | Single-use sealed (retired; failed) |
| Cross-archive tabular model (`v2.0.0`) speed, size | `config_applause_tabular.json`, `SHA256SUMS` | Released artifact |
| Cycle 2 dev transfer (`102`, `106`, `dev_expanded`) | `spike/results/cycle2_track1_phase1_eval.json` | Authorized development |
| Sealed Tartu `301` and Tautenburg `401` (24 fields, 90 pl) | `spike/results/cycle2_confirm_301_401_eval.json` | Single-use sealed (retired; passed) |
| Stopped Track 2 trailed-object pilot (32 plates, 15 trails) | `spike/results/cycle2_track2_pilot_eval.json` | Authorized development (stopped) |
| Cycle 3 VSX retention, reconciled routing, Queue A audit | `spike/results/cycle3_recovery_pilot.json`, `spike/results/cycle3_contextual_ranker.json`, `spike/results/cycle3_cli_parity.json` | Authorized development (exploratory) |
| Cycle 3 `OPEN` audit & MAST Pan-STARRS1 DR2 check | `spike/results/cycle3_open_queue_audit.json` | Authorized development (exploratory) |

## A.4 Sources

A citation credits a source. It does not mean that the source has checked these results.

1. APPLAUSE DR4 (Archives of Photographic PLates for Astronomical USE, Data Release 4), CC0 1.0, Leibniz Institute for Astrophysics Potsdam (AIP), Hamburger Sternwarte, Dr. Karl Remeis Observatory Bamberg, Tartu Observatory, and Thueringer Landessternwarte Tautenburg. https://www.plate-archive.org/
2. 13fragments (2026). `plate_flaw_bamberg_v1` (v1.0.0), CC BY-NC 4.0. https://doi.org/10.5281/zenodo.25520966
3. 13fragments (2026). `plate_flaw_applause_tabular_v1` (v2.0.0), CC BY-NC 4.0. https://doi.org/10.5281/zenodo.25651874
4. ESA Gaia Collaboration (2023). Gaia Data Release 3 (DR3). https://www.cosmos.esa.int/web/gaia/dr3
5. Jerome Berthier and colleagues (2006). SkyBoT (Sky Body Tracker), IMCCE. https://vo.imcce.fr/webservices/skybot/
6. Christopher Watson, Arne Henden, and Aaron Price (2006). AAVSO International Variable Star Index (VSX), VizieR catalog `B/vsx/vsx`. https://cdsarc.cds.unistra.fr/viz-bin/cat/B/vsx
7. Kenneth Chambers and colleagues (2016) and Heather Flewelling and colleagues (2020). Pan-STARRS1 Data Release 2 (DR2), STScI MAST. https://outerspace.stsci.edu/display/PANSTARRS/
8. 13fragments (2026). Preregistered experiment log (`docs/experiments.md`) and evidence ledger (`docs/blog_evidence_ledger.md`). https://github.com/13fragments/plate-flaw-classifier

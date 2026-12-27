# Sorting dust from stars on century-old glass plates

Astronomical archives hold millions of glass photographic plates exposed between the 1880s and the 1990s. Every digitized scan mixes genuine stars with dust specks, scratches, and emulsion pinholes. We built two small open-weight classifiers and tested them on single-use sealed plates across five observatories. A zero-pixel tree model cut flaw pass rates by 72% to 77% beyond the archive's built-in filter on two unseen observatories, kept 151 of 158 historical variable-star epochs, and runs on a single CPU core.

## 1.0 The dust problem in digitized sky archives

Before digital sensors existed, observatories recorded the night sky in silver halide emulsion on glass. Projects such as APPLAUSE DR4 have digitized tens of thousands of those plates from Bamberg, Hamburg, Potsdam, Tartu, and Tautenburg, running SExtractor across every scan to produce tables of millions of detections.

Those tables are noisy. A wide Schmidt plate can hold hundreds of thousands of real stars alongside thousands of dust grains, hairs, ink marks, and air bubbles in the gelatin. Any search for historical novae, erupting stars, or lost asteroids has to separate genuine star images from plate defects without throwing away faint or unusual stars.

APPLAUSE DR4 already ships a star-versus-flaw score (`model_prediction`). On unseen archives, however, holding star retention at 90% still lets between 43% and 58% of isolated flaws through. Using the default high-confidence cutoff drops star recall to 74% on Bamberg and 84% on Tartu while still passing a third to half of the flaws.

We wanted to find out how far small, CPU-runnable models can push that trade-off, where they break, and what happens when we follow the surviving detections all the way to real historical variable stars.

## 2.0 What broke when we trained a pixel network

Our first instinct was to inspect the pixels directly. A star on a glass plate inherits the telescope's optics at that point on the glass: round near the center, slightly elongated by coma or guiding error toward the corners. A dust speck ignores the optics completely.

We trained `plate_flaw_bamberg_v1`, a three-seed depthwise-separable convolutional network with 82,707 parameters (`330 KB` in fused ONNX). For each candidate detection, it reads a 32-by-32 pixel cutout, a local reference star built by averaging clean stars in the same region and brightness bin of that plate, and the pixel difference between the two, alongside nine normalized shape features.

To test it without leakage, we preregistered three single-use confirmation sets and locked the operating cutoff on separate development fields before opening them.

| Sealed Bamberg / zero-shot split | Scope | `plate_flaw_bamberg_v1` (locked `0.3446`) | Reference comparator | Reading |
|---|---|---:|---:|---|
| Confirmation A (Bamberg, `11` fields, `100` plates, `76,068` flaws) | Static stars & flaws | `93.31%` stars, `7.12%` flaws (`5,417`) | Single-cutout CNN: `91.05%` stars, `12.06%` flaws (`9,171`); APPLAUSE `>= 0.90`: `74.25%` stars, `32.95%` flaws (`25,065`) | `-40.93%` flaws vs single-cutout CNN (CI `[0.538, 0.663]`, `11/11` fields); `-78.39%` vs APPLAUSE; `5.51%` vs `51.48%` at matched `90%` recall |
| Confirmation B (`450` near-ecliptic Bamberg plates, `473` SkyBoT asteroids, `0.019%` chance) | Moving objects | `< 1.5` px: `37/40` (`92.5%`); `< 5` px: `158/171` (`92.4%`); `>= 1.5` px: `330/433` (`76.2%`) | `< 1.5` px: `38/40` (`95.0%`) for both single-cutout CNN and APPLAUSE; `< 5` px APPLAUSE: `151/171` (`88.3%`) | Holds point-like moving objects under `5` px, then drops on streaked trails (`-2.5 pp`, lower 95% bound `-10.26 pp` from `n = 40`) |
| Confirmation C (Hamburg `110/111`, `7` fields, `55` plates, `45,967` flaws) | Zero-shot unseen observatory | `38.7%` stars kept; `70.1%` flaws at matched `90%` recall | APPLAUSE: `69.0%` at matched `90%`; pixel-free local-PSF GBDT: `38.5%` | Failed zero-shot transfer; pixel network is Bamberg-only |

On Bamberg plates, the local optical reference worked well. Adding plate context cut surviving flaws by two-fifths beyond our earlier single-cutout pixel network and improved every sealed field, while running at 2,753 cutouts per second on a single CPU core. On near-ecliptic plates, it preserved nearly stationary asteroids and only started discarding them once motion stretched them into streaks longer than five pixels.

On Hamburg plates, the pixel network collapsed. Star recall dropped below two-fifths, and even after retuning the threshold it trailed APPLAUSE slightly. Meanwhile, a simple tree model reading only local catalog shape numbers passed barely half as many flaws on those exact same Hamburg plates without ever looking at an image.

A scan audit revealed why. Different institutions digitized their glass archives on different flatbed scanners with different bit depths and background clamping. On Hamburg astrograph scans, quantized flat sky backgrounds had zero median absolute deviation, pinning star cores directly against the normalization clip. The pixel network had learned Bamberg's scanner noise along with Bamberg's sky.

## 3.0 Leaving pixels behind

If a pixel network breaks whenever the scanner or emulsion changes, a portable filter has to discard raw pixel intensities and raw physical units.

Every APPLAUSE DR4 catalog already stores SExtractor measurements for each detection: major and minor axes, half-light radius, isophotal area, peak flux, total flux, centroid offsets, and flags. Raw measurements still depend on focal length and scan resolution, whereas dimensionless ratios and within-plate ranks cancel those differences out.

We built `plate_flaw_applause_tabular_v1` around 64 strictly dimensionless features computed directly from a single plate's catalog table, requiring no FITS image downloads at all.

First, an unsupervised anchor step locates clean interior detections on the plate and trims outliers in size, concentration, peak-to-mean ratio, and peak offset. That recovers the plate's true stellar sequence without ground-truth labels or external star catalogs.

Second, every detection's shape, flux-wing slope, concentration, and signal-to-noise ratio is expressed as unit-free ratios, local-sky z-scores, and percentile ranks relative to clean anchors at matching brightness rank and plate radius.

Third, a gradient-boosted tree ensemble (`250` trees, `15,250` nodes, exported to a pickle-free `481 KB` ONNX file) scores the whole plate on CPU. We trained it on three archives (Bamberg South, Bamberg North, and Hamburg Lippert) and developed features strictly on three separate transfer sets (Hamburg AG, Hamburg Grosser Schmidt, and Bamberg development fields).

Because plate contrast shifts across emulsions, the default `recall-safe` operating mode adapts its cutoff automatically without labels. It measures the upper-quartile score of bright anchors on the new plate, shrinks that estimate toward the training mean, and shifts the global cutoff linearly. Users who want the leanest candidate list on standard-contrast plates can switch to a fixed `high-precision` cutoff instead.

On a full five-strip Tautenburg plate containing 131,275 detections, the ONNX export matched scikit-learn within six parts per million with zero classification flips and ran end to end at 16,747 detections per second on one CPU core.

## 4.0 Sealed test on two unseen observatories

Before releasing the model, we sealed two unseen institutions in APPLAUSE DR4 for a single-use confirmation: Tartu Old Observatory in Estonia (small astrograph plates) and the two-meter Alfred Jensch Schmidt telescope in Tautenburg, Germany (deep five-strip scans where we first removed 273,791 seam duplicates across adjacent strips).

We ran the frozen weights once and retired both archives permanently. The model cleared every preregistered gate independently on both observatories, winning all 24 sealed fields with a 95.29% equal-archive mean star retention.

| Sealed observatory (permanently retired) | Usable fields / plates | Stars / flaws (est. contam.) | Matched-90% flaws: APPLAUSE | Matched-90% flaws: T2 tabular | Reduction (95% CI ratio) | Deployed `recall-safe` (star / faint / flaw) | Deployed `high-precision` (star / faint / flaw) |
|---|---|---|---:|---:|---|---:|---:|
| `301` Tartu (all fields) | `12` / `42` | `55,795` / `13,537` (`0.02%`) | `53.21%` | `14.77%` | `-72.25%` (`[0.177, 0.398]`) | `92.5%` / `88.0%` / `24.1%` | `89.7%` / `84.3%` / `14.5%` |
| `301` Tartu (pure native) | `5` / `18` | `28,905` / `5,333` (`0.04%`) | `58.30%` | `9.60%` | `-83.53%` (`[0.142, 0.238]`) | `92.5%` / `89.0%` / `13.0%` | `89.0%` / `84.2%` / `8.9%` |
| `401` Tautenburg 2m (`5`-strip) | `12` / `48` (`239` strips) | `800,399` / `8,768` (`1.46%`) | `43.15%` | `9.95%` | `-76.95%` (`[0.149, 0.311]`) | `98.1%` / `97.5%` / `22.6%` | `94.9%` / `91.8%` / `14.6%` |

The ablations show why both dimensionless features and unsupervised plate adaptation matter. A raw-unit Bamberg baseline collapsed to keeping only half of Tartu's stars and three-fifths of Tautenburg's stars at its fixed cutoff. On Tartu, `recall-safe` raised overall star retention by nearly nine percentage points over `APPLAUSE >= 0.90` (and faint-star retention by fourteen points) while cutting surviving flaws from 129 down to 78 per plate.

On Tautenburg, `recall-safe` kept 98.1% of stars and halved labeled flaws from 89 to 41 per plate, though its high sensitivity passed slightly more unlabelled detections (`1,536` versus `1,280` per plate). Switching to `high-precision` matched APPLAUSE's star retention while cutting flaws by 70% and lowering the overall candidate queue.

## 5.0 Testing on real variable stars, and where the filter misses

Benchmarks built from cross-matches with Gaia DR3 measure static stars, whereas astronomers search historical plates for stars that brighten, fade, or erupt. To test whether the frozen tabular filter preserves real historical transients without cherry-picking, we queried the AAVSO Variable Star Index through VizieR before reading any model scores across all 28 authorized development fields, leaving all sealed fields untouched.

Selecting documented variables with large swings or major eruptive classes gave 45 unique stars detected across 158 object-epochs (shifted chance associations stayed at or below 1.06%).

| Authorized development archive | Detected epochs (`stars`) | Shifted `+45"` chance | `APPLAUSE >= 0.90` | `T2 recall-safe` | `T2 high-precision` | Notable multi-epoch recoveries |
|---|---:|---:|---:|---:|---:|---|
| Hamburg Grosser Schmidt (`102`, `32` plates) | `68` (`21`) | `1.06%` | `91.18%` | `92.65%` | `91.18%` | `KX Cas` (`4/4` vs `2/4`), `V0397 Cas` (`4/4` vs `2/4`), `V0570 Cas` (`4/4` vs `3/4`), `V1515 Cyg` (`4/4`) |
| Hamburg AG (`106`, `32` plates) | `3` (`1`) | `0.00%` | `33.33%` | `100.00%` | `100.00%` | `NSV 6878` (`3/3` vs `1/3` on dusty 1957 astrograph plates) |
| Bamberg `dev_expanded` (`90` full plates) | `87` (`23`) | `0.41%` | `89.66%` | `97.70%` | `93.10%` | `HD 5980` (`6/6` vs `5/6`), `RS Hyi` (`4/4`), `U Tuc` (`5/5`), `V0588 Pup` (`2/2` vs `0/2`) |
| Pooled (`3` archives, `154` plates) | `158` (`45`) | `<= 1.06%` | `89.24%` (`141/158`) | `95.57%` (`151/158`) | `92.41%` (`146/158`) | `+6.33` percentage points overall over APPLAUSE |

Across all three archives, frozen `plate_flaw_applause_tabular_v1` kept 151 of 158 epochs against 141 for APPLAUSE. On dusty 1957 Hamburg astrograph plates where APPLAUSE scored two clean detections of `NSV 6878` near zero, the adaptive threshold kept all three. On deep Schmidt plates, it rescued two discarded detections each of the Mira variables `KX Cas` and `V0397 Cas`, plus an outburst epoch of the dwarf nova `V0570 Cas`. Near the Small Magellanic Cloud, it preserved all six epochs of the massive eruptive binary `HD 5980` after APPLAUSE discarded its 1968 New Zealand observation.

We also examined every one of the seven missed epochs. Four belong to a single star, the eclipsing nova-like system `V1111 Cep`, which our model rejected on all four Schmidt plates while APPLAUSE kept all four. A bright close neighbor blends with `V1111 Cep` on those deep plates and pulls its catalog centroid two to three arcseconds off position, distorting its measured shape enough to look non-stellar. The other three misses were a faint offset detection of `V0614 Cep`, a detection of `V0575 Mon` that APPLAUSE also dropped, and one borderline detection of `MU Pup`.

Errors run in the opposite direction as well. Inspecting single-plate detections on `GS05117` (exposed in September 1972) that vanish eleven days earlier on `GS05104` and have no Gaia counterpart turns up crisp dust specks that fooled APPLAUSE while our model rejected them, alongside rare circular emulsion pinholes whose radial profiles mimic real stars closely enough to score positive. Single-plate morphology shrinks the pile of artifacts, yet genuine discovery still demands a second epoch.

## 6.0 Shrinking a 17,500-candidate queue by 97% without pixels

One diagnostic from our development runs looked troubling at first. On deep Hamburg Grosser Schmidt plates reaching faint magnitudes, our filter cut labeled flaws by more than two-thirds, yet its higher star retention let an average of 17,500 unlabelled (`FLAW + OPEN`) detections per plate survive, compared with 13,880 for APPLAUSE.

Before investing in a second pixel network to prune that queue, we decomposed all 473,789 surviving unlabelled detections across 28 full Schmidt plates using cached Gaia DR3, overlapping reference plates, and an independent Pan-STARRS1 DR2 crossmatch through MAST.

| Physical `OPEN` bucket (`102` Schmidt, `28` full plates) | Detections (`share`) | Pan-STARRS1 DR2 check (vs `37.5%` `+45"` chance) | Interpretation |
|---|---:|---:|---|
| Known Gaia DR3 star (`< 30%` ref coverage) | `452,849` (`95.58%`) | Already in Gaia DR3 | Real faint stars seen on deep plates but missed on shallower references |
| Faint tail past plate completeness (`mag_comp`) | `13,028` (`2.75%`) | `22.9%` (`8/35`, med `21.4` mag) | Mostly emulsion grain noise beyond the reliable plate limit |
| Inside Gaia blend or bright `G < 11` halo | `5,415` (`1.14%`) | `65.7%` (`23/35`, med `19.2` mag) | Blended light and bright-star diffraction halos |
| Repeats on `>= 2` refs outside Gaia crop | `1,996` (`0.42%`) | `94.3%` (`33/35`, med `15.0` mag) | Genuine uncatalogued, binary, or high-proper-motion stars |
| Near-reference ambiguous (`near > 0`, `match = 0`) | `501` (`0.11%`) | — | Borderline astrometric offsets |
| Unexplained isolated single-epoch within `mag_comp` | `0` (`0.00%`) | — | Zero unexplained residual `OPEN` excess |

Almost the entire surge was real sky. More than 95% of those unlabelled survivors were genuine Gaia DR3 stars that deep Schmidt exposures recorded while shallower reference plates did not. Another small fraction repeated cleanly across multiple plates and matched real stars in Pan-STARRS1, while the faint tail past plate completeness fell below the chance crossmatch rate and consisted mainly of grain noise.

That finding made a pixel verifier unnecessary. Instead, we wrote and preregistered a deterministic zero-pixel router (`rank_applause_candidates.py`) on top of the frozen tabular model.

Every surviving detection matched to epoch-propagated Gaia DR3 goes to Queue A, the known-source variability table. On each plate, the router fits a piecewise-median magnitude relation against Gaia brightness with MAD scatter on clean stars, then ranks field stars across overlapping plates by their calibrated cross-epoch swing, canceling static color differences between photographic blue plates and Gaia.

Remaining unflagged detections brighter than plate completeness and outside bright star halos go to Queue B, split into multi-plate repeaters (`B1`) and isolated single-epoch candidates (`B2`, which honestly includes surviving flaws at inference time). Faint grain tails, blends, and halos are suppressed in Queue C.

| Authorized development archive | Raw `T2` (`FLAW + OPEN` mean / p95) | Queue B (`B1 + B2` mean / p95) | Mean / p95 drop vs raw `T2` | Field `recall@50` (`A_multi` vs random) | Field `recall@100` (`T2` vs APPLAUSE) |
|---|---:|---:|---:|---:|---:|
| `102` Hamburg Schmidt (`28` pl) | `17,500.3` / `71,556.5` | `505.3` / `1,916.4` | `-97.11%` / `-97.32%` | `0.0%` vs `0.033%` (`KX Cas` `#197 / 205,272`) | `0.0%` vs `0.0%` |
| `106` Hamburg AG (`32` pl) | `747.0` / `3,516.6` | `456.2` / `2,093.0` | `-38.92%` / `-40.48%` | `100.0%` vs `2.091%` (`NSV 6878` `#44 / 2,391`) | `100.0%` vs `100.0%` |
| Bamberg `dev_expanded` (`90` pl) | `2,113.0` (raw non-Gaia) | `764.4` / `4,207.2` | `-63.82%` mean | `17.39%` vs `0.114%` (`152.5x`) | `26.09%` vs `21.74%` |
| Pooled (`45` VSX stars, `158` epochs) | — | Queue C loss: `1/158` (`0.63 pp`) | — | `11.11%` vs `0.120%` (`92.6x`) | `15.56%` vs `13.33%` (`4.44%` logit-only) |

All three preregistered gates passed. On deep Schmidt plates, uncatalogued candidates fell by 97% in both mean and 95th percentile while losing only a single VSX epoch to Queue C suppression. Without ever fitting to VSX labels, the cross-epoch swing ranker lifted documented variable stars to 92.6 times chance enrichment in the top 50 per field: `SV Vir` ranked `#11` of `31,174` stars, `ST Crv` `#12`, `HD 5980` `#31` of `22,306`, `U Tuc` `#36`, `NSV 6878` `#44` of `2,391`, `RS Hyi` `#58`, and `KX Cas` `#197` of `205,272` (top tenth of a percent in a dense Milky Way field).

The top ten slots per field contained no VSX stars because Queue A still includes flagged blended and saturated measurements whose unstable aperture photometry creates large spurious jumps between plates. Filtering flagged photometry is a clear next improvement, left out here to keep the preregistered benchmark clean.

## 7.0 What failed and stayed stopped

Not every experiment worked. Alongside cross-archive transfer, we tested a dedicated physical-fitter pipeline to recover trailed asteroids longer than five pixels on Bamberg Southern Sky Patrol plates.

In a preregistered 32-plate unbiased pilot holding fifteen isolated trails across twenty-one zero-trail exposures, almost all short trails between five and eight pixels looked nearly round because bright-star images on coarse patrol lenses already span several pixels. Our point-source model already kept them. At 80% cross-validated recall, a streak classifier left more than nine thousand pre-Gaia false alarms per plate, and between six hundred and fifteen hundred after masking Gaia stars. Even restricting to longer streaks past eight pixels left 363 non-Gaia false alarms per plate (mostly blended star pairs and flaws) against our advance threshold of at most thirty. We halted the Bamberg trail track under our stop rule without touching the sealed 360-plate partition. Isolating short asteroid trails on single glass plates requires finer optical scales or deep static-sky subtraction.

We also hit an optical boundary during our earlier cross-archive audit. Hamburg's one-meter parabolic reflector (`103`) suffers severe off-axis coma outside the plate center, leaving barely a quarter of the plate astrometrically usable, so it stays out of scope.

## 8.0 Limitations

- Neither model discovered a new astronomical transient. Early development work examined the known Cen X-4 field, and no astronomer has confirmed any discovery from these classifiers.
- `plate_flaw_applause_tabular_v1` requires APPLAUSE DR4 SExtractor shape columns and covers direct-imaging exposures only; objective-prism, grating, and multi-exposure plates are out of scope.
- Single-plate morphology cannot reject circular emulsion pinholes that closely resemble the local star profile, and blended binaries with bright neighbors (`V1111 Cep`) can be rejected across every plate. Multi-epoch confirmation stays mandatory for any scientific claim.
- The historical VSX recovery test and two-queue ranker ran on authorized development archives, whereas Tartu and Tautenburg were reserved strictly for single-use sealed flaw and star confirmation and retired afterward.
- Queue A currently retains flagged blended and saturated detections in the top ten ranks, and our `V1515 Cyg` blink pair compares two different Kodak emulsions (blue `IIa-O` in 1960 against yellow `103a-D` in 1972).
- Model weights carry a CC BY-NC 4.0 license reflecting their non-commercial research scope alongside Gaia DR3 and APPLAUSE DR4 metadata.

## 9.0 Try the blink comparator and run the models

You can inspect eleven real multi-epoch glass-plate cutouts from Bamberg and Hamburg (including `RS Hyi`, `U Tuc`, `HD 5980`, `KX Cas`, `V0570 Cas`, `NSV 6878`, and our failure gallery with `V1111 Cep` and a star-like pinhole flaw) in the static [Glass-Plate Blink Comparator](https://huggingface.co/spaces/13fragments/plate-flaw-blink-comparator).

Both models are open on Hugging Face and archived on Zenodo (`10.5281/zenodo.25651874`). With `uv` installed, one CPU command scores the bundled real Tartu plate (`5,429` detections) with no FITS download:

```bash
uv run https://huggingface.co/13fragments/plate-flaw-applause-tabular/resolve/main/classify_applause_catalog.py --example --json
```

To split one or more APPLAUSE plate catalogs against a Gaia DR3 table into known-source variability and uncatalogued candidate queues, run `rank_applause_candidates.py` from the repository:

```bash
uv run rank_applause_candidates.py plate1.npz plate2.npz --gaia gaia_field.npz --epoch 1972.7 --top 50 --json
```

## A.1 Disclosures and sources

- Every confirmation test and stop rule in this study was written in `docs/experiments.md` before running the experiment. All retired confirmation sets (`test_cen`, `test_pole`, `test_dense`, `test_sparse`, `asteroids_round_three`, `sealed_confirm_a_bamberg`, `confirm_b_plates`, `confirm_c_hamburg_fields`, Tartu `301`, and Tautenburg `401`) were evaluated once and never reused for model selection or threshold tuning.
- During our metadata audit we found a `+1` `process_id` mismatch affecting 10,363 rows in APPLAUSE DR4 archive 208 (`solution` versus `process` starting at `plate_id = 81521` and `scan_id = 106421`), which we avoided through explicit `(plate_id, scan_id)` joins and documented for AIP Potsdam.
- All scans, source tables, and reference catalogs come from APPLAUSE DR4 (CC0 1.0, Leibniz Institute for Astrophysics Potsdam and contributing observatories), ESA Gaia DR3, IMCCE SkyBoT, AAVSO VSX via Harvard CfA VizieR (`B/vsx/vsx`), and MAST Pan-STARRS1 DR2.
- Gemini and Codex assisted with experimental code, statistical checks, and drafting this post; every reported metric comes directly from saved evaluation files in the public repository.

# Evidence Ledger — Glass-Plate Flaw Classifiers Research Post

Every quantitative claim, numerator/denominator, evaluation split, confidence interval, artifact spec, and limitation allowed in the research post (`docs/research_post.md` and `13fweb/dist/blog/glass-plate-flaws/`). All values are verified directly from repository JSON outputs on 2026-12-27.

## 1. Released Artifacts & Citations

| Artifact | Value / Spec | Source |
|---|---|---|
| `plate_flaw_bamberg_v1` (v1.0.0) | `82,707` params (`3` seeds × `27,569`), fused Conv2d+BatchNorm2d depthwise-separable CNN + `9->24->24` local-PSF MLP; `338,140` B (`330 KB`) ONNX, `401,049` B PyTorch; locked cutoff `logit >= 0.3446` (`dev-93%` on `dev_expanded`); `2,753` cutouts/s/core (`363.2 ms` / 1k); max ONNX vs PyTorch diff `1.9e-6`; CC BY-NC 4.0; Zenodo `10.5281/zenodo.25520966` | `config.json`, `SHA256SUMS` |
| `plate_flaw_applause_tabular_v1` (v2.0.0) | `250` trees, `max_depth=6`, `15,250` nodes, `64` strictly dimensionless plate-relative catalog features from APPLAUSE DR4 SExtractor columns (zero FITS downloads); `492,802` B (`481 KB`) ONNX `ai.onnx.ml.TreeEnsembleRegressor`; `16,747` cand/s end-to-end on 1 CPU core (`159,394`/s score-only, `59.7 ms` / 1k e2e on 5-strip `p71826`, `131,275` dets); max ONNX vs sklearn diff `5.83e-6`, `0` classification flips, `0.0` singleton drift; modes: `recall-safe` (`tau_p = 0.1959 + 0.50 * (mu_p - 5.1125)`, shrunk `n0=100` bright-anchor q75) and `high-precision` (`>= 0.1959`); CC BY-NC 4.0; Zenodo `10.5281/zenodo.25651874` (concept `10.5281/zenodo.25520965`) | `config_applause_tabular.json`, `SHA256SUMS` |
| `rank_applause_candidates.py` | Standalone zero-pixel PEP 723 CLI routing `T2` survivors into Queue A (Gaia variability), Queue B (`B1` sub-Gaia repeaters + `B2` isolated single-epoch), and Queue C (suppressed) | `rank_applause_candidates.py` |
| Interactive Space | Static glass-plate blink comparator (`11` curated authorized-dev cases across `3` archives / `4` telescopes, including `2` honest failure-gallery cases) | `space/data/cases.json` |

## 2. Phase 3 Sealed Confirmations — Bamberg Pixel Model (`plate_flaw_bamberg_v1`)

| Claim / Split | Exact Verified Numbers | Source & Caveats |
|---|---|---|
| Confirmation A — Sealed Bamberg (`sealed_confirm_a_bamberg`, `11/12` astrometrically usable fields, `100` plates, `76,068` `iso20` flaws, `34,492` `iso60` flaws) | Locked `0.3446` (`iso20`): **`93.31%`** star keep vs **`91.05%`** `frozen_second` (`+2.27 pp`, 95% CI `[+1.51, +3.23]`) and **`74.25%`** `APPLAUSE >= 0.90` (`+19.06 pp`); **`7.12%`** flaw pass rate (`5,417/76,068`) vs **`12.06%`** `frozen_second` (`9,171`, **`-40.93%`**, 95% CI ratio `[0.538, 0.663]`, `11/11` fields improved) and **`32.95%`** `APPLAUSE >= 0.90` (`25,065`, **`-78.39%`**). Matched exact `90%` star recall (`iso20`): **`5.51%`** (`4,188`) vs **`11.38%`** `frozen_second` (`8,655`, **`-51.61%`**, CI `[0.439, 0.545]`), **`13.36%`** `gbdt_local_psf` (`10,164`), **`51.48%`** `APPLAUSE` (`39,158`, **`-89.30%`**). Seed spread across `3` seeds at matched `90%`: `6.01%`, `5.98%`, `6.15%` (`2.81%` relative spread). By station (`iso20` fixed): `203` South Africa `6.29%` flaw / `93.50%` star; `204` New Zealand `7.55%` / `94.78%`; `205` Argentina `9.15%` / `88.75%`. | `spike/results/phase3_confirm_a_bamberg.json`. Retired single-use test split. `1/12` fields excluded pre-scoring for astrometric failure. |
| Confirmation B — Sealed Near-Ecliptic Asteroids (`confirm_b_plates`, `450` plates queried, `242` with matches, `473` SkyBoT asteroids, `10,762` shifted trials -> `2` hits = `0.019%` chance) | Static-like `< 1.5` px (`n = 40`, `23` plates): locked `phase2` kept **`37/40` (`92.5%`)** vs `38/40` (`95.0%`) for `frozen_second` and `APPLAUSE >= 0.90` (`-2.5 pp`, lower 95% one-sided CI `-10.26 pp`, wide due to `n = 40`). Combined `< 5` px (`n = 171`): **`158/171` (`92.4%`)** vs `151/171` (`88.3%`) APPLAUSE. Trailed `>= 1.5` px (`n = 433`, `234` plates): **`330/433` (`76.21%`)** vs `399/433` (`92.15%`) `frozen_second` (`-15.94 pp`), dropping further on `>= 5` px trails (`60%–78%`). | `spike/results/phase3_confirm_b_asteroids.json`, `docs/experiments.md`. Retired single-use split. Confirms point-source scope limit (`< 5` px). |
| Confirmation C — Sealed Zero-Shot Hamburg (`confirm_c_hamburg_fields`, `7/8` usable fields in `110/111`, `55` plates, `45,967` `iso20` flaws) | **`FAIL_BAMBERG_ONLY`**: locked `0.3446` star keep collapsed to **`38.7%`**; at matched `90%` star recall, `phase2` passed `70.1%` flaws vs `69.0%` APPLAUSE, while pixel-free `gbdt_local_psf` passed `38.5%`. Round 0 diagnostic traced the pixel CNN failure to scanner background differences (`106` had flat `bg_std = 0.0`, pinning star cores at the `-8.0` `arcsinh` clip, median `-7.94`). | `spike/results/phase3_confirm_c_hamburg.json`, `docs/experiments.md`. Retired single-use split. Motivated zero-pixel cross-archive Cycle 2. |

## 3. Cycle 2 Phase 2 Sealed Confirmation — Cross-Archive Tabular Model (`plate_flaw_applause_tabular_v1`)

| Sealed Observatory (Unseen, Permanently Retired) | Data & Contamination | Matched-90% Flaw Pass Rate (vs APPLAUSE, 95% CI ratio) | Zero-Label Deployed Operating Points (star / faint / flaw / fl-per-plate / ops-per-plate) |
|---|---|---|---|
| `301` Tartu Old Observatory (all `12` fields, `42/48` non-empty plates) | `55,795` stars / `13,537` flaws; `0.02%` mean contam | `T2_multi`: **`14.77%`** vs `APPLAUSE` **`53.21%`** (**`-72.25%`**, CI `[0.177, 0.398]`, **`12/12` field wins**). (`T0_bamberg`: `26.48%`; `T1_multi`: `29.74%`). | `APPLAUSE >= 0.90`: `83.9%` / `74.0%` / `39.9%` / `129` / `600`. `T0_bamberg` fixed: `49.1%` / `16.9%` / `4.8%` (collapsed). `T2 recall-safe` (PRIMARY): **`92.5%` / `88.0%` / `24.1%` / `78` / `559`**. `T2 high-precision`: **`89.7%` / `84.3%` / `14.5%` / `47` / `480`**. |
| `301` Tartu (`5/5` pure native fields, `18/20` plates) | `28,905` stars / `5,333` flaws; `0.04%` contam | `T2_multi`: **`9.60%`** vs `APPLAUSE` **`58.30%`** (**`-83.53%`**, CI `[0.142, 0.238]`, **`5/5` wins**). | `APPLAUSE >= 0.90`: `81.4%` / `72.2%` / `40.5%` / `120` / `352`. `T2 recall-safe`: **`92.5%` / `89.0%` / `13.0%` / `39` / `205`**. `T2 high-precision`: **`89.0%` / `84.2%` / `8.9%` / `26` / `163`**. |
| `401` Tautenburg 2m Schmidt (`12/12` native 5-strip fields, `48/48` plates, `239` strips) | `800,399` stars / `8,768` flaws (`273,791` seam duplicates removed by `2.0"` dedup); `1.46%` mean contam | `T2_multi`: **`9.95%`** vs `APPLAUSE` **`43.15%`** (**`-76.95%`**, CI `[0.149, 0.311]`, **`12/12` field wins**). (`T0_bamberg`: `18.02%`; `T1_multi`: `13.15%`). | `APPLAUSE >= 0.90`: `94.8%` / `94.0%` / `48.8%` / `89` / `1,369`. `T0_bamberg` fixed: `61.6%` / `39.7%` / `6.3%` (collapsed). `T2 recall-safe` (PRIMARY): **`98.1%` / `97.5%` / `22.6%` / `41` / `1,578`**. `T2 high-precision`: **`94.9%` / `91.8%` / `14.6%` / `27` / `1,314`**. |
| Equal-archive summary & dev transfer benchmarks | Sealed verdict: **`PASS_PORTABLE_APPLAUSE`** (`24/24` wins, **`95.29%`** equal-archive mean star keep). Dev transfer (`cycle2_track1_phase1_eval.json`): `dev_expanded` `-82.1%` (`6.7%` vs `37.4%`), unseen `102` Hamburg Gr. Schmidt `-81.2%` (`9.4%`), unseen `106` Hamburg AG `-46.5%` (`33.1%`). | Source: `spike/results/cycle2_confirm_301_401_eval.json`, `spike/results/cycle2_track1_phase1_eval.json`. | Caveat: `401` `recall-safe` increased `OPEN`/plate (`1,536` vs `1,280`) due to `98.1%` star recall; `high-precision` lowered total `ops` (`1,314` vs `1,369`). Archive `103` (1m parabolic reflector) dropped to `27.1%` usable area from off-axis coma (out of scope). |

## 4. Honest Stop — Track 2 Trailed Moving Objects on Bamberg (`cycle2_track2_pilot_eval.json`)

- **Setup:** `32` unbiased near-ecliptic Bamberg exposures (`27` night groups), `15` matched isolated `>= 5` px asteroid trails (`0.469`/plate, `DEFF = 1.061`, `21/32` zero-trail plates; `9` in `5–8` px, `6` in `8–15` px).
- **Finding (`STOP_DIAGNOSE_HIGH_WORKLOAD`):** `8/9` `5–8` px trails were near-round (shorter than bright-star PSF diameter) and already kept by `plate_flaw_bamberg_v1`. At `80%` CV recall, `phys_gbdt` left `9,351` pre-Gaia candidates/plate (`5,079` star FA per `10k`) and `659–1,567` post-Gaia `G < 15` survivors/plate. Even restricting to `>= 8` px streaks (`6/6` kept by `frozen_second >= 0.85` + physical streak rules), `363` non-Gaia survivors/plate (`133` blended stars, `70` flaws) remained versus the `<= 10` target (`<= 30` advance gate).
- **Decision:** Halted Track 2 on Bamberg before downloading `dev_64` or touching `sealed_confirm_360`. Single-plate `3.55"/px` patrol optics cannot separate short trails from blends without deep static-sky subtraction or finer optics (`0.5"–1.4"/px`).

## 5. Cycle 3 Downstream Validation (Authorized Dev Sets Only: `102`, `106`, Bamberg `dev_expanded`)

Zero retraining, zero threshold changes, zero retired/sealed fields touched.

### 5A. Historical VSX Variable & Eruptive Star Recovery (`cycle3_recovery_pilot.json`)

- **External target selection before scoring:** Harvard CfA VizieR `B/vsx/vsx` (`Amp >= 2.0` mag or major eruptive/nova/CV/RCB/ZAND/FUor brighter than `flim - 0.5`).
- **Pooled (`3` archives, `154` full plates):** **`45` unique documented VSX stars**, **`158` detected object-epochs** (of `557` in WCS interior; shifted `+45"` chance `<= 1.056%`):
  - `102` Hamburg Gr. Schmidt (`32` pl): `68` epochs (`21` stars), `1.056%` chance -> **`92.65%`** `T2 recall-safe` (`100%` of `12` major eruptive epochs) vs **`91.18%`** `APPLAUSE >= 0.90`.
  - `106` Hamburg AG (`32` pl): `3` epochs (`1` star, `NSV 6878`), `0.000%` chance -> **`100.00%` (`3/3`)** `T2 recall-safe` vs **`33.33%` (`1/3`)** `APPLAUSE >= 0.90`.
  - Bamberg `dev_expanded` (`90` full pl): `87` epochs (`23` stars), `0.412%` chance -> **`97.70%`** `T2 recall-safe` (`93.10%` `high-precision`) vs **`89.66%`** `APPLAUSE >= 0.90` (`10/10` on Bamberg pixel CNN overlap).
  - **Pooled total:** **`95.57%` (`151/158`)** `T2 recall-safe` vs **`89.24%` (`141/158`)** `APPLAUSE >= 0.90` (**`+6.33 pp`**).
- **Documented misses (`7/158` total `T2` misses — never omitted):** `V1111 Cep` (`0/4` `T2` vs `4/4` APPLAUSE, bright `mag_rank = 0.03–0.05` blended/offset `1.9"–3.3"`, logits `-1.21` to `-5.29`), `V0614 Cep` (`1` faint epoch at `3.33"`), `V0575 Mon` (`1/2`, also missed by APPLAUSE), `MU Pup` (`1/2`, borderline `-0.323` vs `-0.273`).
- **Key multi-epoch rescues & swings:** `HD 5980` (`6/6` `T2` vs `5/6` APPLAUSE, `3.07` raw / `5.01` cal mag swing), `RS Hyi` (`4.30` mag, `4/4`), `U Tuc` (`4.50` mag, `5/5`), `KX Cas` (`4/4` `T2` vs `2/4` APPLAUSE, `1.69` cal mag), `V0570 Cas` (`4/4` vs `3/4`, `1.24` mag), `V0397 Cas` (`4/4` vs `2/4`), `NSV 6878` (`3/3` vs `1/3`), `V1515 Cyg` (`4/4` 1960 image plates + `8` 1960 refs + 1972 `p13254`, noting `1955` `p8895` fell outside WCS footprint box).

### 5B. `OPEN` Queue Decomposition (`cycle3_open_queue_audit.json`) & Two-Queue Zero-Pixel Ranker (`cycle3_contextual_ranker.json`)

- **Why deep `102` had `16,921` `OPEN` survivors/plate (`473,789` across `28` full plates):**
  - **`95.58%` (`452,849`)** `gaia_low_repeat`: genuine epoch-propagated Gaia DR3 stars (`< r_assoc`) with `< 30%` coverage on shallower reference plates.
  - **`2.75%` (`13,028`)** `faint_beyond_mag_comp`: MAST Pan-STARRS1 DR2 verified **`22.9%` (`8/35`, med `21.4` mag)** vs **`37.5%` (`15/40`)** on `+45"` shifted controls (mostly faint limit noise/grains).
  - **`1.14%` (`5,415`)** `gaia_blend_or_halo` (`65.7%` PS1, med `19.2` mag).
  - **`0.42%` (`1,996`)** `sub_gaia_real_repeater` (`>= 2` independent ref hits outside Gaia crop): MAST PS1 DR2 verified **`94.3%` (`33/35`, med `15.0` mag)** real stars!
  - **`0.11%` (`501`)** `near_ref_ambiguous`; **`0.00%` (`0`)** `unexplained_isolated_single_epoch`.
- **Two-Queue Zero-Pixel Ranker (`PASS_SHIP_RANKER`, `3/3` gates):**
  - **Uncatalogued workload drop (`Queue B` = `B1` sub-Gaia repeaters + `B2` isolated single-epoch including surviving flaws, vs raw `FLAW + OPEN`):**
    - `102` (`28` pl): **`17,500.3 -> 505.3`/plate** (`B1 = 2.5`, `B2 = 502.9`), **`-97.11%` mean** and **`-97.32%` p95** (`71,556.5 -> 1,916.4`/plate) vs raw `T2 recall-safe` (**`-96.36%`** vs raw APPLAUSE `13,879.9`).
    - `106` (`32` pl): **`747.0 -> 456.2`/plate** (**`-38.92%`** mean, **`-40.48%`** p95; **`-40.64%`** vs raw APPLAUSE `768.6`).
    - Bamberg `dev_expanded` (`90` pl): **`2,113.0 -> 764.4`/plate** raw non-Gaia (**`-63.82%`**).
  - **VSX retention:** **`150/158` (`94.94%`)** land in Queue A (`1` lost to Queue C = **`0.63 pp`** loss vs raw `T2`, `7` rejected upstream).
  - **Non-circular field ranking (`A_multi` calibrated cross-epoch swing, `45` unique VSX stars across `2,391–361,949` stars/field):**
    - Pooled `recall@50`: **`11.11%`** (`5/45`) vs `11.11%` (`APPLAUSE + A_multi`), `2.22%` (`T2 logit`), `0.120%` (`random`) -> **`92.6x` enrichment over random** (`152.5x` on Bamberg `dev_expanded`: `17.39%` at `@50`, `26.09%` vs `21.74%` APPLAUSE at `@100`).
    - Pooled `recall@100`: **`15.56%`** (`7/45`) vs `13.33%` (`APPLAUSE + A_multi`), `4.44%` (`T2 logit`), `0.240%` (`random`).
    - Plate-level `A_single` (`158` epochs): `T2` beats `APPLAUSE` at `@50` (`3.16%` vs `1.90%`), `@100` (`7.59%` vs `5.06%`), and `@500` (`19.62%` vs `14.56%`, vs `3.68%` random).
    - Top un-tuned field ranks: `SV Vir` (`#11 / 31,174`), `ST Crv` (`#12 / 31,174`), `HD 5980` (`#31 / 22,306`), `U Tuc` (`#36 / 22,306`), `NSV 6878` (`#44 / 2,391`), `RS Hyi` (`#58 / 22,306`), `RY Hyi` (`#89 / 22,306`), `KX Cas` (`#197 / 205,272` = top `0.096%`).
    - Honest limit: `recall@10` is `0.0%` because Queue A keeps `sextractor_flags != 0` blended/saturated detections whose inconsistent aperture photometry occupies top slots, and on `205k–362k`-star Galactic fields even top-`0.1%` stars rank below `#50`.

## 6. Hard Editorial Prohibitions

- **NEVER** claim the model discovered the Cen X-4 eruption (it did not, and no astronomer has confirmed any discovery).
- **NEVER** conflate development archive numbers (`102`, `106`, `dev_expanded`) with single-use sealed confirmation numbers (`sealed_confirm_a_bamberg`, `confirm_b_plates`, `confirm_c_hamburg_fields`, `301` Tartu, `401` Tautenburg).
- **Attribution:** APPLAUSE DR4 (CC0 1.0, AIP Potsdam / Hamburg / Bamberg / Tartu / Tautenburg), ESA Gaia DR3, IMCCE SkyBoT, AAVSO VSX (VizieR `B/vsx/vsx`), MAST Pan-STARRS1 DR2.

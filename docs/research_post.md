# Sorting dust from stars on century-old glass plates

A star that flares once and a speck of dust on the glass can each leave a bright spot on just one exposure. How many of those spots can we set aside without losing the star?

When we set both filters to keep about 90% of recurring stars, our catalog model passed 72% fewer suspected flaws than the archive score in Tartu and 77% fewer in Tautenburg. With the model's adaptive cutoff, the estimated number of candidates per plate fell 6.8% in Tartu and rose 15.3% in Tautenburg.

## 1.0 What counts as a flaw?

On Hamburg plate GS05117, our model rejected the sharp mark in the third image pair. It also rejected the known variable star V1111 Cep on every exposure where the catalog recorded it. A smaller pile of candidates can come at a cost.

[APPLAUSE DR4](https://www.plate-archive.org/cms/documentation/dr4/) contains 97,703 photographic plates, 125,473 scans, and about 4.49 billion detections [1]. The archive already supplies a neural network score, [model_prediction](https://www.plate-archive.org/metadata/applause_dr4/source/), for separating likely sources from artifacts [9]. Earlier work on the Harvard plates used local image profiles to filter defects [10]. We wanted to know whether a model could learn from the shape of nearby stars using just the measurements already in APPLAUSE, then carry that information to a different telescope.

After training our catalog classifier, T2, on Bamberg and Hamburg plates, we wanted to test it elsewhere. That meant labeling thousands of detections. Using Gaia and other exposures of the same patch of sky, we sorted them into three groups.

- A **repeat star** matches a Gaia DR3 position corrected for the date of the exposure [4]. It also appears on at least 30% of the reference plates that cover that position.
- A **proxy flaw** lies outside the exclusion radius around Gaia sources and has no nearby detection on the primary reference plates. It must be bright enough that we would expect to see it again. We set the limit at the 95th percentile of the plate's Gaia-matched magnitudes.
- We call the remaining usable detections **unresolved**. They include faint sources and uncertain matches. The evaluation code calls this group `OPEN`.

Only isolated detections from the first two groups enter the ranking comparison. An outburst can be bright on one plate and too faint in quiescence for Gaia or the reference plates. **Our test can reward the classifier for throwing that outburst away.** Counting the real events we lose requires an independent check.

## 2.0 Two observatories, two different questions

Neither Tartu nor Tautenburg contributed plates to training or model selection. At each observatory we selected twelve fields with four plates apiece. Before scoring a field, we checked how often bright Gaia stars appeared in each cell of a 6 × 6 grid. Cells had to lie away from the scan edge, recover at least 65% of those stars and normally have eight covering reference plates. Six of Tartu's 48 plates contributed no usable cells. All 48 Tautenburg plates contributed.

**How well does each score rank detections?** For each archive we used the labeled repeat stars to set a separate cutoff for each method. At about 90% star retention, T2 passed 14.77% of proxy flaws in Tartu, down from 53.21% for APPLAUSE. In Tautenburg it passed 9.95%, down from 43.15%.

**How much is left to inspect without those labels?** We compared the archive score at 0.90 with two rules that work without labels. One adjusts to likely stars on the plate. The other keeps a fixed threshold. Here we count both the proxy flaws and the unresolved detections that pass. The unresolved group can easily outweigh the savings on proxy flaws.

<!-- figure comparison -->

In Tautenburg the adaptive rule cut the average number of proxy flaws per plate from 89 to 41. Enough unresolved detections got through to raise the total from about 1,369 candidates to 1,578. Tartu saw a different pattern. Its mean fell from 600 to 559, while the 95th percentile rose from 2,407 to 4,277.

### Ranking with labels

We compared T2 with the archive score, a 22-feature model trained on Bamberg (T0), and a nine-feature model trained on the same archives as T2 (T1). The five Tartu fields with same-archive references form a subset of the twelve. The other seven allowed reference plates from the training archives.

| Archive | APPLAUSE | T0 | T1 | T2 | T2/APPLAUSE ratio (95% interval) |
|---|---:|---:|---:|---:|---:|
| Tartu, 12 fields | 53.21% | 26.48% | 29.74% | **14.77%** | 0.278 (0.177–0.398) |
| Tartu, 5-field subset | 58.30% | 23.48% | 23.29% | **9.60%** | 0.165 (0.142–0.238) |
| Tautenburg, 12 fields | 43.15% | 18.02% | 13.15% | **9.95%** | 0.231 (0.149–0.311) |

T2 needed a cutoff of 0.1652 in Tartu and 0.6618 in Tautenburg. To estimate the uncertainty in the ratios, we drew 2,000 samples of whole fields, using the same fields for both methods and refitting both cutoffs each time. These intervals describe variation among the selected fields. They cannot account for mislabeled events or predict performance at a third observatory.

Fitting the cutoffs **inside each field** gave T2 a lower proxy flaw rate in all 24 comparisons. Each fit used labels from that field, so the count cannot tell us how often the default setting would win.

### Operating without labels

The default, `recall-safe`, adjusts the cutoff using the scores of likely stars. The `high-precision` setting fixes the cutoff at 0.1959. The names describe the intended tradeoff. Neither guarantees a particular recall or precision. We used `model_prediction >= 0.90` for APPLAUSE. The archive's [summary counts](https://www.plate-archive.org/metadata/applause_dr4/process/) use a strict greater-than comparison.

| Archive | Rule | Stars kept | Faint stars kept | Proxy flaws passed | Mean load | 95th percentile |
|---|---|---:|---:|---:|---:|---:|
| Tartu | APPLAUSE ≥ 0.90 | 83.85% | 74.04% | 39.91% | 599.7 | 2,407.1 |
| Tartu | Adaptive T2 | 92.46% | 88.00% | 24.11% | 558.7 | 4,276.8 |
| Tartu | Fixed T2 | 89.67% | 84.33% | 14.46% | 479.9 | 2,835.1 |
| Tautenburg | APPLAUSE ≥ 0.90 | 94.81% | 94.00% | 48.76% | 1,368.8 | 3,985.6 |
| Tautenburg | Adaptive T2 | 98.13% | 97.45% | 22.64% | 1,577.6 | 4,742.7 |
| Tautenburg | Fixed T2 | 94.86% | 91.79% | 14.61% | 1,313.6 | 3,898.6 |

<!-- figure pareto -->

The adaptive rule kept more stars in both archives. Mean load fell 6.8% in Tartu and rose 15.3% in Tautenburg. At the 95th percentile, load rose 77.7% and 19.0%, respectively. With only 42 and 48 contributing plates, a few exposures can move those upper values substantially. These counts exclude repeat stars and tell us nothing about the time an astronomer spends on a candidate.

At Tautenburg, the fixed rule looks tempting. It passed about 70% fewer proxy flaws than APPLAUSE at nearly the same overall star retention. Among faint stars, though, retention fell from 94.00% to 91.79%. We define faint relative to each scan, at or beyond the 75th percentile of the magnitudes of likely stars.

## 3.0 How a catalog can describe a star

Near the corner of a plate, every star might stretch in the same direction. A long, narrow detection there could be ordinary. Near the center, the same shape might stand out. T2 compares each detection with nearby stars of similar brightness.

T2 starts with 35 SExtractor columns from a complete scan catalog. It selects a set of likely stars, which we call anchors, without consulting Gaia. It assigns detections to ten brightness groups and looks for up to 32 nearby anchors of similar brightness. For quantities such as elongation, it measures the difference from the local median in units of 1.4826 times the median absolute deviation. It also records the detection's rank among its neighbors.

<!-- figure pipeline -->

The model gets 31 measurements of shape, brightness, position, and quality, 14 local deviations, 14 local ranks, and five measures of alignment, density, and background. A 250-tree classifier turns those 64 numbers into a score [3]. Comparing neighbors reduces dependence on the scanner scale. Some cuts still use pixels. For example, the first pass excludes neighbors within at least 15 pixels.

On one Tautenburg plate with 131,275 detections, feature calculation took 7.015 seconds and ONNX scoring took 0.824 seconds. Combining the two timings gives 16,747 detections per second on one CPU core. Retrieving the catalog, merging overlaps, matching sources, and ranking candidates take additional time.

**One difference matters if you run the public script.** Our evaluation computed features separately on 239 solved strips of 48 Tautenburg plates. It removed 273,791 duplicate detections within two arcseconds of a match on another strip, keeping the one farther from an edge. Then it used up to 2,500 anchors per physical plate to set the adaptive cutoff.

By default the public script uses all anchors in each file, so five strip files get five cutoffs. Joining the raw files first would mix five coordinate systems in the neighbor search. On a Hamburg development plate, changing the anchor sample changed 5.73% of decisions. How much this matters in the two held-out archives remains unknown. Only the adaptive cutoff depends on that sample.

## 4.0 Why we left the pixels behind

Our first model [2] looked directly at a 32 × 32 pixel cutout. We gave the neural network a template of a nearby star's expected shape, the difference between the cutout and the template, and nine catalog measurements. We tested the model on the Bamberg Southern Sky Patrol, where we had trained it on other fields.

For the older Bamberg comparison we required ten reference plates and used no brightness cut on suspected flaws. The plan required two results. We wanted fewer suspected flaws than a network that saw only the cutout, and we had to preserve slow asteroids. A known asteroid gives us a real object that moves away before the next exposure. For short trails, its image can look like a star.

**The combined test failed.** The network passed the field comparison on eleven Bamberg fields. It missed the second requirement. Among 40 detections with predicted trails shorter than 1.5 pixels, it kept 37 and the simpler network kept 38. The one-sided 95% lower bound for the difference was −10.26 percentage points. We had required at least −3.

<!-- figure bamberg_ab -->

| Comparison | Star or asteroid retention | Proxy flaws passed |
|---|---:|---:|
| APPLAUSE ≥ 0.90, Bamberg | 74.25% | 32.95% |
| Single-cutout network, Bamberg | 91.05% | 12.06% |
| Plate-aware network, Bamberg | 93.31% | 7.12% |
| Predicted trail below 1.5 pixels, primary | 37/40 | — |
| Predicted trail below 5 pixels, supplementary | 158/171 | — |
| Predicted trail from 5 to under 8 pixels | 121/156 | — |
| Predicted trail of 8 pixels or more | 88/146 | — |

The wider group below five pixels looks encouraging at 158 of 171. It includes the original 40 and cannot replace the planned test. Across 450 near-ecliptic plates we matched 473 observations of 194 asteroids using SkyBoT [5]. We tested the pixel model here. We have no corresponding asteroid result for T2.

When we carried the Bamberg network to Hamburg archives 110 and 111, it kept just 38.74% of stars at its original cutoff. Even after we moved the cutoff to keep 90%, it passed 70.10% of proxy flaws. APPLAUSE passed 69.02%. An earlier catalog model passed 38.46%. That last result prompted us to try a model that could use the catalog alone. We have yet to isolate how much the scanner, optics, or training sample contributed to the failure.

<!-- figure observatories -->

## 5.0 When a trail search costs too much

We tried a separate detector on 32 Bamberg development plates. Of 68 isolated predicted asteroid trails at least five pixels long, 15 had usable matches. The detector kept 12 of those 15 in cross-validation, or 12 of 68 predictions overall. Its initial filter admitted known asteroid matches, so this is a diagnostic of the pipeline. A blind search could do worse.

Even a rule that kept all six long streaks in this small sample left 363 candidates per plate after excluding Gaia matches. Our limit for advancing was 30. We stopped before opening the reserved confirmation set.

## 6.0 What happened to known variable stars?

For a separate exploratory check, we went back to 154 development plates from Bamberg and Hamburg. We looked up 435 known variables and eruptive stars in the AAVSO International Variable Star Index (VSX) [6]. Counting every exposure that covered a target gave us 557 chances to see one.

On 399 occasions we found no associated catalog detection. We cannot tell from these counts how often the star was faint, blended, or missed for another reason. Only 158 detections of 45 stars in eight fields reached the classifiers. T2 kept 151 of them and APPLAUSE kept 141.

<!-- figure vsx_waffle -->

| Development archive | Footprint crossings | SExtractor detections (stars) | Shifted `+45"` chance rate | APPLAUSE `>= 0.90` kept | Adaptive T2 kept |
|---|---:|---:|---:|---:|---:|
| Hamburg Gr. Schmidt `102` (`32` pl) | 213 | 68 (`21` stars) | 1.06% | 91.18% | 92.65% |
| Hamburg AG `106` (`32` pl) | 10 | 3 (`1` star, `NSV 6878`) | 0.00% | 33.33% (`1/3`) | 100.00% (`3/3`) |
| Bamberg `dev_expanded` (`90` pl) | 334 | 87 (`23` stars) | 0.41% | 89.66% | 97.70% |
| All development plates (`154` pl) | 557 | 158 (`45` stars) | — | 89.24% (`141/158`) | 95.57% (`151/158`) |
| Sensitivity excluding `NSV 6878` | 547 | 155 (`44` stars) | — | 90.32% (`140/155`) | 95.48% (`148/155`) |

The two filters agreed on 135 detections to keep and one to reject. T2 alone kept 16. APPLAUSE alone kept six, four of them observations of V1111 Cep. Counting each observation as independent would give that star four votes. When we resampled entire stars, the 95% interval for the retention difference ran from −1.89 to +13.82 percentage points. The data allow either model to come out ahead.

One target, NSV 6878, coincided with detections on three Bamberg North training plates. Excluding it leaves 148 of 155 detections for T2 and 140 of 155 for APPLAUSE. We inspected V1515 Cyg before running the full search.

On the images below, the measured center of V1111 Cep shifts toward a neighbor. Blending could explain the misses. The last column shows a compact spot that T2 kept on the same Hamburg plate as the sharp mark in the opening figure. We suspect a defect, but absence on another exposure cannot prove that.

<!-- figure vsx_failures -->

## 7.0 Which candidates would someone actually see?

Of the 473,789 unresolved detections that survived T2 on 28 Hamburg Schmidt development plates, 452,849 matched Gaia but lacked enough repeats for the star label. Someone hunting for a source missing from Gaia could set those matches aside. An astronomer looking for a known star changing brightness would start there.

We split the survivors into two review lists. Queue A groups Gaia matches by star and ranks them by changes in brightness across exposures. Queue B holds sufficiently bright, clean detections without Gaia matches. We set aside blends, ambiguous matches, flagged candidates outside Gaia, and the faint tail in a third group, C.

Of the 158 known variable-star detections, T2 discarded seven. The next step sent 150 to A, one to C, and **none to B**. These variables give us no estimate of the fraction of unknown transients we would recover in B.

We applied the same routing rules to each filter. Each took the 95th percentile of the magnitudes of its own surviving Gaia matches, requiring at least 20 distinct stars. On the full set of 32 Hamburg Schmidt development plates, Queue B averaged 471 candidates per plate after T2 and 1,226 after APPLAUSE, a 61.6% reduction. That figure compares two complete pipelines. We have no estimate for a common magnitude limit or for how many real events either list contains.

<!-- figure routing_workload -->

| Development data | Plates used | Queue B after APPLAUSE | Queue B after T2 | Change |
|---|---:|---:|---:|---:|
| Hamburg Schmidt 102 | 32 | 1,225.7 | 470.6 | −61.6% |
| Hamburg AG 106 | 27 | 439.0 | 424.2 | −3.4% |
| Bamberg, single exposures without repeat checks | 90 | 886.6 | 754.7 | −14.9% |

What if a reviewer can check only ten stars per field in Queue A? **Neither filter placed any of the 45 targets in the first ten.** At fifty places T2 found five and APPLAUSE four. Remove NSV 6878, the one overlapping target, and both found four of 44. In Hamburg Schmidt the highest-ranked target was KX Cas, 196th among 205,344 stars.

<!-- figure rank_strip -->

| Queue A, 45 targets across eight fields | First 10 | First 50 | First 100 | First 500 |
|---|---:|---:|---:|---:|
| T2 | 0 | 5 | 7 | 8 |
| APPLAUSE | 0 | 4 | 5 | 7 |

An apparent change of 87 magnitudes is a reason to check the measurement. In five of eight Hamburg Schmidt fields the median swing among the top ten lay between 86.52 and 88.43 magnitudes. Those values suggest invalid photometry entering the ranking. Across 28 development fields, 185 of 280 top-ten slots carried a SExtractor flag. A blanket veto would also remove real variables. All six detections of HD 5980 carried flags.

## 8.0 The test we still need

In a search for a rare outburst, the most informative examples are the ones the two filters disagree about. We would draw a sample from both directions of disagreement and from the two groups where the filters agree. Reviewers could inspect the scans, other epochs, and deeper catalogs without knowing either score. We would keep an uncertain category and weight the groups back to their frequency on fresh plates.

That would tell us more about cataloged detections. To measure losses before a catalog exists, we need sources whose presence we know before extraction. A blind test could inject realistic one-epoch sources into fresh scans, run extraction and ranking, and count how many a reviewer sees in the first ten or fifty places.

For selected direct exposures, the evidence supports using T2 to prioritize catalog rows. Discarding every low-scoring detection could cost a transient search the very event it seeks. We report no new astronomical discovery.

## 9.0 Try the comparison

Open the [Glass-Plate Blink Comparator](https://huggingface.co/spaces/13fragments/plate-flaw-blink-comparator) and alternate between two exposures before revealing the filters' decisions. The eleven examples come from development plates. The selection includes both successes and errors.

To score a complete, single-scan catalog, supply the 35 columns in [the classifier](https://github.com/13fragments/plate-flaw-classifier/blob/v2.0.0/classify_applause_catalog.py). The model needs neighboring detections to compute its features. A shortlist of interesting rows loses that context.

```bash
uv run https://huggingface.co/13fragments/plate-flaw-applause-tabular/resolve/main/classify_applause_catalog.py exposure001.csv --out scores.csv
```

The later [experimental ranker](https://github.com/13fragments/plate-flaw-classifier/blob/5a6755bd44eeb43f3a728f3c423fb659a4b8d41c/rank_applause_candidates.py) also requires `ra` and `dec` in degrees, one file per physical exposure, and a Gaia table with `ra`, `dec`, and `g`. Include `pmra`, `pmdec`, and `source_id` where available. For CSV input it identifies plates by the filename before the first underscore. Give every exposure a distinct prefix and supply dates in file order.

```bash
uv run rank_applause_candidates.py exposure001.csv exposure002.csv \
  --epochs 1966.72,1969.63 --gaia gaia_field.csv \
  --refs reference001.csv reference002.csv --out ranked_candidates.json
```

Run the second command from the current repository. Each independent reference catalog needs sky coordinates. Two science exposures alone supply only one other exposure apiece. The B1 repeater list requires matches on at least two independent reference plates. For the Hamburg workload counts, the evaluator also screened cells for astrometry and coverage. The standalone ranker uses the catalog interior.

[Zenodo v2.0.0](https://doi.org/10.5281/zenodo.25651874) archives both classifiers and their aggregate results. The ranker and blink tool came later. The code uses the MIT license. The model weights and worked examples use CC BY-NC 4.0.

## A.1 What changed during the study

- We inspected the early field `test_cen` more than once while defining labels. We retired the subsequent Bamberg, Hamburg, Tartu, and Tautenburg confirmation sets after use. A [December 21 amendment](https://github.com/13fragments/plate-flaw-classifier/commit/905ed584e219df612eef3d0346bf580c4cffcbc6) adapted the grid to Hamburg's smaller field and relaxed the reference and image acceptance limits.
- We originally reported that the catalog model passed every development check. The automated verdict omitted the workload and faint-star conditions. Adaptive load in Hamburg 102 rose from 9,993 to 12,540 rows per plate, failing the written workload rule. The later [confirmation protocol](https://github.com/13fragments/plate-flaw-classifier/commit/884040b7cd28131f22424969a8318f7039a2c748) used separate criteria for recurrence, ranking, retention, flaw rejection, and speed. Both archives met those criteria. They imposed no cap on unresolved rows.
- The held-out instruments can share sky with training images. One Hamburg training field and a Tartu field have image centers about 0.15° apart and five reference candidates in common. The manifests cannot establish which candidates both used. A separate development check found the NSV 6878 overlap and shared reference candidate 94239.
- For a modern counterpart check [7], we planned 400 positions in Pan-STARRS1 DR1. We queried MAST DR2 instead, using 105 science positions and 40 shifted controls. Of 35 repeating non-Gaia candidates, 33 had a match within 3.5 arcseconds, compared with 15 of 40 controls. This small check cannot establish Queue B purity.
- The routing analysis restored ten reference plates omitted in an earlier draft and excluded five Hamburg AG plates with no usable area. The saved CLI comparison covers two fields using NPZ files. CSV input and other fields remain outside that check.
- Gemini and Codex assisted with scripts, statistical checks, and editing. The authors are responsible for the conclusions.

## A.2 How to read the counts

The two archives supplied 55,795 and 800,399 eligible isolated repeat-star detections, respectively, and 13,537 and 8,768 eligible proxy flaws. One star can appear many times. We sampled up to 5,000 stars, 8,000 flaws, and 3,500 unresolved rows per plate and weighted each group back to its eligible count. On Tautenburg at most 240,000 star rows entered the comparison. The mean fractions of valid grid cells passing the quality screen were 35.7% in Tartu and 68.3% in Tautenburg.

To check the flaw labels, we looked for repeat detections on two extra plates. We subtracted chance matches at shifted positions, set negative differences to zero, and divided by the repeat-star recovery rate with a 20% floor. The plate averages were 0.02% in Tartu and 1.46% in Tautenburg. Plates with no covered examples contributed zero. One Tautenburg field averaged 11.86%, with one plate at 24.95%. An outburst visible only once would escape this audit entirely.

The [evaluation notes](https://github.com/13fragments/plate-flaw-classifier/blob/main/eval/RESULTS.md) give the sampling rules, thresholds, and exclusions. The [experiment log and evidence ledger](https://github.com/13fragments/plate-flaw-classifier/tree/main/docs) record the decisions and sources [8]. The public archive includes summary statistics. Rebuilding the bootstrap from individual scores would require additional data.

## A.3 Where the numbers come from

| Measurement | Saved file in the repository | Status |
|---|---|---|
| Tartu and Tautenburg | `spike/results/cycle2_confirm_301_401_eval.json` | Held-out instruments |
| Catalog development | `spike/results/cycle2_track1_phase1_eval.json` | Development |
| Speed and export comparison | `config_applause_tabular.json` and `config.json` | Release measurements |
| Bamberg fields | `spike/results/phase3_confirm_a_bamberg.json` | Passed A |
| Asteroid retention | `spike/results/phase3_confirm_b_asteroids.json` | Failed B |
| Hamburg transfer | `spike/results/phase3_confirm_c_hamburg.json` | Failed C |
| Trail pilot | `spike/results/cycle2_track2_pilot_build.json` and `spike/results/cycle2_track2_pilot_eval.json` | Stopped in development |
| Variable stars and ranking | `spike/results/cycle3_recovery_pilot.json` and `spike/results/cycle3_contextual_ranker.json` | Exploratory |
| Counterpart audit and CLI check | `spike/results/cycle3_open_queue_audit.json` and `spike/results/cycle3_cli_parity.json` | Exploratory |

## A.4 Sources

1. APPLAUSE DR4 (Archives of Photographic PLates for Astronomical USE, Data Release 4), CC0 1.0, Leibniz Institute for Astrophysics Potsdam (AIP), Hamburger Sternwarte, Dr. Karl Remeis Observatory Bamberg, Tartu Observatory, and Thueringer Landessternwarte Tautenburg. https://www.plate-archive.org/
2. Christian Gruber (2026). `plate_flaw_bamberg_v1` (v1.0.0), CC BY-NC 4.0. https://doi.org/10.5281/zenodo.25520966
3. Christian Gruber (2026). `plate_flaw_applause_tabular_v1` (v2.0.0), CC BY-NC 4.0. https://doi.org/10.5281/zenodo.25651874
4. ESA Gaia Collaboration (2023). Gaia Data Release 3 (DR3). https://www.cosmos.esa.int/web/gaia/dr3
5. Jerome Berthier and colleagues (2006). SkyBoT (Sky Body Tracker), IMCCE. https://vo.imcce.fr/webservices/skybot/
6. Christopher Watson, Arne Henden, and Aaron Price (2006). AAVSO International Variable Star Index (VSX), VizieR catalog `B/vsx/vsx`. https://cdsarc.cds.unistra.fr/viz-bin/cat/B/vsx
7. Kenneth Chambers and colleagues (2016) and Heather Flewelling and colleagues (2020). Pan-STARRS1 Data Release 2 (DR2), STScI MAST. https://outerspace.stsci.edu/display/PANSTARRS/
8. Christian Gruber (2026). Experiment log (`docs/experiments.md`) and evidence ledger (`docs/blog_evidence_ledger.md`). https://github.com/13fragments/plate-flaw-classifier
9. The APPLAUSE team. Data Release 4, section 4.4 on artifact classification. https://arxiv.org/html/2404.17355v1
10. Tang and colleagues (2013). Improved photometry for the Digital Access to a Sky Century at Harvard project. https://arxiv.org/abs/1304.7504

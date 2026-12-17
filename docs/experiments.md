# Experiments and decisions

This record moved from the project incubator on 2026-12-17. File paths start at the root of this repository.

## Problem

Old astronomical photographs on glass plates have scratches, dust, and chemical spots that look like stars. A search for new stars on these plates must look at all of them. The [APPLAUSE archive](https://www.plate-archive.org/) has a filter that gives each detection a score from 0 to 1. On four plates from 1969, between 1,200 and 3,700 detections per plate have a score of at least 0.9 but match no known star.

## Why it matters

A better filter makes the search for unreported eruptions practical across a full archive. The owner also wants a result that gets public attention for 13fragments. Old star photographs interest more people than handwriting recognition does.

## Goal

A classifier with less than 100,000 parameters that runs on an ordinary processor, and that lets through at most half of the flaws that the APPLAUSE filter lets through.

## Open questions

- Does the classifier keep real stars that appear one time only, such as a nova? The third test says yes for objects brighter than magnitude 14.
- Does it work on plates from other telescopes? The second test says yes for the three Bamberg stations. Other surveys are not tested.
- Do the Shanghai group's data and weights become public?
- The labels use Gaia positions. Does the Gaia license allow this for a released model? If not, the labels must come from repetition alone.

## Prior art

Checked on 2026-12-16.

| Work | Method | Reported result | Weights found |
|---|---|---|---|
| [Plate-YOLO](https://arxiv.org/abs/2610.25677) (2026) | Object detector | 97.0% precision, 88.0% recall; 6.61 s per plate on an RTX 3090 | No |
| [Xu et al.](https://arxiv.org/abs/2604.04714) (2026) | Swin Transformer | 85.13% accuracy; 20,000 detections in 7.8 s on an RTX 3090 | No |
| [APPLAUSE DR4](https://arxiv.org/abs/2404.17355) (2024) | Convolutional network by Matijevic (2019), 370,817 parameters | No score found | [Yes](https://github.com/astrotuvi/pyplate), Apache-2.0 |
| [Bruehl et al.](https://arxiv.org/abs/2604.18799) (2026) | Gradient boosting on 23 measurements | Area under the curve 0.81 on 250 image pairs | [Code only](https://github.com/dca-doherty/VASCO-ML) |

Each work uses its own test data, so the results are not comparable.

## First experiment plan

Hypothesis: a network with less than 100,000 parameters lets through at most half of the flaws that the APPLAUSE filter lets through, when both keep the same share of real stars.

1. Take seven sky fields of the Bamberg southern survey that do not overlap: four for training, one for development, and two for the test. In each field, select 12 plates for images and 30 other plates as a reference.
2. Label each detection without reading by eye:
   - **Star:** it matches a Gaia star, and it appears on at least 30% of the reference plates.
   - **Flaw:** no other plate of the field shows anything within 20 arcseconds, and there is no Gaia star brighter than magnitude 15.5 within that distance.
   - All other detections get no label. Faint stars at the limit of a plate are in this group.
3. Train on image cutouts of 32 by 32 pixels, with three seeds. Choose all settings on the development field.
4. Run the test fields one time. Compare with the APPLAUSE score, and with a simple model that uses only the measurements in the archive.
5. Look at 100 test cutouts without their labels, to estimate the label error.

The test fields are the field of Cen X-4 and a field far from the Milky Way. The Cen X-4 field has plates from the station in Argentina, which the training does not use.

Main score: the share of flaws that pass when the model keeps as many real stars as the APPLAUSE filter does at a score of 0.9. Stars are weighted to the same brightness distribution as the flaws. Without this step, a model could win because flaws are fainter.

Change before the first training run (2026-12-16): the positions on some plates are wrong by 15 to 45 arcseconds in a part of the plate. There, real stars got the label "flaw". Five plates had most of these errors. All labels in an area of 1.5 degrees are now removed when less than 80% of its bright Gaia stars are at their expected position. The benchmark session reported this error first. The check uses no model score.

Checks added before the test run (2026-12-16). They do not change the decision rule:

- **Known asteroids.** The benchmark session found 23 known asteroids on 11 other plates. Each is a real object that appears one time. Count how many pass the filter and how many pass the network, with the pass limit from the development field.
- **Blind reading.** Claude read 100 test cutouts without labels. Count the passes separately for cutouts that look like stars and cutouts that look like flaws.
- **Plates where the filter fails.** The filter loses more than 30% of the stars on a few test plates. Repeat the comparison without them.

Decision rule:

- At most 50% of the filter's flaws pass on both test fields, and all four Cen X-4 detections pass: continue with other telescopes and a public demonstration.
- Between 50% and 80%, or a lost Cen X-4 detection: make one change, then decide again.
- More than 80%: stop, and record why.
- If the simple model gets within 10% of the network, use the simple model.

Expected effect: 50%, against a noise that the spread between plates and seeds will show.
Cost cap: no cash and one day on the Hetzner server. Owner steps: none.

## First experiment result

Run on 2026-12-16 on the Hetzner server. Cost: no cash.

**Reading: the second branch of the decision rule applies. Make one change, then decide again.** The network is much better than the filter in one test field. In the Cen X-4 field it is at the limit of 50%, and one of the three seeds loses a Cen X-4 detection.

Flaws that pass, at an equal share of stars kept:

| Field | Filter | Network, three seeds | Ratio | 95% interval by plate | Simple model |
|---|---|---|---|---|---|
| Development | — | — | 0.27 to 0.28 | 0.22 to 0.33 | 0.54 |
| Test, Cen X-4 | 1,497 of 3,516 | 719 to 746 | 0.48 to 0.50 | 0.35 to 0.62 | 0.76 |
| Test, far from the Milky Way | 3,625 of 11,439 | 446 to 497 | 0.12 to 0.14 | 0.09 to 0.20 | 0.35 |

The network has 26,273 parameters. The archive's filter has 370,817. One processor core classifies 4,174 cutouts per second. At that speed, all 4.486 billion detections of the archive take about 12 days on one core, without the time to download and read the scans.

What the checks show:

- **The telescope matters.** In the Cen X-4 field, the ratio is 0.41 on plates from South Africa and New Zealand, which the training used. It is 0.62 to 0.67 on the plates from Argentina, which the training did not use.
- **Cen X-4.** Two seeds keep all four detections. The third seed loses the one of 7 July 1969, by a small distance to the pass limit. The filter keeps all four.
- **Known asteroids.** The filter keeps 19 of 23. The network keeps 18, 18, and 19. The network does not lose more objects that appear one time, and it does not save more.
- **Blind reading.** Of the 40 cutouts with a clear reading and the label "flaw", 27 looked like flaws and 13 looked like stars. Of the 13, the filter passes 11 and the network passes 6 or 7. Most of the gain in this small sample is there, where a person cannot see the difference.
- **Faint stars.** None of the 50 flaws in the blind reading has a Gaia star brighter than magnitude 17 within 8 arcseconds. The label "flaw" is therefore probably correct for them.
- **Plates where the filter fails.** Without them, the ratios are 0.49 to 0.50 and 0.10 to 0.11. These plates do not cause the result.

Check added after the test run: a flaw has no star within 20 arcseconds by definition, so the network could learn "has a neighbor" instead of "is a star". With only isolated stars in the comparison, the ratios are 0.50 to 0.52 and 0.12 to 0.14. The effect is small, but it moves the Cen X-4 field above the limit.

Changes from the plan:

- Two plates from Argentina have no usable labels after the position check, so the Cen X-4 field has 10 useful plates and not 12.
- The training was restarted one time after 15 minutes with a faster memory layout and a batch of 256. No test field was used for this.

What this result does not support: a claim that the network is the best plate classifier. It beats one filter on plates of one survey, with labels made by the same method as its training labels. The network also did not find the Cen X-4 eruption.

Files: `spike/results/test_first.json`, `audit_first.json`, `development_first.json`, `faint_stars.json`, `review_sheet.png`, and `review_by_eye.json`.

## Second experiment plan

Written on 2026-12-16, before the download. Hypothesis: with plates from Argentina in the training, the network lets through at most half of the filter's flaws on new fields.

1. Add four training fields with up to 12 plates from Argentina each: 17 h, -12 degrees; 6 h, -38 degrees; 22 h, -38 degrees; and 13 h, -64 degrees. About 30 such plates exist there. All other training data stay the same.
2. Use the mean score of the three seeds as one model. Single seeds disagree on weak detections.
3. Use two new test fields that no model or person has seen: 13 h, -38 degrees, near the Milky Way; and 4 h, -25 degrees, far from it. Each has 12 plates with up to 6 from Argentina.
4. In the main score, compare the flaws only with stars that are as isolated as the flaws.
5. Run the test fields one time. Run the model of the first round on them too, to show what the new plates change.

Decision rule, the same limits as before:

- At most 50% of the filter's flaws pass on both new fields, and all four Cen X-4 detections pass: continue with other telescopes and a public demonstration.
- Any other result: stop the project at this point, and record what the model can and cannot do. The plan allows one change, and this is it.

Also report, without a limit: the ratio on the plates from Argentina alone, and how many of the 23 asteroids pass.

Cost cap: no cash and half a day on the Hetzner server.

## Second experiment result

Run on 2026-12-16. Cost: no cash.

**Reading: the decision rule says stop.** The first condition holds with a wide margin. The second condition fails: at the pass limit of the rule, the model rejects two of the four Cen X-4 detections.

Flaws that pass, at an equal share of stars kept. Each model is the mean of its three seeds:

| Field | Filter | Second model | Ratio | 95% interval by plate | Ratio of the first model |
|---|---|---|---|---|---|
| New, near the Milky Way | 2,876 of 8,422 | 318 | 0.11 | 0.10 to 0.13 | 0.11 |
| New, far from it | 2,149 of 7,454 | 329 | 0.15 | 0.11 to 0.24 | 0.16 |
| Cen X-4, seen before | 1,436 of 3,311 | 513 | 0.36 | 0.24 to 0.43 | 0.49 |

- **Plates from Argentina.** The new training plates help in the Cen X-4 field: the ratio on its plates from Argentina falls from 0.63 to 0.36. On the new fields, it is 0.10 and 0.21, and the first model already had 0.12 and 0.24.
- **Cen X-4.** The second model rejects the detections of 7 July and 15 July 1969. It keeps those of 31 July and 1 August. The mean of the first model's seeds keeps all four.
- **Known asteroids.** The filter and both models keep 19 of 23.

### Why the two conditions disagree

This part was calculated after the result, so it does not change the reading. The rule sets the pass limit where the filter has it. There, the filter itself loses 22% of the real stars in the Cen X-4 field. At such a limit, a good model can also lose some of four real detections.

| Cen X-4 field | Stars kept | Flaws that pass | Cen X-4 detections kept |
|---|---|---|---|
| Filter at its usual limit of 0.9 | 78% | 1,436 | 4 of 4 |
| Second model at the same share of stars | 78% | 513 | 2 of 4 |
| Second model at a lower limit | 90% | 793 | 4 of 4 |

At a limit that keeps 90% of the stars, the second model lets 598 and 682 flaws through on the new fields. The filter lets 4,173 and 3,723 through at the same share of stars.

Four detections of one object are too few to measure the loss of real objects. A better check is a larger set of known asteroids on new plates, with the limit fixed before the run at 90% of the stars of the development field. That needs a decision by the owner, because the rule ends the project here.

### Changes from the plan

- Nine of the 29 plates from Argentina in the training fields show another part of the sky than their entry in the archive says. They have no labels. One test plate has the same problem. The training therefore has 20 new plates, and the test fields have 11 and 10 useful plates.
- The first network was trained on the server, and the other two on a Mac with the same cutouts and settings. Another program slowed the server down. The training losses agree.

### Limits of this result

- The labels of the test come from the same method as the labels of the training. People did not check the labels on the new fields.
- All plates come from one survey. The archive's filter was made for many surveys.
- One of the two detections that the model rejects is from the first days of the Cen X-4 eruption. A public text must not say that this model found the eruption or would have found it.

Files: `spike/results/test_round_two.json` and `compare_limits.json`.

## Third experiment plan

Written on 2026-12-17, before any model scored an asteroid of this test. The owner reopened the project for this test.

Question: does the model lose real objects that appear one time? Known asteroids are such objects.

1. Take 240 random plates of the three Bamberg stations near the ecliptic. No training or test used them, and they are at least 10 degrees from the centers of the training fields.
2. Calculate the positions of the known asteroids up to magnitude 14 with [SkyBoT](https://ssp.imcce.fr/webservices/skybot/). Keep an asteroid when no Gaia star brighter than magnitude 15.5 is within 20 arcseconds and the plate has a detection within 10 arcseconds. Take the nearest detection. Count chance matches at eight shifted positions.
3. Use one model only: the second model, as the mean of its three seeds. Its pass limit is fixed at 0.283, which keeps 90% of the stars in the development field.
4. Compare it with the filter at its usual limit of 0.9, for the same asteroids. Calculate the 95% interval of the difference by plate.

The flaws at this limit are already known from the second test: the model lets 672 of 8,422 and 633 of 7,454 pass on the two new fields. The filter lets 2,876 and 2,149 pass. This test therefore only checks the loss of real objects.

Decision rule, for the share of asteroids that the model keeps minus the share that the filter keeps:

- Zero or more: continue with a public demonstration.
- Below zero, and the lower end of the interval is above -5 percentage points: a tie. Continue, but do not say that the model saves more objects.
- Any other result: stop the project.

The test needs at least 150 asteroids. If there are fewer, add plates from the same random list before the scoring. Also report the filter at the limit that keeps 90% of the stars, the first model, and the result for each station.

Cost cap: no cash and two hours on the Hetzner server.

## Third experiment result

Run on 2026-12-17. Cost: no cash.

**Reading: continue with a public demonstration.** The model keeps more of the real one-time objects than the filter does at its usual limit. The difference is 9.9 percentage points, with a 95% interval of 4.7 to 15.4.

The 240 plates gave 203 images of 109 known asteroids, on 110 of the plates. The search found no chance match at the shifted positions.

| Classifier and limit | Asteroids kept, of 203 | Flaws that pass, near the Milky Way | Flaws that pass, far from it |
|---|---|---|---|
| Filter at 0.9 | 175 (86%) | 2,876 of 8,422 | 2,149 of 7,454 |
| Filter at the limit for 90% of the stars | 191 (94%) | 3,846 | 2,970 |
| Second model at the limit for 90% of the stars | 195 (96%) | 672 | 633 |
| First model at the limit for 90% of the stars | 191 (94%) | 764 | 684 |

- **Pairs.** The model alone keeps 25 asteroids, and the filter alone keeps 5.
- **Brightness.** The gain comes from asteroids brighter than magnitude 13: 162 of 163 against 142. Between magnitudes 13 and 14, both keep 33 of 40.
- **Stations.** The model keeps 128 of 132 from South Africa against 116, and 66 of 70 from New Zealand against 58. Only one asteroid is on a plate from Argentina, so the test says nothing about that station.
- **Cen X-4.** At this limit, the model keeps all four detections. The one of 7 July 1969 passes by only 0.0008, so this is not evidence of a safe margin.

### Limits of this result

- The limit of 0.9 for the filter comes from this project's earlier search and is not an official setting. At an equal share of stars, the filter keeps about as many asteroids as the model, but it lets about five times as many flaws through.
- The flaw counts come from the second test, and the limit of 90% was chosen after that test. The asteroid counts are new.
- The asteroids are brighter than magnitude 14. Fainter objects are not tested.
- The model is the mean of three networks, so it has 78,819 parameters. It classifies about 1,400 cutouts per second on one core. The full archive would take about 37 days on one core, without the time to read the scans.
- SkyBoT gave one asteroid more or less when the same plates were asked again. This changes the number of asteroids a little, but it does not favor a classifier.

### Before a public demonstration

1. A person checks a sample of the flaw labels on the two new fields.
2. The owner decides how to use the labels, because the Gaia license has conditions for commercial use.
3. An astronomer confirms the Cen X-4 find before a public text uses it. The model did not make this find.

Files: `spike/results/limits.json` and `test_asteroids.json`.

## Improvement plan

Written on 2026-12-17, before any variant was trained.

Question: can a small change make the model pass fewer flaws at the same share of kept stars?

What the errors show, on the four used fields with stored scores:

- The second model passes 2,477 of 22,360 flaws at its fixed limit. Five plates hold 749 of them.
- Wrong star positions explain about 4% of the passed flaws. The flaw labels are therefore not the main cause.
- Most passed flaws look like a star when a person sees only the cutout.
- Many lost stars come from plates on which all stars are stretched, or they are near a brighter star.

The model sees one cutout and does not know what a star looks like on that plate. The plan tests this idea first.

Variants, all with the training recipe of the second model:

1. `single`: one cutout, eight training fields. This is the present recipe.
2. `reference`: a second image channel. It is the median of the 24 nearest detections of similar brightness on the same plate. It uses no star catalog.
3. `reference_wide`: the same input, with 1.5 times as many filters in each layer.
4. `reference_catalog`: the mean of the score of `reference` and the score of the simple model on the ten catalog values.
5. `single_more` and the best of the variants 2 to 4 with more data: the training also uses the four other practice fields. Each practice field is scored by networks that did not see it.

Practice fields: `development`, `test_cen`, `test_pole`, `test_dense`, and `test_sparse`. Their results are known, so they cannot serve as a test again. They can serve for this choice.

Measure: the number of flaws that pass when the model keeps 90% of the stars in each field. Only isolated detections count. Each variant is the mean of two seeds.

Decision rule: a variant helps if all three conditions are true.

- It passes at least 20% fewer flaws than `single` on the five fields together.
- The 95% interval of that ratio, by plate, is below 1.
- It passes fewer flaws in at least four of the five fields.

If no variant helps, the second model stays. If a variant helps, the best one is trained on all 13 fields. It then gets one test on new sky fields and on asteroids from unused plates. No improvement is claimed before that test.

Cost limit: no cash. The training runs on the Mac and the data work on the Hetzner server.

### State on 2026-12-17: stopped before the end

The owner stopped this work and gives it to another agent. The plan above is not complete, so these numbers are not a result yet.

Flaws that pass when each field keeps 90% of its stars, of 33,321, as the mean of two seeds:

| Variant | Parameters | Flaws that pass | Ratio to `single` | 95% interval |
|---|---|---|---|---|
| `single` | 26,273 | 3,212 | 1.00 | |
| `reference` | 26,489 | 1,777 | 0.55 | 0.48 to 0.63 |
| `reference_wide` | 56,313 | 1,691 | 0.53 | 0.45 to 0.60 |
| `reference_catalog` | | 1,951 | 0.61 | 0.52 to 0.69 |
| Filter | 370,817 | 15,870 | 4.94 | 4.11 to 5.88 |

The variants with the reference image pass fewer flaws in all five fields, so they meet the decision rule on the practice fields.

Not done:

1. The three `_more` variants. No run finished. Start them with `compare_variants.py single_more reference_more reference_wide_more`.
2. A check for a shortcut. The reference image can tell the network where on the plate a detection is. Train a network on the reference image alone. It must not separate stars from flaws much better than chance.
3. The asteroids with their reference images. `cut_asteroid_references.py` stopped after 72 of 203. A second start continues the work. These asteroids are used, so this is a check and not a test.
4. The final test on new sky fields and on asteroids from unused plates.

Data: `spike/data/practice/` on the Mac has all 13 fields and the finished networks. The server has the same files without `test_pole`, at `/mnt/data/incubator-spikes/plate-flaws/practice`.

## Sources

- [APPLAUSE DR4](https://www.plate-archive.org/): scans and detections, stated as CC0 1.0
- [Gaia DR3](https://gea.esac.esa.int/archive/): star positions and magnitudes
- [SkyBoT](https://ssp.imcce.fr/webservices/skybot/), IMCCE: positions of known asteroids

## Decision log

- 2026-12-16: Started the project with a test on Hetzner. Reason: the owner wants a result that interests a general audience.
- 2026-12-16: The benchmark moved to its own project, `plate-reading-benchmark`. Reason: owner decision.
- 2026-12-16: First test done. The decision rule asks for one change and a second run. Reason: the ratio is 0.48 to 0.50 in the Cen X-4 field, and one seed loses a Cen X-4 detection.
- 2026-12-16: Second test done. The decision rule says stop, because the model rejects two of four Cen X-4 detections. The ratio on the new fields is 0.11 and 0.15. The owner decides if a larger asteroid test reopens the project.
- 2026-12-17: The owner reopened the project for an asteroid test. Reason: four detections of one object were too few to measure the loss of real objects.
- 2026-12-17: Asteroid test done. The model keeps 195 of 203 asteroids, and the filter keeps 175. The rule says continue with a public demonstration.
- 2026-12-17: The project moved from the incubator to its own private repository in the 13fragments organization. Reason: owner decision.
- 2026-12-17: The owner wants a better model before a public demonstration. The five used fields become practice fields, and a later test needs new fields.
- 2026-12-17: The owner stopped the improvement work. Another agent continues it.

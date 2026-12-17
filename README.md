# plate-flaw-classifier

A small neural network that separates stars from flaws on scanned astronomical photographs. The photographs are glass plates with scratches, dust, and chemical spots that look like stars.

This repository is private. The model is not released.

## Results

The tests compare the model with the filter of the [APPLAUSE plate archive](https://www.plate-archive.org/), on plates that the training did not use.

| Classifier | Known asteroids kept, of 203 | Flaws that pass, near the Milky Way | Flaws that pass, far from it |
|---|---|---|---|
| Filter at a score of 0.9 | 175 (86%) | 2,876 of 8,422 | 2,149 of 7,454 |
| This model | 195 (96%) | 672 | 633 |

An asteroid is a real object that appears at its position one time, as a new star does. The model is the mean of three networks with 26,273 parameters each. It classifies about 1,400 cutouts per second on one processor core.

Limits:

- The limit of 0.9 for the filter comes from an earlier search in this project. It is not an official setting. At a lower limit, the filter keeps 191 asteroids, but about five times as many flaws pass as with this model.
- All plates come from the Bamberg southern survey, 1963 to 1976. Other surveys are not tested.
- The asteroids are brighter than magnitude 14. Fainter objects are not tested.
- No person has checked the flaw labels of the two test fields.

[docs/experiments.md](docs/experiments.md) has the plans, the decision rules, all results, and the decision log.

## Repeat the asteroid test

You need [uv](https://docs.astral.sh/uv/). The test runs on a processor in less than one minute and needs no download from the archive.

```bash
cd spike
sh restore_inputs.sh
uv run --with numpy --with scipy --with torch --with scikit-learn --with joblib python3 test_asteroids.py
```

The output must show `"second": 195` and `"filter_usual": 175` under `kept`.

## Layout

- `models/first` and `models/second`: the network weights of each training round. The results above use `second`.
- `spike/`: the scripts for data, training, and tests. [spike/README.md](spike/README.md) gives the order.
- `spike/inputs/`: the plate selection, the asteroid cutouts, and the key of the blind reading.
- `spike/results/`: the results of each test.

The plate cutouts for the training are not in the repository, because they take about 5 GB. The scripts make them again from the archive.

## Before a release

1. A person checks a sample of the flaw labels on the two test fields.
2. The owner decides how to use the labels. They use star positions from Gaia, and the Gaia license has conditions for commercial use.
3. An astronomer confirms the Cen X-4 find before a public text uses it. This model did not make that find.
4. The owner chooses a license. The repository has none now.

## Sources

- [APPLAUSE DR4](https://www.plate-archive.org/): scans and detections, stated as CC0 1.0
- [Gaia DR3](https://gea.esac.esa.int/archive/): star positions and magnitudes
- [SkyBoT](https://ssp.imcce.fr/webservices/skybot/): positions of known asteroids

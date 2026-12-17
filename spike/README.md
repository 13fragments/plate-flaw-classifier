# Spike: can a very small network separate stars from plate flaws?

To start from the stored inputs and networks, run `sh restore_inputs.sh`. No step costs money or calls a paid API. The steps ran on the Hetzner server in `~/incubator-spikes/plate-flaws`.

1. `select_plates.py` selects the fields and plates, and downloads the detection lists.
2. `fetch_gaia.py` downloads the Gaia stars brighter than magnitude 15.5.
3. `cut_patches.py` reads each plate scan into memory and cuts out the detections. It reads about 35 GB.
4. `label_detections.py` labels the detections by their repetition on other plates.
5. `screen_plates.py` removes the labels in areas with wrong positions.
6. `train.py` trains the network with three seeds and the simple model.
7. `make_review_sheet.py` makes the sheet for the reading by eye, and `cut_asteroids.py` cuts out the known asteroids.
8. `test.py <name>` runs the test fields one time and writes `results/test_<name>.json`.
9. `audit_test.py <name>` and `check_faint_stars.py` check the result after the run.

Second round:

1. `select_plates.py`, `fetch_gaia.py`, `cut_patches.py`, `label_detections.py <fields>`, and `screen_plates.py <fields>` prepare the new fields.
2. `train.py second` trains the second model. `train_remaining_seeds.py` does the same for single seeds on a Mac.
3. `test_round_two.py` runs the new test fields one time with both models.
4. `compare_limits.py` shows how many flaws pass at other limits.

Third round:

1. `set_limits.py` fixes the pass limits on the development field.
2. `find_asteroids.py` finds known asteroids on unused plates and cuts them out. It uses the services of SkyBoT and Gaia.
3. `test_asteroids.py` runs the asteroid test one time.

Python packages: `numpy`, `scipy`, `astropy`, `astropy-healpix`, `torch`, `scikit-learn`, `joblib`, and `pillow`.

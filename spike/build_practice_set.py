"""Build small files for the comparison of variants: cutouts, reference images, and labels of each field.

The reference image of a detection is the median of the nearest detections of similar brightness on the same plate.
usage: python3 build_practice_set.py [field names]
"""
import json
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

from audit_test import isolated
from data_set import DATA, FLAW, STAR, fields, load_plate, star_weights
from label_detections import vectors

COUNT, RANGE, APART, STEP = 24, 0.5, 40, 0.25  # neighbors, magnitudes, pixels, magnitudes
LIMIT, DRAWS = 8000, 3000
PRACTICE = ("development", "test_cen", "test_pole", "test_dense", "test_sparse")


def references(patches, x, y, brightness, take):
    """Return the median image of the neighbors for each chosen detection."""
    spots, brightness = np.column_stack([x, y]), np.nan_to_num(brightness, nan=99)
    out, step = np.zeros((len(take), 32, 32), "int8"), np.floor(brightness[take] / STEP)
    for s in np.unique(step):
        middle, wanted = (s + 0.5) * STEP, np.flatnonzero(step == s)
        pool = np.flatnonzero(np.abs(brightness - middle) <= RANGE)
        k = min(COUNT + 8, len(pool))
        if k < 9:
            continue  # the reference stays empty for the few brightest detections
        distance, which = cKDTree(spots[pool]).query(spots[take[wanted]], k=k)
        for i, d, w in zip(wanted, distance, which):
            out[i] = np.median(patches[pool[w[d > APART][:COUNT]]], axis=0)
    return out


def build(name, random):
    sky, rows = None, []
    if name in PRACTICE:
        gaia = np.load(DATA / f"gaia_{name}.npz")
        sky = cKDTree(vectors(gaia["ra"], gaia["dec"]))
    for plate in fields()[name]["images"]:
        p = load_plate(plate)
        d, index = np.load(DATA / "detections" / f"{plate}.npz"), np.load(DATA / "patches" / f"{plate}_index.npy")
        weight, usable = star_weights(p)
        if not usable.any():
            continue
        count = len(p["label"])
        train, measure = np.zeros(count, bool), np.zeros(count)
        flaw = np.flatnonzero(usable)
        flaw = random.choice(flaw, min(len(flaw), LIMIT), replace=False)
        train[flaw] = True
        train[random.choice(count, min(len(flaw), int((weight > 0).sum())), replace=False, p=weight / weight.sum())] = True
        if sky is not None:
            few = {**p, "label": np.where(isolated(p, sky), p["label"], -1)}
            weight, usable = star_weights(few)
            if usable.any():
                # the drawn stars have the brightness of the flaws, and their weights add up to the number of flaws
                measure += np.bincount(random.choice(count, DRAWS, p=weight / weight.sum()), minlength=count) * usable.sum() / DRAWS
                measure[usable] = 1
        take = np.flatnonzero(train | (measure > 0))
        rows.append({"image": p["patches"][take], "reference": references(p["patches"], d["x_source"][index], d["y_source"][index], p["brightness"], take), "label": p["label"][take],
                     "features": p["features"][take], "score": p["score"][take], "train": train[take], "measure": measure[take], "plate": np.full(len(take), int(plate))})
    return {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}


if __name__ == "__main__":
    (DATA / "practice").mkdir(exist_ok=True)
    for number, name in enumerate(fields()):
        target, start = DATA / "practice" / f"{name}.npz", time.time()
        if target.exists() or (sys.argv[1:] and name not in sys.argv[1:]):
            continue
        out = build(name, np.random.default_rng(number))
        np.savez_compressed(target, **out)
        print(name, json.dumps({"rows": len(out["label"]), "train": int(out["train"].sum()), "flaws measured": int(((out["measure"] > 0) & (out["label"] == FLAW)).sum()),
                                "stars measured": int(((out["measure"] > 0) & (out["label"] == STAR)).sum()), "empty references": int((out["reference"] == 0).all((1, 2)).sum())}), round(time.time() - start), "s", flush=True)

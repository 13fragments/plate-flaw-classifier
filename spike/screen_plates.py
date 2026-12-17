"""Remove the labels in areas of a plate where the positions are wrong.

The check divides each plate into areas of 1.5 degrees. In each area, at least 80% of the Gaia stars of magnitude 8.5 to 10.5
must have a detection within 12 arcseconds. The check uses no model score.
"""
import json
import sys

import numpy as np
from scipy.spatial import cKDTree

from label_detections import DATA, FLAW, MATCH, OPEN, STAR, chord, plane, vectors

CELL, LIMIT, FEWEST = 1.5, 0.8, 6

if __name__ == "__main__":
    fields, out = json.loads((DATA / "fields.json").read_text()), {}
    for name, field in fields.items():
        if sys.argv[1:] and name not in sys.argv[1:]:
            continue
        center = (field["center"][0] * 15 + 0.4, field["center"][1])
        gaia = np.load(DATA / f"gaia_{name}.npz")
        use = (gaia["g"] > 8.5) & (gaia["g"] < 10.5)
        star = vectors(gaia["ra"][use], gaia["dec"][use])
        place = np.floor(plane(star, center) / CELL).astype(int) + 50
        for plate in field["images"]:
            file = DATA / "detections" / f"{plate}_label.npz"
            d, r = np.load(DATA / "detections" / f"{plate}.npz"), dict(np.load(file))
            first = r.setdefault("label_before_screen", r["label"].copy())
            here = vectors(d["ra"], d["dec"])
            found = cKDTree(here).query(star, distance_upper_bound=chord(MATCH))[0] < chord(MATCH)
            count, hit = np.zeros((100, 100)), np.zeros((100, 100))
            np.add.at(count, tuple(place.T), 1)
            np.add.at(hit, tuple(place[found].T), 1)
            good = (count >= FEWEST) & (hit >= LIMIT * count)
            inside = good[tuple(np.clip(np.floor(plane(here, center) / CELL).astype(int) + 50, 0, 99).T)]
            r["label"] = np.where(inside, first, OPEN)
            np.savez_compressed(file, **r)
            score = d["model_prediction"] >= 0.9
            row = {k: int((x == v).sum()) for k, x, v in (("stars_before", first, STAR), ("flaws_before", first, FLAW), ("stars", r["label"], STAR), ("flaws", r["label"], FLAW))}
            row["filter_passes"] = [round(float(score[x == FLAW].mean()), 2) if (x == FLAW).any() else None for x in (first, r["label"])]
            out[plate] = {"field": name, **row}
            print(name, plate, *(f"{k} {v}" for k, v in row.items()), flush=True)
    record = DATA / "screen.json"
    record.write_text(json.dumps((json.loads(record.read_text()) if record.exists() else {}) | out, indent=1))

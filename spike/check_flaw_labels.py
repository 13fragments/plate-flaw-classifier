"""Measure how many passed flaws are real stars with a wrong position. Compare the star distances of passed and rejected flaws, and look for a constant shift on each plate."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from audit_test import isolated
from data_set import DATA, fields, load_plate, star_weights
from label_detections import chord, vectors

NAMES, WIDE = ("development", "test_cen", "test_dense", "test_sparse"), 90.0

if __name__ == "__main__":
    limit = json.loads((Path(__file__).parent / "results" / "limits.json").read_text())["limits"]["second"]
    rings, every = {"passed": [], "rejected": [], "shifted": []}, []
    for name in NAMES:
        gaia, saved = np.load(DATA / f"gaia_{name}.npz"), np.load(DATA / "scores" / f"{name}.npz")
        tree = cKDTree(vectors(gaia["ra"], gaia["dec"]))
        for plate, station in zip(fields()[name]["images"], fields()[name]["stations"]):
            p = load_plate(plate, images=False)
            faint = np.load(DATA / "detections" / f"{plate}_label.npz")["gaia_g"]
            faint = np.nanpercentile(faint, 90) if np.isfinite(faint).any() else 13
            bright = gaia["g"] < faint
            near = cKDTree(vectors(gaia["ra"][bright], gaia["dec"][bright]))
            p["label"] = np.where(isolated(p, tree), p["label"], -1)
            usable = star_weights(p)[1]
            if not usable.any():
                continue
            good = saved[f"second_{plate}"] >= limit
            spots = vectors(p["ra"], p["dec"])
            distance = lambda v: np.degrees(2 * np.arcsin(near.query(v)[0] / 2)) * 3600
            # the share of flaws with a star at 20 to 40 arcseconds, against positions moved by 0.1 degrees
            row = {}
            for key, v in (("passed", spots[usable & good]), ("rejected", spots[usable & ~good]), ("shifted", vectors(p["ra"][usable], p["dec"][usable] + 0.1))):
                s = distance(v) if len(v) else np.empty(0)
                rings[key].append(s)
                row[key] = round(float(np.mean((s > 20) & (s < 40))), 3) if len(s) else None
            # a constant shift makes one offset more frequent than the others
            ra, dec = p["ra"][usable & good], p["dec"][usable & good]
            gra, gdec = gaia["ra"][bright], gaia["dec"][bright]
            offsets = []
            for k, hits in enumerate(near.query_ball_point(spots[usable & good], chord(WIDE))):
                offsets += [((gra[h] - ra[k]) * np.cos(np.radians(dec[k])) * 3600, (gdec[h] - dec[k]) * 3600) for h in hits]
            cells = np.histogram2d(*np.array(offsets).T, bins=np.arange(-90, 91, 12))[0] if offsets else np.zeros((1, 1))
            every.append((name, plate, station, int((usable & good).sum()), round(float(faint), 1), row, int(cells.max()), round(float(cells.mean()), 1)))
    for r in sorted(every, key=lambda r: -r[3])[:16]:
        print(*r)
    for key, s in rings.items():
        s = np.concatenate(s)
        print(key, len(s), {f"{a}-{a + 10}": round(float(np.mean((s >= a) & (s < a + 10))), 3) for a in range(0, 90, 10)})

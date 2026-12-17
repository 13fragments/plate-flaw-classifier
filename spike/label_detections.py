"""Label the detections of the image plates by their repetition on other plates of the same field."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

DATA = Path(__file__).parent / "data"
MATCH, NEAR = 12.0, 20.0  # arcseconds
EDGE = 300  # pixels, as in the nova search
STAR, FLAW, OPEN = 1, 0, -1


def vectors(ra, dec):
    ra, dec = np.radians(ra), np.radians(dec)
    return np.column_stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])


def plane(v, center):
    """Project on the tangent plane at the center of the field, in degrees."""
    ra, dec = np.radians(center)
    axis = np.array([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])
    east = np.array([-np.sin(ra), np.cos(ra), 0])
    north = np.cross(axis, east)
    return np.degrees(np.column_stack([v @ east, v @ north]) / (v @ axis)[:, None])


def chord(arcseconds):
    return 2 * np.sin(np.radians(arcseconds / 3600) / 2)


def label_field(name, field, shift=0.0):
    """Return the labels of each image plate. A shift in declination gives the rate of matches by chance."""
    center = (field["center"][0] * 15 + 0.4, field["center"][1])
    plates = {p: np.load(DATA / "detections" / f"{p}.npz") for p in field["images"] + field["reference"]}
    points = {p: vectors(d["ra"], d["dec"]) for p, d in plates.items()}
    trees = {p: cKDTree(v) for p, v in points.items()}
    boxes = {p: np.percentile(plane(v, center), (0.2, 99.8), axis=0) for p, v in points.items()}
    gaia = np.load(DATA / f"gaia_{name}.npz")
    sky = cKDTree(vectors(gaia["ra"], gaia["dec"]))
    out = {}
    for p in field["images"]:
        d = plates[p]
        here = vectors(d["ra"], d["dec"] + shift)
        flat = plane(here, center)
        cover, match, near = (np.zeros(len(here), int) for _ in range(3))
        for q in plates:
            if q == p:
                continue
            inside = np.all((flat > boxes[q][0]) & (flat < boxes[q][1]), axis=1)
            distance = trees[q].query(here, distance_upper_bound=chord(NEAR))[0]
            cover += inside
            match += inside & (distance < chord(MATCH))
            near += inside & (distance < chord(NEAR))
        star, which = sky.query(here, distance_upper_bound=chord(NEAR))
        label = np.full(len(here), OPEN)
        usable = (cover >= 10) & (d["dist_edge"] >= EDGE)
        label[usable & (star < chord(MATCH)) & (match >= 0.3 * cover)] = STAR
        label[usable & (star >= chord(NEAR)) & (near == 0)] = FLAW
        magnitude = np.where(np.isfinite(star), np.append(gaia["g"], np.nan)[which], np.nan)
        out[p] = {"label": label, "cover": cover, "match": match, "near": near, "gaia_g": magnitude}
    return out


if __name__ == "__main__":
    for name, field in json.loads((DATA / "fields.json").read_text()).items():
        if sys.argv[1:] and name not in sys.argv[1:]:
            continue
        labels, offset = label_field(name, field), label_field(name, field, shift=0.1)
        for p, station in zip(field["images"], field["stations"]):
            d, r = np.load(DATA / "detections" / f"{p}.npz"), labels[p]
            np.savez_compressed(DATA / "detections" / f"{p}_label.npz", **r)
            usable = d["dist_edge"] >= EDGE
            chance = np.mean(offset[p]["label"][usable] == FLAW)
            high = d["model_prediction"] >= 0.9
            star, flaw = r["label"] == STAR, r["label"] == FLAW
            print(name, p, station, "detections", len(usable), "star", star.sum(), "flaw", flaw.sum(), "open", (usable & (r["label"] == OPEN)).sum(),
                  "| score>=0.9: star %.3f flaw %.3f (%d)" % (high[star].mean(), high[flaw].mean(), (high & flaw).sum()), "| empty sky called flaw %.2f" % chance, flush=True)

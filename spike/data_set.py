"""Load the labeled cutouts, and calculate the scores."""
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).parent / "data"
FEATURES = ["elongation", "isoarea", "flux_max", "flux_radius", "mag_auto", "background", "a_source", "b_source", "sextractor_flags", "annular_bin"]
STAR, FLAW = 1, 0


def normalize(patches):
    """Express each cutout in units of its own noise, compress it, and store it in 8 bits."""
    p = patches.reshape(len(patches), -1).astype("float32")
    middle = np.median(p, axis=1, keepdims=True)
    noise = 1.4826 * np.median(np.abs(p - middle), axis=1, keepdims=True)
    noise = np.maximum(noise, np.percentile(noise, 5))
    return np.clip(np.arcsinh((p - middle) / noise) * 16, -127, 127).astype("int8").reshape(patches.shape)


def load_plate(plate, images=True):
    index = np.load(DATA / "patches" / f"{plate}_index.npy")
    d, r = np.load(DATA / "detections" / f"{plate}.npz"), np.load(DATA / "detections" / f"{plate}_label.npz")
    out = {"plate": plate, "label": r["label"][index], "score": d["model_prediction"][index], "brightness": d["mag_auto"][index], "ra": d["ra"][index], "dec": d["dec"][index],
           "features": np.column_stack([d[k][index] for k in FEATURES])}
    if images:
        patches = np.load(DATA / "patches" / f"{plate}.npy", mmap_mode="r")
        out["patches"] = np.concatenate([normalize(patches[i:i + 20000]) for i in range(0, len(patches), 20000)])
    return out


def fields():
    return json.loads((DATA / "fields.json").read_text())


def star_weights(plate):
    """Weight the stars to the brightness distribution of the flaws. Return the weights and the flaws that have stars of equal brightness."""
    step = np.floor(np.nan_to_num(plate["brightness"], nan=99) / 0.5).astype(int)
    weight, usable = np.zeros(len(step)), np.zeros(len(step), bool)
    for b in np.unique(step):
        star, flaw = (step == b) & (plate["label"] == STAR), (step == b) & (plate["label"] == FLAW)
        if star.sum() >= 20 and flaw.any():
            weight[star], usable[flaw] = flaw.sum() / star.sum(), True
    return weight, usable


def compare(plates, scores):
    """Share of flaws that pass when the model keeps as many weighted stars as the APPLAUSE filter at a score of 0.9."""
    parts = [star_weights(p) for p in plates]
    weight, usable = (np.concatenate(x) for x in zip(*parts))
    filter_pass = np.concatenate([p["score"] for p in plates]) >= 0.9
    s = np.concatenate(scores)
    keep = np.average(filter_pass, weights=weight)
    order = np.argsort(-s)
    threshold = s[order][np.searchsorted(np.cumsum(weight[order]) / weight.sum(), keep)]
    ours = s >= threshold
    which = np.concatenate([np.full(len(p["label"]), i) for i, p in enumerate(plates)])
    each = [[int((x & usable & (which == i)).sum()) for x in (filter_pass, ours)] for i in range(len(plates))]
    total = np.sum(each, axis=0)
    draws = np.random.default_rng(0).integers(0, len(plates), (2000, len(plates)))
    ratios = [np.array(each)[d].sum(0)[1] / max(np.array(each)[d].sum(0)[0], 1) for d in draws]
    return {"stars_kept": float(keep), "stars_kept_unweighted": float(filter_pass[weight > 0].mean()), "flaws": int(usable.sum()), "flaws_left_out": int(sum((p["label"] == FLAW).sum() for p in plates) - usable.sum()),
            "filter_flaws_passed": int(total[0]), "model_flaws_passed": int(total[1]), "ratio": float(total[1] / total[0]), "interval_by_plate": [float(x) for x in np.percentile(ratios, (2.5, 97.5))],
            "threshold": float(threshold), "per_plate": {p["plate"]: e for p, e in zip(plates, each)}}

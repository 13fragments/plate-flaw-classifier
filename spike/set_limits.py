"""Fix the pass limits on the development field, at 90% of the stars kept, and count the flaws that pass on the two new test fields."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from audit_test import isolated
from data_set import DATA, fields, load_plate, star_weights
from label_detections import vectors

KEEP = 0.9


def load_field(name):
    gaia, saved = np.load(DATA / f"gaia_{name}.npz"), np.load(DATA / "scores" / f"{name}.npz")
    tree, plates = cKDTree(vectors(gaia["ra"], gaia["dec"])), [load_plate(p, images=False) for p in fields()[name]["images"]]
    for p in plates:
        p["label"] = np.where(isolated(p, tree), p["label"], -1)
    weight, usable = (np.concatenate(x) for x in zip(*(star_weights(p) for p in plates)))
    return weight, usable, {"filter": np.concatenate([p["score"] for p in plates])} | {m: np.concatenate([saved[f"{m}_{p['plate']}"] for p in plates]) for m in ("first", "second")}


if __name__ == "__main__":
    weight, _, scores = load_field("development")
    limits = {"filter_usual": 0.9}
    for m, s in scores.items():
        order = np.argsort(-s)
        limits[m] = float(s[order][np.searchsorted(np.cumsum(weight[order]) / weight.sum(), KEEP)])
    out = {"limits": limits, "fields": {}}
    for name in ("test_dense", "test_sparse"):
        weight, usable, scores = load_field(name)
        scores["filter_usual"] = scores["filter"]
        out["fields"][name] = {m: {"stars_kept": round(float(np.average(scores[m] >= v, weights=weight)), 3), "flaws_passed": int((usable & (scores[m] >= v)).sum())} for m, v in limits.items()} | {"flaws": int(usable.sum())}
    print(json.dumps(out, indent=1))
    (Path(__file__).parent / "results" / "limits.json").write_text(json.dumps(out, indent=1))

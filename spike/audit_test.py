"""Check the test result after the run. A flaw has no star within 20 arcseconds by definition, so a network can learn "has a neighbor" instead of "is a star".

This script compares the flaws with stars that are as isolated as the flaws. It also divides the blind reading by label.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
from scipy.spatial import cKDTree

from data_set import DATA, FLAW, STAR, compare, fields, load_plate
from label_detections import chord, vectors
from train import network, predict

APART = 20


def isolated(p, tree):
    """Find the cutouts with no other detection on the plate and no second Gaia star within 20 arcseconds."""
    d = np.load(DATA / "detections" / f"{p['plate']}.npz")
    every, here = cKDTree(vectors(d["ra"], d["dec"])), vectors(p["ra"], p["dec"])
    same = np.array([len(x) for x in every.query_ball_point(here, chord(APART))]) == 1
    return same & (np.array([len(x) for x in tree.query_ball_point(here, chord(APART))]) <= 1)


if __name__ == "__main__":
    folder = DATA / "models" / sys.argv[1]
    simple, models = joblib.load(folder / "simple.joblib"), []
    for seed in range(3):
        models.append(network().to(memory_format=torch.channels_last))
        models[-1].load_state_dict(torch.load(folder / f"network_{seed}.pt"))
    key = json.loads((DATA / "review_key.json").read_text())
    reading = json.loads((Path(__file__).parent / "results" / "review_by_eye.json").read_text())["reading"].replace(" ", "")
    out, passed = {}, {}
    for name in ("test_cen", "test_pole"):
        gaia = np.load(DATA / f"gaia_{name}.npz")
        tree = cKDTree(vectors(gaia["ra"], gaia["dec"]))
        plates, scores, lonely = [], {"simple": [], "network_0": [], "network_1": [], "network_2": []}, []
        for plate in fields()[name]["images"]:
            p = load_plate(plate)
            scores["simple"].append(simple.decision_function(p["features"]))
            for i, m in enumerate(models):
                scores[f"network_{i}"].append(predict(m, p.get("patches")))
            del p["patches"]
            lonely.append(isolated(p, tree))
            plates.append(p)
        share = {k: round(float(np.concatenate([a[p["label"] == v] for a, p in zip(lonely, plates)]).mean()), 3) for k, v in (("star", STAR), ("flaw", FLAW))}
        full = {k: compare(plates, v) for k, v in scores.items()}
        for p, *s in zip(plates, *scores.values()):
            passed[p["plate"]] = {"filter": p["score"] >= 0.9, **{k: x >= full[k]["threshold"] for k, x in zip(scores, s)}}
        few = [{**p, "label": np.where(a, p["label"], -1)} for p, a in zip(plates, lonely)]
        out[name] = {"isolated_share": share, "all": {k: v["ratio"] for k, v in full.items()}, "isolated": {k: compare(few, v) for k, v in scores.items()}}
        print(name, "isolated share", share, flush=True)
        for k, v in out[name]["isolated"].items():
            print("  ", k, "all %.3f" % full[k]["ratio"], "isolated only %.3f" % v["ratio"], "interval %.2f to %.2f" % tuple(v["interval_by_plate"]), "filter", v["filter_flaws_passed"], "model", v["model_flaws_passed"], flush=True)
        print("   per plate (filter, network_0)", full["network_0"]["per_plate"], flush=True)
    for label in (1, 0):
        for c in "SFU":
            chosen = [(p, k) for (p, k, v), r in zip(key, reading) if v == label and r == c]
            row = {"count": len(chosen), **{m: int(sum(passed[p][m][k] for p, k in chosen)) for m in ("filter", *scores)}}
            out[f"label_{label}_reading_{c}"] = row
            print("label", "star" if label else "flaw", "reading", c, row, flush=True)
    (Path(__file__).parent / "results" / f"audit_{sys.argv[1]}.json").write_text(json.dumps(out, indent=1))

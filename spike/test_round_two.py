"""Run the two new test fields one time, with the models of both rounds. A model is the mean score of its three seeds."""
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from audit_test import isolated
from data_set import DATA, compare, fields, load_plate, normalize
from label_detections import vectors
from train import network, predict

CEN = (224.59113, -31.66864)
FOUR = {"41888": "7 July 1969", "41984": "15 July 1969", "45986": "31 July 1969", "45987": "1 August 1969"}
ROUNDS = ("first", "second")


def load_models(name):
    models = []
    for seed in range(3):
        models.append(network().to(memory_format=torch.channels_last))
        models[-1].load_state_dict(torch.load(DATA / "models" / name / f"network_{seed}.pt"))
    return models


def score_field(name, models):
    """Return the plates with labels for isolated detections only, and the scores of each model."""
    gaia = np.load(DATA / f"gaia_{name}.npz")
    tree = cKDTree(vectors(gaia["ra"], gaia["dec"]))
    plates, scores = [], {r: [] for r in ROUNDS} | {f"second_seed_{i}": [] for i in range(3)}
    for plate in fields()[name]["images"]:
        p = load_plate(plate)
        cuts = p.pop("patches")
        single = {r: np.array([predict(m, cuts) for m in models[r]]) for r in ROUNDS}
        for r in ROUNDS:
            scores[r].append(single[r].mean(0))
        for i in range(3):
            scores[f"second_seed_{i}"].append(single["second"][i])
        p["label"] = np.where(isolated(p, tree), p["label"], -1)
        plates.append(p)
    (DATA / "scores").mkdir(exist_ok=True)
    np.savez_compressed(DATA / "scores" / f"{name}.npz", **{f"{k}_{p['plate']}": x for k, v in scores.items() for p, x in zip(plates, v)})
    return plates, scores


def describe(name, plates, scores):
    """Compare each model with the filter: all plates, and the plates from Argentina alone."""
    station = dict(zip(fields()[name]["images"], fields()[name]["stations"]))
    out = {}
    for k, v in scores.items():
        r = compare(plates, v)
        for title, group in (("argentina", (205,)), ("others", (203, 204))):
            counts = [r["per_plate"][p] for p in r["per_plate"] if station[p] in group]
            passed = [sum(c[j] for c in counts) for j in (0, 1)]
            r[title] = {"plates": len(counts), "filter": passed[0], "model": passed[1], "ratio": round(passed[1] / max(passed[0], 1), 3)}
        out[k] = r
        print(name, k, "ratio %.3f" % r["ratio"], "interval %.2f to %.2f" % tuple(r["interval_by_plate"]), "flaws", r["flaws"], "filter", r["filter_flaws_passed"], "model", r["model_flaws_passed"],
              "stars kept %.3f" % r["stars_kept"], "| Argentina", r["argentina"], "| others", r["others"], flush=True)
    return out


if __name__ == "__main__":
    models, out = {r: load_models(r) for r in ROUNDS}, {}
    for name in ("test_dense", "test_sparse"):
        out[name] = describe(name, *score_field(name, models))
    # The four Cen X-4 detections, with the pass limit of their field
    plates, scores = score_field("test_cen", models)
    out["test_cen"], out["cen_x4"] = describe("test_cen", plates, scores), {}
    for i, p in enumerate(plates):
        if p["plate"] in FOUR:
            k = int(np.argmin(np.hypot((p["ra"] - CEN[0]) * np.cos(np.radians(CEN[1])), p["dec"] - CEN[1])))
            out["cen_x4"][p["plate"]] = {"date": FOUR[p["plate"]], "filter": float(p["score"][k]), **{r: round(float(scores[r][i][k] - out["test_cen"][r]["threshold"]), 2) for r in scores}}
            print("Cen X-4, score above the limit", out["cen_x4"][p["plate"]], flush=True)
    # The known asteroids, with the pass limit of the development field
    plates, scores = score_field("development", models)
    out["development"] = describe("development", plates, scores)
    rows, cuts = json.loads((DATA / "asteroid_rows.json").read_text()), normalize(np.load(DATA / "asteroid_patches.npy"))
    margin = {r: np.mean([predict(m, cuts) for m in models[r]], axis=0) - out["development"][r]["threshold"] for r in ROUNDS}
    out["asteroids"] = {"count": len(rows), "filter": sum(r["model_prediction"] >= 0.9 for r in rows), **{r: int((v >= 0).sum()) for r, v in margin.items()}}
    out["asteroids"]["each"] = [{"asteroid": r["asteroid"], "V": r["V"], "filter": r["model_prediction"], **{k: round(float(v[i]), 2) for k, v in margin.items()}} for i, r in enumerate(rows)]
    print("asteroids", {k: v for k, v in out["asteroids"].items() if k != "each"}, flush=True)
    (Path(__file__).parent / "results" / "test_round_two.json").write_text(json.dumps(out, indent=1))

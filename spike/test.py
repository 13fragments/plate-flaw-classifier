"""Run the test fields one time: the network with three seeds, the simple model, and the APPLAUSE filter."""
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import torch

from data_set import DATA, FEATURES, compare, fields, load_plate, normalize
from train import network, predict

CEN = (224.59113, -31.66864)
FOUR = {"41888": "7 July 1969", "41984": "15 July 1969", "45986": "31 July 1969", "45987": "1 August 1969"}

if __name__ == "__main__":
    folder = DATA / "models" / sys.argv[1]
    simple, models = joblib.load(folder / "simple.joblib"), []
    for seed in range(3):
        models.append(network().to(memory_format=torch.channels_last))
        models[-1].load_state_dict(torch.load(folder / f"network_{seed}.pt"))
    passed = {}
    out = {"models": sys.argv[1], "parameters": sum(p.numel() for p in models[0].parameters())}
    for name in ("test_cen", "test_pole"):
        plates = [load_plate(p) for p in fields()[name]["images"]]
        scores = {"simple": [simple.decision_function(p["features"]) for p in plates]}
        for seed, model in enumerate(models):
            scores[f"network_{seed}"] = [predict(model, p["patches"]) for p in plates]
        out[name] = {k: compare(plates, v) for k, v in scores.items()}
        for k, v in out[name].items():
            print(name, k, "ratio %.3f" % v["ratio"], "interval %.2f to %.2f" % tuple(v["interval_by_plate"]), "filter", v["filter_flaws_passed"], "model", v["model_flaws_passed"], "stars kept %.3f" % v["stars_kept"], flush=True)
        for i, p in enumerate(plates):
            passed[p["plate"]] = {"filter": p["score"] >= 0.9, **{k: v[i] >= out[name][k]["threshold"] for k, v in scores.items()}}
        # The same comparison without the plates where the filter loses more than 30% of the stars, which makes it an easy opponent.
        fair = [i for i, p in enumerate(plates) if (p["label"] == 1).any() and np.mean(p["score"][p["label"] == 1] >= 0.9) >= 0.7]
        out[name + "_fair_plates"] = {"plates": [plates[i]["plate"] for i in fair], **{k: compare([plates[i] for i in fair], [v[i] for i in fair]) for k, v in scores.items()}}
        print(name, "without plates where the filter fails:", len(fair), "plates", {k: round(v["ratio"], 3) for k, v in out[name + "_fair_plates"].items() if k != "plates"}, flush=True)
        if name == "test_cen":
            out["cen_x4"] = {}
            for i, p in enumerate(plates):
                if p["plate"] in FOUR:
                    near = np.hypot((p["ra"] - CEN[0]) * np.cos(np.radians(CEN[1])), p["dec"] - CEN[1]) * 3600
                    k = int(np.argmin(near))
                    out["cen_x4"][p["plate"]] = {"date": FOUR[p["plate"]], "distance": float(near[k]), "filter": float(p["score"][k]), "label": int(p["label"][k]),
                                                **{m: {"score": float(s[i][k]), "pass": bool(s[i][k] >= out[name][m]["threshold"])} for m, s in scores.items()}}
                    print(p["plate"], out["cen_x4"][p["plate"]], flush=True)
    # Checks that do not use the automatic labels. The pass limit for the asteroids comes from the development field.
    development = json.loads((folder / "development.json").read_text())
    rows, cuts = json.loads((DATA / "asteroid_rows.json").read_text()), normalize(np.load(DATA / "asteroid_patches.npy"))
    scores = {"simple": simple.decision_function(np.array([[r[k] for k in FEATURES] for r in rows]))} | {f"network_{i}": predict(m, cuts) for i, m in enumerate(models)}
    out["asteroids"] = {"count": len(rows), "filter": sum(r["model_prediction"] >= 0.9 for r in rows), **{k: int((v >= development[k]["threshold"]).sum()) for k, v in scores.items()}}
    out["asteroids"]["each"] = [{"asteroid": r["asteroid"], "V": r["V"], "filter": r["model_prediction"], **{k: float(v[i] - development[k]["threshold"]) for k, v in scores.items()}} for i, r in enumerate(rows)]
    print("asteroids", {k: v for k, v in out["asteroids"].items() if k != "each"}, flush=True)
    key = json.loads((DATA / "review_key.json").read_text())
    reading = json.loads((Path(__file__).parent / "results" / "review_by_eye.json").read_text())["reading"].replace(" ", "")
    out["review"] = {c: {"count": reading.count(c), **{m: sum(bool(v[k]) for (p, k, _), r in zip(key, reading) if r == c for v in [passed[p][m]]) for m in passed[key[0][0]]}} for c in "SFU"}
    print("review by eye, number that pass", out["review"], flush=True)
    torch.set_num_threads(1)
    sample = np.load(DATA / "patches" / f"{plates[0]['plate']}.npy", mmap_mode="r")[:8192]
    start = time.time()
    predict(models[0], normalize(sample))
    out["detections_per_second_one_core"] = round(len(sample) / (time.time() - start))
    print("detections per second on one core", out["detections_per_second_one_core"])
    results = Path(__file__).parent / "results"
    results.mkdir(exist_ok=True)
    (results / f"test_{sys.argv[1]}.json").write_text(json.dumps(out, indent=1))

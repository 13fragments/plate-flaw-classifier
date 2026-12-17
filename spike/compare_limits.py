"""Describe the trade between lost stars and passed flaws after the round-two test. This does not change the decision."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from audit_test import isolated
from data_set import DATA, fields, load_plate, star_weights
from label_detections import vectors
from test_round_two import CEN, FOUR

if __name__ == "__main__":
    out = {}
    for name in ("test_dense", "test_sparse", "test_cen"):
        gaia, saved = np.load(DATA / f"gaia_{name}.npz"), np.load(DATA / "scores" / f"{name}.npz")
        tree, plates = cKDTree(vectors(gaia["ra"], gaia["dec"])), [load_plate(p, images=False) for p in fields()[name]["images"]]
        for p in plates:
            p["label"] = np.where(isolated(p, tree), p["label"], -1)
        weight, usable = (np.concatenate(x) for x in zip(*(star_weights(p) for p in plates)))
        scores = {"filter": np.concatenate([p["score"] for p in plates])} | {m: np.concatenate([saved[f"{m}_{p['plate']}"] for p in plates]) for m in ("first", "second")}
        out[name] = {"flaws": int(usable.sum())}
        for m, s in scores.items():
            order = np.argsort(-s)
            kept = np.cumsum(weight[order]) / weight.sum()
            out[name][m] = {str(share): int((usable & (s >= s[order][np.searchsorted(kept, share)])).sum()) for share in (0.8, 0.9, 0.95)}
            print(name, m, "flaws that pass when 80%, 90%, 95% of the stars stay:", list(out[name][m].values()), "of", int(usable.sum()), flush=True)
        if name == "test_cen":
            spot = {p["plate"]: int(np.argmin(np.hypot((p["ra"] - CEN[0]) * np.cos(np.radians(CEN[1])), p["dec"] - CEN[1]))) for p in plates if p["plate"] in FOUR}
            for m, s in scores.items():
                place = {p["plate"]: (p["score"] if m == "filter" else saved[f"{m}_{p['plate']}"])[spot[p["plate"]]] for p in plates if p["plate"] in FOUR}
                limit = min(place.values())
                out["cen_x4_all_kept_" + m] = {"stars_kept": float(np.average(s >= limit, weights=weight)), "flaws_passed": int((usable & (s >= limit)).sum()),
                                               "share_of_stars_with_lower_score": {k: round(float(np.average(s < v, weights=weight)), 3) for k, v in place.items()}}
                print("all four Cen X-4 detections kept,", m, out["cen_x4_all_kept_" + m], flush=True)
            bright = {p["plate"]: round(float(p["brightness"][spot[p["plate"]]]), 2) for p in plates if p["plate"] in FOUR}
            print("brightness", bright)
    (Path(__file__).parent / "results" / "compare_limits.json").write_text(json.dumps(out, indent=1))

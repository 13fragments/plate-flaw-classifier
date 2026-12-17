"""Run the asteroid test one time, with the pass limits from set_limits.py."""
import json
from pathlib import Path

import numpy as np

from data_set import DATA, normalize
from test_round_two import ROUNDS, load_models
from train import predict

if __name__ == "__main__":
    results = Path(__file__).parent / "results"
    limits = json.loads((results / "limits.json").read_text())["limits"]
    plates = json.loads((DATA / "asteroids_round_three.json").read_text())["plates"]
    rows, cuts = [r for p in plates for r in p["found"]], normalize(np.load(DATA / "asteroids_round_three.npy"))
    assert len(rows) == len(cuts) >= 150, len(rows)
    scores = {r: np.mean([predict(m, cuts) for m in load_models(r)], axis=0) for r in ROUNDS}
    old = np.array([r["filter"] for r in rows])
    kept = {"filter_usual": old >= limits["filter_usual"], "filter_90": old >= limits["filter"], **{r: scores[r] >= limits[r] for r in ROUNDS}}
    which = np.unique([r["plate"] for r in rows], return_inverse=True)[1]
    groups = [np.flatnonzero(which == i) for i in range(which.max() + 1)]
    random = np.random.default_rng(0)
    draws = [np.concatenate([groups[i] for i in random.integers(0, len(groups), len(groups))]) for _ in range(5000)]
    out = {"asteroids": len(rows), "plates_with_asteroids": len(groups), "known": sum(p["known"] for p in plates), "without_star": sum(p["alone"] for p in plates),
           "chance_rate": sum(p["chance"] for p in plates) / sum(p["trials"] for p in plates), "failed_plates": sum("failed" in p for p in plates), "kept": {k: int(v.sum()) for k, v in kept.items()}}
    for m in ("second", "first", "filter_90"):
        difference = kept[m].astype(float) - kept["filter_usual"]
        out[f"{m}_minus_filter"] = {"points": round(100 * difference.mean(), 1), "interval": [round(100 * float(x), 1) for x in np.percentile([difference[d].mean() for d in draws], (2.5, 97.5))],
                                    "only_model": int((kept[m] & ~kept["filter_usual"]).sum()), "only_filter": int((~kept[m] & kept["filter_usual"]).sum())}
    for title, group in [(f"station_{a}", [r["archive"] == a for r in rows]) for a in (203, 204, 205)] + [(f"V_{a}_to_{b}", [a < r["V"] <= b for r in rows]) for a, b in ((0, 12), (12, 13), (13, 14))]:
        out[title] = {"asteroids": int(np.sum(group))} | {k: int(v[np.array(group)].sum()) for k, v in kept.items()}
    print(json.dumps(out, indent=1))
    out["each"] = [{k: r[k] for k in ("asteroid", "V", "plate", "source", "filter")} | {m: round(float(scores[m][i]), 2) for m in ROUNDS} for i, r in enumerate(rows)]
    (results / "test_asteroids.json").write_text(json.dumps(out, indent=1))

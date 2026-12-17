"""Show the errors of the second model on used fields: flaws that pass, and stars that it rejects, at the fixed limit. Print where they occur."""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

from audit_test import isolated
from data_set import DATA, FEATURES, fields, load_plate, star_weights
from label_detections import vectors

SIDE, GAP, NAMES = 110, 6, ("development", "test_cen", "test_dense", "test_sparse")

if __name__ == "__main__":
    limit = json.loads((Path(__file__).parent / "results" / "limits.json").read_text())["limits"]["second"]
    random, errors, table = np.random.default_rng(1), {"passed flaws": [], "rejected flaws": [], "lost stars": []}, []
    for name in NAMES:
        gaia, saved = np.load(DATA / f"gaia_{name}.npz"), np.load(DATA / "scores" / f"{name}.npz")
        tree = cKDTree(vectors(gaia["ra"], gaia["dec"]))
        for plate in fields()[name]["images"]:
            p = load_plate(plate, images=False)
            p["label"] = np.where(isolated(p, tree), p["label"], -1)
            weight, usable = star_weights(p)
            good = saved[f"second_{plate}"] >= limit
            if not usable.any():
                continue
            table.append((name, plate, int(usable.sum()), int((usable & good).sum()), float(np.average(good, weights=weight))))
            for key, mask in (("passed flaws", usable & good), ("rejected flaws", usable & ~good)):
                errors[key] += [(plate, int(k), p["brightness"][k], p["features"][k]) for k in np.flatnonzero(mask)]
            lost = np.flatnonzero((weight > 0) & ~good)
            errors["lost stars"] += [(plate, int(k), p["brightness"][k], p["features"][k]) for k in random.choice(lost, min(len(lost), 60), replace=False, p=weight[lost] / weight[lost].sum())] if len(lost) else []
    table.sort(key=lambda x: -x[3] / x[2])
    print("plates with the largest share of passed flaws:", *(f"{n} {p}: {b} of {a}, stars kept {c:.2f}" for n, p, a, b, c in table[:8]), sep="\n  ")
    total = sum(x[3] for x in table)
    print("passed flaws", total, "of", sum(x[2] for x in table), "| the worst 5 plates hold", sum(sorted((x[3] for x in table), reverse=True)[:5]))
    for key, rows in errors.items():
        f = np.array([r[3] for r in rows])
        print(key, len(rows), {n: round(float(np.median(f[:, i])), 2) for i, n in enumerate(FEATURES)})
    for key in ("passed flaws", "lost stars"):
        chosen = [errors[key][i] for i in random.choice(len(errors[key]), 70, replace=False)]
        sheet = Image.new("L", (14 * (SIDE + GAP), 5 * (SIDE + GAP + 12)), 255)
        draw = ImageDraw.Draw(sheet)
        for i, (plate, k, brightness, _) in enumerate(chosen):
            cut = np.load(DATA / "patches" / f"{plate}.npy", mmap_mode="r")[k].astype("float32")
            low, high = np.percentile(cut, (0.5, 99.5))
            x, y = i % 14 * (SIDE + GAP), i // 14 * (SIDE + GAP + 12)
            sheet.paste(Image.fromarray(np.uint8(np.clip((cut - low) / max(high - low, 1), 0, 1) * 255)).resize((SIDE, SIDE), Image.NEAREST), (x, y + 12))
            draw.text((x + 2, y), f"{plate} {brightness:.1f}", fill=0)
        sheet.save(DATA / f"errors_{key.replace(' ', '_')}.png")

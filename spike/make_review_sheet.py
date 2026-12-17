"""Make a sheet of 100 test cutouts without labels: 50 stars and 50 flaws of equal brightness, in random order. The key goes to a separate file."""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from data_set import DATA, fields, load_plate, star_weights

SIDE, GAP = 150, 8

if __name__ == "__main__":
    random, picks = np.random.default_rng(20261216), []
    plates = [p for name in ("test_cen", "test_pole") for p in fields()[name]["images"]]
    tables = {p: star_weights(load_plate(p, images=False)) for p in plates}
    plates = [p for p in plates if tables[p][1].any()]  # one plate has no labels left after the screening
    for kind in (1, 0):
        for plate in random.choice(plates, 50):
            weight, usable = tables[str(plate)]
            chance = weight / weight.sum() if kind else usable / usable.sum()
            picks.append((str(plate), int(random.choice(len(chance), p=chance)), kind))
    random.shuffle(picks)
    sheet = Image.new("L", (10 * (SIDE + GAP), 10 * (SIDE + GAP + 14)), 255)
    draw = ImageDraw.Draw(sheet)
    for i, (plate, k, _) in enumerate(picks):
        cut = np.load(DATA / "patches" / f"{plate}.npy", mmap_mode="r")[int(k)].astype("float32")
        low, high = np.percentile(cut, (0.5, 99.5))
        tile = Image.fromarray(np.uint8(np.clip((cut - low) / max(high - low, 1), 0, 1) * 255)).resize((SIDE, SIDE), Image.NEAREST)
        x, y = i % 10 * (SIDE + GAP), i // 10 * (SIDE + GAP + 14)
        sheet.paste(tile, (x, y + 14))
        draw.text((x + 2, y + 1), str(i), fill=0)
    results = Path(__file__).parent / "results"
    results.mkdir(exist_ok=True)
    sheet.save(results / "review_sheet.png")
    (DATA / "review_key.json").write_text(json.dumps([[str(a), int(b), int(c)] for a, b, c in picks]))

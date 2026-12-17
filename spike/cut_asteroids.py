"""Cut out the known asteroids that the benchmark session found on 11 scans. Each one is a real object that appears one time."""
import json

import numpy as np

from archive import query
from cut_patches import HALF, read_scan
from data_set import DATA, FEATURES, fields

if __name__ == "__main__":
    found = json.loads((DATA / "asteroids.json").read_text())["detected"]
    ours = {p for f in fields().values() for p in f["images"]}
    rows, images = [], []
    for scan in sorted({x["scan"] for x in found}):
        address, plate = query(f"SELECT filename_scan, plate_id FROM applause_dr4.scan WHERE scan_id={int(scan)}")[0][0]
        assert plate not in ours, plate
        image = read_scan(address)
        for x in (x for x in found if x["scan"] == scan):
            source, _ = max(x["source_and_score"], key=lambda s: s[1])
            names = ["x_source", "y_source", "dist_edge", "model_prediction", *FEATURES]
            value = dict(zip(names, map(float, query(f"SELECT {', '.join('r.' + n for n in names)} FROM applause_dr4.source AS r WHERE r.source_id={int(source)}")[0][0])))
            column, row = (round(value[k]) - 1 for k in ("x_source", "y_source"))
            images.append(image[row - HALF:row + HALF, column - HALF:column + HALF].astype("int32") + 32768)
            rows.append({"asteroid": x["asteroid"], "V": x["V"], "plate": plate, **value})
            print(x["asteroid"], x["V"], plate, "edge %.0f" % value["dist_edge"], "filter %.3f" % value["model_prediction"], images[-1].shape, flush=True)
    np.save(DATA / "asteroid_patches.npy", np.array(images, "uint16"))
    (DATA / "asteroid_rows.json").write_text(json.dumps(rows, indent=1))

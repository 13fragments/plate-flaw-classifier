"""Make the reference image of each known asteroid from its neighbors on the plate. Only the rows around the neighbors are read from the scan."""
import json
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from archive import query
from build_practice_set import APART, COUNT, RANGE, STEP
from cut_patches import EDGE, HALF
from data_set import DATA, normalize
from find_asteroids import fetch


def scan_layout(scan):
    """Return the address of a scan, the position of its first value, and its width."""
    address = query(f"SELECT filename_scan FROM applause_dr4.scan WHERE scan_id={scan}")[0][0][0]
    header = fetch(address, span=(0, 57599)).decode("ascii", "replace")
    cards = [header[i:i + 80] for i in range(0, len(header), 80)]
    end = next(i for i, c in enumerate(cards) if c.strip() == "END")
    value = {n: int(re.search(rf"^{n}\s*=\s*(-?\d+)", "\n".join(cards[:end]), re.M)[1]) for n in ("BITPIX", "NAXIS1", "NAXIS2", "BZERO")}
    assert value["BITPIX"] == 16 and value["BZERO"] == 32768, value
    return address, (end * 80 // 2880 + 1) * 2880, value["NAXIS1"], value["NAXIS2"]


def reference(job):
    plate, source = job
    target = DATA / "asteroid_plates" / f"{plate}_{source}_reference.npy"
    if target.exists():
        return np.load(target)
    d = np.load(DATA / "detections" / f"{plate}.npz")
    k = int(np.flatnonzero(d["id"] == source)[0])
    x, y, brightness = d["x_source"], d["y_source"], np.nan_to_num(d["mag_auto"], nan=99)
    address, start, width, height = scan_layout(int(d["scan"]))
    column, row = np.rint(x).astype(int) - 1, np.rint(y).astype(int) - 1
    middle, distance = (np.floor(brightness[k] / STEP) + 0.5) * STEP, np.hypot(x - x[k], y - y[k])
    pool = np.flatnonzero((np.abs(brightness - middle) <= RANGE) & (distance > APART) & (d["dist_edge"] >= EDGE) & (column >= HALF) & (row >= HALF) & (column < width - HALF) & (row < height - HALF))
    near = pool[np.argsort(distance[pool])[:COUNT]]
    first, last = row[near].min() - HALF, row[near].max() + HALF
    block = np.frombuffer(fetch(address, span=(start + int(first) * width * 2, start + int(last) * width * 2 - 1)), ">i2").reshape(last - first, width)
    cuts = np.array([block[row[n] - HALF - first:row[n] + HALF - first, column[n] - HALF:column[n] + HALF].astype("int32") + 32768 for n in near]).astype("uint16")
    out = np.median(normalize(cuts), axis=0).astype("int8")
    np.save(target, out)
    print(plate, source, "neighbors", len(near), "farthest", round(float(distance[near].max())), "rows", int(last - first), flush=True)
    return out


if __name__ == "__main__":
    record = json.loads((DATA / "asteroids_round_three.json").read_text())
    jobs = [(p["plate"], r["source"]) for p in record["plates"] for r in p["found"]]
    with ThreadPoolExecutor(4) as pool:
        np.save(DATA / "asteroid_references.npy", np.array(list(pool.map(reference, jobs))))
    print("finished", len(jobs), flush=True)

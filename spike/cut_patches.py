"""Cut a small image around each detection of the image plates. Each scan stays in memory and is not saved."""
import json
import re
import time
import urllib.request
from pathlib import Path

import numpy as np

from archive import query

DATA = Path(__file__).parent / "data"
HALF, EDGE = 16, 300


def read_scan(address):
    request = urllib.request.Request(address, headers={"User-Agent": "research-client"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=300) as reply:
                body = reply.read()
            break
        except OSError:
            time.sleep(20 * (attempt + 1))
    else:
        raise RuntimeError(address)
    header = body[:57600].decode("ascii", "replace")
    end = next(i for i in range(0, len(header), 80) if header[i:i + 80].strip() == "END")
    value = {k: int(re.search(rf"^{k}\s*=\s*(-?\d+)", "\n".join(header[i:i + 80] for i in range(0, end, 80)), re.M)[1]) for k in ("BITPIX", "NAXIS1", "NAXIS2", "BZERO")}
    if value["BITPIX"] != 16 or value["BZERO"] != 32768:
        raise RuntimeError(value)
    return np.frombuffer(body, ">i2", value["NAXIS1"] * value["NAXIS2"], (end // 2880 + 1) * 2880).reshape(value["NAXIS2"], value["NAXIS1"])


if __name__ == "__main__":
    (DATA / "patches").mkdir(parents=True, exist_ok=True)
    fields = json.loads((DATA / "fields.json").read_text())
    for name, field in fields.items():
        for plate in field["images"]:
            target = DATA / "patches" / f"{plate}.npy"
            if target.exists():
                continue
            start = time.time()
            d = np.load(DATA / "detections" / f"{plate}.npz")
            address = query(f"SELECT filename_scan FROM applause_dr4.scan WHERE scan_id={int(d['scan'])}")[0][0][0]
            image = read_scan(address)
            column, row = (np.rint(d[k]).astype(int) - 1 for k in ("x_source", "y_source"))
            height, width = image.shape
            keep = np.flatnonzero((d["dist_edge"] >= EDGE) & (column >= HALF) & (row >= HALF) & (column < width - HALF) & (row < height - HALF))
            patches = np.empty((len(keep), 2 * HALF, 2 * HALF), "uint16")
            for i, k in enumerate(keep):
                patches[i] = image[row[k] - HALF:row[k] + HALF, column[k] - HALF:column[k] + HALF].astype("int32") + 32768
            np.save(DATA / "patches" / f"{plate}_index.npy", keep)
            np.save(target, patches)
            center = patches[:, HALF - 2:HALF + 2, HALF - 2:HALF + 2].mean((1, 2)) - np.median(patches.reshape(len(patches), -1), axis=1)
            print(name, plate, len(keep), "center minus background: median %.0f, share positive %.2f" % (np.median(center), np.mean(center > 0)), round(time.time() - start), "s", flush=True)

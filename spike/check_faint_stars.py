"""Look for a faint Gaia star at the 50 "flaws" of the blind reading. The labels used Gaia only to magnitude 15.5, so a fainter star can have the label "flaw"."""
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

from data_set import DATA, load_plate

URL, MATCH = "https://gea.esac.esa.int/tap-server/tap/sync", 8 / 3600


def brightest(ra, dec):
    text = f"SELECT MIN(phot_g_mean_mag) FROM gaiadr3.gaia_source WHERE 1=CONTAINS(POINT(ra,dec),CIRCLE({ra:.6f},{dec:.6f},{MATCH:.6f}))"
    body = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": text}).encode()
    with urllib.request.urlopen(urllib.request.Request(URL, body, {"User-Agent": "research-client"}), timeout=120) as reply:
        value = re.findall(r"[\d.]+", reply.read().decode().split("\n")[1])
    return float(value[0]) if value else 99.0


if __name__ == "__main__":
    results = Path(__file__).parent / "results"
    reading = json.loads((results / "review_by_eye.json").read_text())["reading"].replace(" ", "")
    rows = []
    for (plate, k, label), c in zip(json.loads((DATA / "review_key.json").read_text()), reading):
        if label == 0:
            p = load_plate(plate, images=False)
            ra, dec = p["ra"][k], p["dec"][k]
            rows.append({"plate": plate, "reading": c, "plate_magnitude": float(p["brightness"][k]), "filter": bool(p["score"][k] >= 0.9), "here": brightest(ra, dec), "shifted": [brightest(ra, dec + s / 3600) for s in (-60, 60)]})
    for limit in (16, 17, 18):
        for c in "SFU":
            x = [r for r in rows if r["reading"] == c]
            print("G <", limit, "reading", c, "star here", sum(r["here"] < limit for r in x), "of", len(x), "| by chance %.2f" % np.mean([m < limit for r in x for m in r["shifted"]]))
    (results / "faint_stars.json").write_text(json.dumps(rows, indent=1))

"""Select the sky fields and plates, and download the detection lists."""
import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from archive import query

DATA = Path(__file__).parent / "data"
SEED = 20261216
FIELDS = {"train_a": (19, -38), "train_b": (22, -64), "train_c": (11, -25), "train_d": (8, -77), "development": (18, -64), "test_cen": (15, -38), "test_pole": (2, -38)}
# Round two: plates from Argentina for the training, and two new test fields
ROUND_TWO = {"train_e": (17, -12), "train_f": (6, -38), "train_g": (22, -38), "train_h": (13, -64), "test_dense": (13, -38), "test_sparse": (4, -25)}
# For the Cen X-4 field: its four plates, and the two further plates of the station in Argentina
FORCED = {"test_cen": ["41888", "41984", "45986", "45987"]}
COLUMNS = ["source_id", "x_source", "y_source", "elongation", "isoarea", "flux_max", "flux_radius", "mag_auto", "background", "a_source", "b_source",
           "sextractor_flags", "dist_edge", "model_prediction", "annular_bin"]
GAIA = "https://gea.esac.esa.int/tap-server/tap/sync"


def number(text):
    return float(text) if text not in ("", None) else np.nan


def fetch_lists(job):
    """Download the detections of one plate. The sky positions come from the astrometric solution of the archive."""
    plate, full = job
    target = DATA / "detections" / f"{plate}.npz"
    if target.exists():
        return plate, len(np.load(target)["ra"])
    try:
        solved = query(f"SELECT process_id, scan_id, header_wcs, scamp_sigma_mean FROM applause_dr4.solution WHERE plate_id={plate} AND solution_num=1")[0]
        solved = [r for r in solved if "TPV" in r[2]]
        if not solved:
            return plate, 0
        run, scan, header, sigma = max(solved, key=lambda r: int(r[0]))
        first = 4 * 10 ** 13 + int(run) * 10 ** 7
        rows, _ = query(f"SELECT r.{', r.'.join(COLUMNS)} FROM applause_dr4.source AS r WHERE r.source_id BETWEEN {first + 1} AND {first + 9999999}")
        if len(rows) < 2000:
            return plate, 0
        table = np.array([[number(v) for v in r[1:]] for r in rows])
        wcs = WCS(fits.Header.fromstring(header.replace("\\n", "\n"), sep="\n"))
        ra, dec = wcs.all_pix2world(table[:, 0], table[:, 1], 1)
        out = {"id": np.array([int(r[0]) for r in rows]), "ra": ra, "dec": dec, "scan": int(scan), "sigma": number(sigma)}
        if full:
            out |= {name: table[:, i] for i, name in enumerate(COLUMNS[1:])}
        np.savez_compressed(target, **out)
        return plate, len(rows)
    except Exception as failure:  # the next plate in the random order replaces a missing one
        print("failed", plate, repr(failure)[:160], flush=True)
        return plate, 0


if __name__ == "__main__":
    (DATA / "detections").mkdir(parents=True, exist_ok=True)
    exposures = []
    for archive in (203, 204, 205):
        rows, _ = query(f"SELECT plate_id, ra_icrs, dec_icrs, exptime FROM applause_dr4.exposure WHERE archive_id={archive}")
        exposures += [(archive, *r) for r in rows]
    count = Counter(e[1] for e in exposures)
    fields = defaultdict(list)
    for archive, plate, ra, dec, seconds in exposures:
        if ra and dec and count[plate] == 1 and seconds in ("3600.0", "1800.0"):
            fields[round(float(ra) / 15) % 24, round(float(dec))].append((archive, plate, seconds))
    record = DATA / "fields.json"
    chosen = json.loads(record.read_text()) if record.exists() else {}
    for name, key in (FIELDS | ROUND_TWO).items():
        if name in chosen:
            continue
        pool = sorted(fields[key])
        random.Random(f"{SEED}{name}").shuffle(pool)
        known = {p: a for a, p, _ in pool}
        forced = FORCED.get(name, [])
        south = [p for a, p, _ in pool if a == 205 and p not in forced] if name == "test_cen" else []
        rest = [p for a, p, s in pool if a != 205 and s == "3600.0" and p not in forced]
        if name in ROUND_TWO:
            south = [p for a, p, _ in pool if a == 205][:12 if name.startswith("train") else 6]
        # half of the other image plates from each of the two large stations
        wanted = 0 if name in ROUND_TWO and name.startswith("train") else 12 - len(forced) - len(south)
        images = forced + south + [p for p in rest if known[p] == 203][:(wanted + 1) // 2] + [p for p in rest if known[p] == 204][:wanted // 2]
        with ThreadPoolExecutor(2) as threads:
            images = [p for p, n in threads.map(fetch_lists, [(p, True) for p in images]) if n]
            reference = [p for p, n in threads.map(fetch_lists, [(p, False) for p in [p for p in rest if p not in images][:32]]) if n][:30]
        chosen[name] = {"center": key, "images": images, "stations": [known[p] for p in images], "reference": reference}
        print(name, key, len(images), Counter(known[p] for p in images), len(reference), flush=True)
        record.write_text(json.dumps(chosen, indent=1))

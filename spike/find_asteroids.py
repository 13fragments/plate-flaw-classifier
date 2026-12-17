"""Find known asteroids on plates that no training or test used, and cut them out. This script uses no model score.

Each asteroid is a real object that appears one time at its position. Only the rows around each asteroid are read from the scan.
"""
import json
import random
import re
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from math import asin, cos, degrees, hypot, radians, sin

import numpy as np

from archive import query
from cut_patches import EDGE, HALF
from data_set import DATA, FEATURES
from select_plates import GAIA, fetch_lists

PLATES, WANTED, MATCH, ALONE, FAINT, SEED = 240, 150, 10.0, 20.0, 14.0, 20261217
OBSERVER = {203: "074", 204: "474", 205: "839"}  # Boyden, Mount John, and La Plata near San Miguel
SKYBOT = "https://ssp.imcce.fr/webservices/skybot/api/conesearch.php"
SHIFTS = [(60, 0), (-60, 0), (0, 60), (0, -60), (90, 90), (-90, 90), (90, -90), (-90, -90)]


def fetch(address, data=None, span=None):
    headers = {"User-Agent": "research-client"} | ({"Range": f"bytes={span[0]}-{span[1]}"} if span else {})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(address, data, headers), timeout=180) as reply:
                return reply.read()
        except OSError as failure:
            error = failure
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"{address[:80]}: {error}")


def ecliptic_latitude(ra, dec):
    tilt = radians(23.44)
    return degrees(asin(sin(radians(dec)) * cos(tilt) - cos(radians(dec)) * sin(tilt) * sin(radians(ra))))


def choose_plates():
    """Return all plates with one exposure and a known time, near the ecliptic, that no earlier step used. The first 240 are the planned sample."""
    fields = json.loads((DATA / "fields.json").read_text())
    used = {p for f in fields.values() for p in f["images"] + f["reference"]} | {r["plate"] for r in json.loads((DATA / "asteroid_rows.json").read_text())}
    centers = [(f["center"][0] * 15, f["center"][1]) for n, f in fields.items() if n.startswith("train")]
    good = []
    for archive in OBSERVER:
        place, times = {}, {}
        for plate, ra, dec in query(f"SELECT plate_id, ra_icrs, dec_icrs FROM applause_dr4.solution WHERE archive_id={archive}")[0]:
            place.setdefault(plate, []).append((float(ra), float(dec)))
        for plate, jd in query(f"SELECT plate_id, jd_mid FROM applause_dr4.exposure WHERE archive_id={archive}")[0]:
            times.setdefault(plate, []).append(jd)
        for plate, where in place.items():
            (ra, dec), jd = where[0], times.get(plate, [])
            near = any(hypot(((ra - a + 180) % 360 - 180) * cos(radians(dec)), dec - d) < 10 for a, d in centers)
            if len(where) == 1 and len(jd) == 1 and jd[0] and plate not in used and not near and abs(ecliptic_latitude(ra, dec)) < 5:
                good.append((plate, archive, ra, dec, float(jd[0])))
    first = random.Random(SEED).sample(sorted(good), PLATES)
    rest = sorted(set(good) - set(first))
    random.Random(SEED).shuffle(rest)
    return first + rest


def asteroids(jd, ra, dec, observer):
    """Return the asteroids up to the faint limit: name, ra, dec, V magnitude."""
    values = {"-ep": f"{jd:.5f}", "-ra": f"{ra:.4f}", "-dec": f"{dec:.4f}", "-rd": 6.0, "-mime": "text", "-output": "object", "-loc": observer, "-filter": 120, "-objFilter": 100}
    rows = []
    for line in fetch(SKYBOT + "?" + urllib.parse.urlencode(values)).decode("utf-8", "replace").splitlines():
        part = [p.strip() for p in line.split("|")]
        if line.startswith("#") or len(part) < 7:
            continue
        h, m, s = map(float, part[2].split())
        dd, dm, ds = map(float, part[3].lstrip("+-").split())
        if float(part[5]) <= FAINT and float(part[6]) < 5:
            rows.append((part[1], 15 * (h + m / 60 + s / 3600), (-1 if part[3].startswith("-") else 1) * (dd + dm / 60 + ds / 3600), float(part[5])))
    return rows


def stars(places):
    """Return the Gaia stars around all given positions with one query."""
    near = " OR ".join(f"1=CONTAINS(POINT(ra,dec),CIRCLE({ra:.6f},{dec:.6f},0.05))" for ra, dec in places)
    text = f"SELECT ra, dec FROM gaiadr3.gaia_source WHERE ({near}) AND phot_g_mean_mag<15.5"
    body = fetch(GAIA, urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": text}).encode()).decode()
    return [tuple(map(float, line.split(","))) for line in body.split()[1:]]


def examine(job):
    """Return the known asteroids of one plate, with the nearest detection and its cutout."""
    plate, archive, ra, dec, jd = job
    out, cuts = {"plate": plate, "archive": archive, "known": 0, "alone": 0, "trials": 0, "chance": 0, "found": []}, []
    if not fetch_lists((plate, True))[1]:
        return out | {"failed": True}, cuts
    d = np.load(DATA / "detections" / f"{plate}.npz")
    known = asteroids(jd, ra, dec, OBSERVER[archive])
    out["known"] = len(known)
    address, start, sky = None, 0, stars([k[1:3] for k in known]) if known else []
    for name, a, b, v in known:
        x, y = (d["ra"] - a) * cos(radians(b)) * 3600, (d["dec"] - b) * 3600

        def look(dx, dy):
            free = all(hypot((s[0] - a) * cos(radians(b)) * 3600 - dx, (s[1] - b) * 3600 - dy) > ALONE for s in sky)
            distance = np.hypot(x - dx, y - dy)
            k = int(np.argmin(distance))
            return free, k if distance[k] < MATCH and d["dist_edge"][k] >= EDGE else None
        for shift in SHIFTS:
            free, k = look(*shift)
            out["trials"] += free
            out["chance"] += free and k is not None
        free, k = look(0, 0)
        out["alone"] += free
        if not free or k is None:
            continue
        if address is None:
            address = query(f"SELECT filename_scan FROM applause_dr4.scan WHERE scan_id={int(d['scan'])}")[0][0][0]
            header = fetch(address, span=(0, 57599)).decode("ascii", "replace")
            cards = [header[i:i + 80] for i in range(0, len(header), 80)]
            end = next(i for i, c in enumerate(cards) if c.strip() == "END")
            value = {n: int(re.search(rf"^{n}\s*=\s*(-?\d+)", "\n".join(cards[:end]), re.M)[1]) for n in ("BITPIX", "NAXIS1", "NAXIS2", "BZERO")}
            assert value["BITPIX"] == 16 and value["BZERO"] == 32768, value
            start, width = (end * 80 // 2880 + 1) * 2880, value["NAXIS1"]
        column, row = round(float(d["x_source"][k])) - 1, round(float(d["y_source"][k])) - 1
        first = start + (row - HALF) * width * 2
        rows = np.frombuffer(fetch(address, span=(first, first + 2 * HALF * width * 2 - 1)), ">i2").reshape(2 * HALF, width)
        cuts.append((rows[:, column - HALF:column + HALF].astype("int32") + 32768).astype("uint16"))
        out["found"].append({"asteroid": name, "V": v, "plate": plate, "archive": archive, "source": int(d["id"][k]), "filter": float(d["model_prediction"][k]), **{n: float(d[n][k]) for n in FEATURES}})
    return out, cuts


def examine_once(job):
    """Keep the result of each plate in a file, so that a restart does not repeat it."""
    record, image = (DATA / "asteroid_plates" / f"{job[0]}.{x}" for x in ("json", "npy"))
    if not record.exists():
        out, cuts = examine(job)
        np.save(image, np.array(cuts, "uint16").reshape(-1, 2 * HALF, 2 * HALF))
        record.write_text(json.dumps(out))
    return json.loads(record.read_text()), np.load(image)


if __name__ == "__main__":
    (DATA / "asteroid_plates").mkdir(exist_ok=True)
    plates, results, images = choose_plates(), [], []
    print("plates available", len(plates), "in the first 240", {a: sum(p[1] == a for p in plates[:PLATES]) for a in OBSERVER}, flush=True)
    for start in range(0, len(plates), 20):
        with ThreadPoolExecutor(6) as pool:
            for r, cuts in pool.map(examine_once, plates[start:start + 20]):
                results.append(r)
                images.append(cuts)
        found = sum(len(r["found"]) for r in results)
        print(len(results), "plates", "known", sum(x["known"] for x in results), "without a star nearby", sum(x["alone"] for x in results), "found", found,
              "chance %.4f" % (sum(x["chance"] for x in results) / max(sum(x["trials"] for x in results), 1)), "failed", sum("failed" in x for x in results), time.strftime("%H:%M"), flush=True)
        if len(results) >= PLATES and found >= WANTED:
            break
    np.save(DATA / "asteroids_round_three.npy", np.concatenate(images))
    (DATA / "asteroids_round_three.json").write_text(json.dumps({"available": len(plates), "plates": results}, indent=1))
    print("finished", flush=True)

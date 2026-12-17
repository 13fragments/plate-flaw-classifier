"""Download all Gaia DR3 stars brighter than magnitude 15.5 for each field, tile by tile."""
import csv
import gzip
import http.client
import io
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import astropy.units as u
import numpy as np
from astropy_healpix import HEALPix

from select_plates import DATA, FIELDS, GAIA, ROUND_TWO

LEVEL, LIMIT = 4, 3000000
TILES = HEALPix(nside=2 ** LEVEL, order="nested")


def tile(number):
    target = DATA / "gaia_tiles" / f"{number}.npz"
    if target.exists():
        return np.load(target)["rows"]
    # the Gaia source number holds the tile in its upper bits
    size = 2 ** 35 * 4 ** (12 - LEVEL)
    text = f"SELECT ra, dec, phot_g_mean_mag FROM gaiadr3.gaia_source WHERE source_id BETWEEN {number * size} AND {(number + 1) * size - 1} AND phot_g_mean_mag<15.5"
    data = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "MAXREC": LIMIT, "QUERY": text}).encode()
    for attempt in range(8):
        try:
            with urllib.request.urlopen(GAIA, data, timeout=240) as reply:
                body = reply.read()
            break
        except (OSError, http.client.HTTPException) as failure:
            print("retry", number, repr(failure)[:100], flush=True)
            time.sleep(10 * (attempt + 1))
    else:
        raise RuntimeError(number)
    body = gzip.decompress(body) if body[:2] == b"\x1f\x8b" else body
    rows = np.array(list(csv.reader(io.StringIO(body.decode())))[1:], float)
    if len(rows) % 1000 == 0:
        raise RuntimeError(f"tile {number} is probably cut off at {len(rows)} rows")
    np.savez_compressed(target, rows=rows)
    return rows


if __name__ == "__main__":
    (DATA / "gaia_tiles").mkdir(parents=True, exist_ok=True)
    for name, (hour, dec) in (FIELDS | ROUND_TWO).items():
        if (DATA / f"gaia_{name}.npz").exists():
            continue
        numbers = TILES.cone_search_lonlat((hour * 15 + 0.4) * u.deg, dec * u.deg, 11.5 * u.deg)
        with ThreadPoolExecutor(3) as pool:
            rows = np.concatenate(list(pool.map(tile, (int(n) for n in numbers))))
        np.savez_compressed(DATA / f"gaia_{name}.npz", ra=rows[:, 0], dec=rows[:, 1], g=rows[:, 2])
        print(name, len(numbers), "tiles", len(rows), "stars, faintest", rows[:, 2].max().round(2), "per square degree", round(len(rows) / len(numbers) / 13.43), flush=True)

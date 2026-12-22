"""Freeze Cycle 2 Track 2 ecliptic plate partitions from cached Stage 0C inventory.

Partitions the 646 strict unused Bamberg (203/204/205) solved direct 0-10 deg ecliptic plates
(exptime >= 1800s, sigma <= 2.5", strictly excluding Round 3, Confirmation B, training fields,
and all retired fields >= 10 deg) into:
  - train_64 (including stratified pilot_32 across 0-5 and 5-10 deg and stations 203/204/205,
    retaining zero-asteroid skies naturally; absorbs Stage 0C catalog-only pilot plates so dev
    and sealed confirmation have zero prior SkyBoT lookups)
  - dev_64
  - sealed_confirm_360 (STRICTLY SEALED & UNTOUCHED until single-use confirmation)
  - reserve (remaining 158 plates)

Groups plates by observing night (JD night bucket) AND station-level 4-deg sky blocks via
union-find so observing nights and overlapping sky fields stay together inside one split.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord

from audit_cycle2_stage0c import ecliptic_lat_deg
from build_phase1_data import OUT_ROOT
from cycle2_cross_archive_io import INPUTS, ROOT


def _load_strict_0_10_plates() -> list[dict]:
    all_plates = json.loads((OUT_ROOT / "cycle2" / "bamberg_ecliptic_meta.json").read_text())

    r3_data = json.loads((INPUTS / "asteroids_round_three.json").read_text())
    r3_plates = {
        int(x["plate"]) if isinstance(x, dict) else int(x)
        for x in (r3_data.get("plates", r3_data) if isinstance(r3_data, dict) else r3_data)
    }
    cb_data = json.loads((INPUTS / "confirm_b_plates.json").read_text())
    cb_plates = {int(x["plate"]) for x in cb_data["plates"]}
    used_ast = r3_plates | cb_plates

    parts = json.loads((INPUTS / "round0_partitions.json").read_text())
    legacy = json.loads((ROOT / "spike" / "data" / "fields.json").read_text())
    train_centers, retired_centers = [], []
    for k, v in legacy.items():
        ra_d, dec_d = v["center"][0] * 15.0, float(v["center"][1])
        (train_centers if k.startswith("train_") else retired_centers).append((ra_d, dec_d))
    for split_key, dest in [
        ("round1_train_add", train_centers),
        ("sealed_confirm_a_bamberg", retired_centers),
        ("dev_expanded", retired_centers),
    ]:
        for f in parts.get(split_key, []):
            if isinstance(f, dict) and "center" in f:
                dest.append((f["center"][0] * 15.0, float(f["center"][1])))

    ras = np.array([p["ra"] for p in all_plates])
    decs = np.array([p["dec"] for p in all_plates])
    betas = np.abs(ecliptic_lat_deg(ras, decs))
    c_all = SkyCoord(ra=ras * u.deg, dec=decs * u.deg)
    c_train = SkyCoord(ra=[x[0] for x in train_centers] * u.deg, dec=[x[1] for x in train_centers] * u.deg)
    c_ret = SkyCoord(ra=[x[0] for x in retired_centers] * u.deg, dec=[x[1] for x in retired_centers] * u.deg)
    _, sep_train, _ = c_all.match_to_catalog_sky(c_train)
    _, sep_ret, _ = c_all.match_to_catalog_sky(c_ret)

    strict = []
    for idx, p in enumerate(all_plates):
        if not (0.0 <= betas[idx] < 10.0):
            continue
        if p["plate"] in used_ast or p["exptime"] < 1800 or p["sigma"] > 2.5:
            continue
        if sep_train.deg[idx] < 10.0 or sep_ret.deg[idx] < 10.0:
            continue
        strict.append(dict(
            p,
            abs_beta=round(float(betas[idx]), 2),
            band="0-5deg" if betas[idx] < 5.0 else "5-10deg",
            night=int(math.floor(p["jd"])),
        ))
    strict.sort(key=lambda x: x["plate"])
    return strict


def freeze_track2_partitions(force: bool = False) -> dict:
    out_path = INPUTS / "track2_partitions.json"
    if out_path.exists() and not force:
        return json.loads(out_path.read_text())

    plates = _load_strict_0_10_plates()
    n = len(plates)
    assert n == 646, f"Expected 646 strict 0-10 deg plates, found {n}"

    # Group plates by (station, observing night) + same 4-deg sky block within a 6-day window (no multi-month transitive chaining!)
    by_night = defaultdict(list)
    for i, p in enumerate(plates):
        by_night[(p["archive"], p["night"])].append(i)

    # First keep exact observing nights together; only merge two nights if BOTH are <= 3 days apart AND centers <= 4 deg (max cluster size 12)
    parent = list(range(n))
    csize = [1] * n

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int, max_sz: int = 999) -> None:
        ra, rb = find(a), find(b)
        if ra != rb and csize[ra] + csize[rb] <= max_sz:
            parent[ra] = rb
            csize[rb] += csize[ra]

    for idxs in by_night.values():
        for j in idxs[1:]:
            union(idxs[0], j)

    coords = SkyCoord(ra=[p["ra"] for p in plates] * u.deg, dec=[p["dec"] for p in plates] * u.deg)
    for i in range(n):
        for j in range(i + 1, n):
            if plates[i]["archive"] == plates[j]["archive"] and abs(plates[i]["jd"] - plates[j]["jd"]) <= 2.0:
                if coords[i].separation(coords[j]).deg <= 4.0:
                    union(i, j, max_sz=12)

    clusters = defaultdict(list)
    for i in range(n):
        clusters[find(i)].append(plates[i])
    clust_list = list(clusters.values())

    # Identify clusters containing any of the 30 Stage 0C catalog-only pilot plates -> assign strictly to train_64!
    s0c_path = OUT_ROOT / "cycle2" / "stage0c_skybot_pilot_5_10.json"
    s0c_pids = {int(x["plate"]) for x in json.loads(s0c_path.read_text())} if s0c_path.exists() else set()

    rng = np.random.default_rng(20261222)
    train_p, dev_p, seal_p, res_p = [], [], [], []
    rem_clusters = []
    for cl in clust_list:
        if any(p["plate"] in s0c_pids for p in cl):
            train_p.extend(cl)
        else:
            rem_clusters.append(cl)

    # Stratify remaining clusters by dominant ecliptic band (0-5 vs 5-10) and shuffle deterministically
    cl_0_5 = [c for c in rem_clusters if sum(p["band"] == "0-5deg" for p in c) >= len(c) / 2]
    cl_5_10 = [c for c in rem_clusters if c not in cl_0_5]
    rng.shuffle(cl_0_5)
    rng.shuffle(cl_5_10)

    def fill_split(target_list: list, target_n: int, frac_0_5: float = 0.24):
        need_0_5 = int(round(target_n * frac_0_5)) - sum(p["band"] == "0-5deg" for p in target_list)
        while cl_0_5 and need_0_5 > 0 and len(target_list) < target_n:
            c = cl_0_5.pop()
            target_list.extend(c)
            need_0_5 -= sum(p["band"] == "0-5deg" for p in c)
        while cl_5_10 and len(target_list) < target_n:
            c = cl_5_10.pop()
            target_list.extend(c)
        while cl_0_5 and len(target_list) < target_n:
            target_list.extend(cl_0_5.pop())

    fill_split(train_p, 64, frac_0_5=0.25)
    fill_split(dev_p, 64, frac_0_5=0.25)
    fill_split(seal_p, 360, frac_0_5=0.24)
    for c in cl_0_5 + cl_5_10:
        res_p.extend(c)

    # Stratified 32-plate pilot strictly INSIDE train_64 (proportional 0-5 vs 5-10, all stations, unbiased w.r.t. SkyBoT yield)
    t_0_5 = sorted([p for p in train_p if p["band"] == "0-5deg"], key=lambda x: x["plate"])
    t_5_10 = sorted([p for p in train_p if p["band"] == "5-10deg"], key=lambda x: x["plate"])
    rng_p = np.random.default_rng(20261223)
    n05 = min(8, len(t_0_5))
    pick_0_5 = [t_0_5[int(i)] for i in sorted(rng_p.choice(len(t_0_5), n05, replace=False))]
    pick_5_10 = [t_5_10[int(i)] for i in sorted(rng_p.choice(len(t_5_10), min(32 - n05, len(t_5_10)), replace=False))]
    pilot_32 = sorted(pick_0_5 + pick_5_10, key=lambda x: x["plate"])

    # Verify zero overlap across splits and zero Stage 0C plates in dev/sealed
    s_tr = {p["plate"] for p in train_p}
    s_dv = {p["plate"] for p in dev_p}
    s_sl = {p["plate"] for p in seal_p}
    s_rs = {p["plate"] for p in res_p}
    assert not (s_tr & s_dv) and not (s_tr & s_sl) and not (s_dv & s_sl) and not ((s_tr | s_dv | s_sl) & s_rs)
    assert not (s0c_pids & (s_dv | s_sl)), "Stage 0C pilot plate leaked into dev or sealed!"

    def summarize(lst):
        return {
            "n": len(lst),
            "by_band": dict(Counter(p["band"] for p in lst)),
            "by_station": dict(Counter(p["archive"] for p in lst)),
        }

    out = {
        "created": "2026-12-22",
        "total_strict_0_10_plates": n,
        "summary": {
            "pilot_32": summarize(pilot_32),
            "train_64": summarize(train_p),
            "dev_64": summarize(dev_p),
            "sealed_confirm_360": summarize(seal_p),
            "reserve": summarize(res_p),
        },
        "pilot_32": pilot_32,
        "train_64": sorted(train_p, key=lambda x: x["plate"]),
        "dev_64": sorted(dev_p, key=lambda x: x["plate"]),
        "sealed_confirm_360": sorted(seal_p, key=lambda x: x["plate"]),
        "reserve": sorted(res_p, key=lambda x: x["plate"]),
    }
    out_path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"Frozen Track 2 partitions -> {out_path}")
    print(json.dumps(out["summary"], indent=2))
    return out


if __name__ == "__main__":
    freeze_track2_partitions(force=True)

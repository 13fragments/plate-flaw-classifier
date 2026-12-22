"""Build compact, cleanly labeled Phase 1 & Phase 2 datasets on /mnt/data (via spike/data/phase1).

Builds:
  - legacy_train: clean re-labeling of train_a..h from existing disk cutouts (zero downloads)
  - legacy_eval:  clean re-labeling of development, test_cen, test_dense, test_sparse from disk
  - dev_expanded: 12 fresh footprint-disjoint Bamberg fields from round0_partitions.json
  - round1_train_add: 14 fresh footprint-disjoint Bamberg fields from round0_partitions.json

Never touches sealed_confirm_a_bamberg, Confirmation B, or Confirmation C.

Usage:
  uv run --index https://download.pytorch.org/whl/cpu --with numpy --with scipy --with torch \\
      --with astropy --with astropy-healpix python3 build_phase1_data.py [legacy|dev|train|all]
"""
import csv
import gzip
import http.client
import io
import json
import random
import re
import shutil
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import astropy.units as u
import numpy as np
import torch
from astropy.io import fits
from astropy.wcs import WCS
from astropy_healpix import HEALPix
from scipy.spatial import cKDTree

from archive import URL as APPLAUSE_URL
from cut_patches import EDGE, HALF, read_scan
from data_set import DATA, FLAW, STAR, fields as legacy_fields, normalize as legacy_normalize
from label_detections import MATCH, NEAR, OPEN, chord, plane, vectors
from preprocessing import (
    build_plate_psf_grid,
    build_plate_psf_grid_from_patches,
    compute_local_psf_features,
    normalize_patch_i8,
    plate_grid_coords,
)
from screen_plates import CELL, FEWEST, LIMIT as SCREEN_LIMIT
from test_round_two import load_models
from train import predict

OUT_ROOT = DATA / "phase1"
GAIA_MIRRORS = (
    ("https://gea.esac.esa.int/tap-server/tap/sync", "gaiadr3.gaia_source"),
    ("https://dc.g-vo.org/tap/sync", "gaia.dr3lite"),
    ("https://datalab.noirlab.edu/tap/sync", "gaia_dr3.gaia_source"),
)
HEALPIX = HEALPix(nside=16, order="nested")
COLUMNS = ["source_id", "x_source", "y_source", "elongation", "isoarea", "flux_max", "flux_radius",
           "mag_auto", "background", "a_source", "b_source", "sextractor_flags", "dist_edge",
           "model_prediction", "annular_bin"]
SEED = 20261217


def tap_query_ok(sql, maxrec=500000):
    """Query APPLAUSE TAP inspecting every QUERY_STATUS tag (including trailing OVERFLOW/ERROR)."""
    data = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "MAXREC": maxrec, "QUERY": sql}).encode()
    for attempt in range(5):
        try:
            req = urllib.request.Request(APPLAUSE_URL, data, {"User-Agent": "research-client"})
            with urllib.request.urlopen(req, timeout=300) as ans:
                out = ans.read().decode("utf-8", "replace")
            if "remaining connection slots" in out.lower():
                raise ConnectionError("APPLAUSE PostgreSQL connection slots exhausted; aborting politely.")
            statuses = re.findall(r'QUERY_STATUS"\s+value="(\w+)"', out)
            if "OVERFLOW" in statuses:
                raise OverflowError(sql[:140])
            if statuses and "ERROR" not in statuses and all(s == "OK" for s in statuses):
                return [[c.strip() for c in re.findall(r"<TD>(.*?)</TD>|<TD/>", row, re.S)] for row in re.findall(r"<TR>(.*?)</TR>", out, re.S)]
            err = out[:300]
        except (OverflowError, ConnectionError):
            raise
        except OSError as failure:
            body = failure.read().decode("utf-8", "replace") if hasattr(failure, "read") else ""
            if "remaining connection slots" in body.lower():
                raise ConnectionError("APPLAUSE PostgreSQL connection slots exhausted; aborting politely.") from failure
            err = f"{failure} {body[:250]}"
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(err)


def fetch_sources_paged(lo_id, hi_id):
    """Fetch source rows without silent truncation, bisecting if TAP ever overflows."""
    sql = f"SELECT r.{', r.'.join(COLUMNS)} FROM applause_dr4.source AS r WHERE r.source_id BETWEEN {lo_id} AND {hi_id}"
    try:
        return tap_query_ok(sql)
    except OverflowError:
        mid = (lo_id + hi_id) // 2
        return fetch_sources_paged(lo_id, mid) + fetch_sources_paged(mid + 1, hi_id)


def fetch_plate_det(plate, full, tmp_dir=None):
    """Download detections for one plate into memory (zero scratch disk usage)."""
    try:
        solved = tap_query_ok(f"SELECT process_id, scan_id, header_wcs, scamp_sigma_mean FROM applause_dr4.solution WHERE plate_id={plate} AND solution_num=1")
        solved = [r for r in solved if "TPV" in r[2]]
        if not solved:
            return None
        run, scan, header, sigma = max(solved, key=lambda r: int(r[0]))
        first = 4 * 10 ** 13 + int(run) * 10 ** 7
        rows = fetch_sources_paged(first + 1, first + 9999999)
        if len(rows) < 1500:
            return None
        table = np.array([[float(v) if v not in ("", None) else np.nan for v in r[1:]] for r in rows], dtype="float64")
        wcs = WCS(fits.Header.fromstring(header.replace("\\n", "\n"), sep="\n"))
        ra, dec = wcs.all_pix2world(table[:, 0], table[:, 1], 1)
        out = {"id": np.array([int(r[0]) for r in rows]), "ra": ra, "dec": dec, "scan": int(scan), "sigma": float(sigma) if sigma else np.nan}
        if full:
            out |= {name: table[:, i] for i, name in enumerate(COLUMNS[1:])}
        return out
    except Exception as err:
        print(f"    det failed {plate}: {repr(err)[:120]}", flush=True)
        return None


def fetch_gaia_field(center_h, center_dec):
    """Fetch Gaia DR3 G<15.5 stars for a field center, reusing read-only cache tiles."""
    new_tiles = OUT_ROOT / "gaia_tiles"
    new_tiles.mkdir(parents=True, exist_ok=True)
    old_tiles = DATA / "gaia_tiles"
    nums = [int(n) for n in HEALPIX.cone_search_lonlat((center_h * 15 + 0.4) * u.deg, center_dec * u.deg, 11.5 * u.deg)]

    def get_tile(num):
        for folder in (old_tiles, new_tiles):
            p = folder / f"{num}.npz"
            if p.exists():
                return np.load(p)["rows"]
        size = 2 ** 35 * 4 ** (12 - 4)
        raw = None
        for attempt in range(6):
            url, tbl = GAIA_MIRRORS[attempt % len(GAIA_MIRRORS)]
            q = f"SELECT ra, dec, phot_g_mean_mag FROM {tbl} WHERE source_id BETWEEN {num * size} AND {(num + 1) * size - 1} AND phot_g_mean_mag<15.5"
            body = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "MAXREC": 3000000, "QUERY": q}).encode()
            try:
                req = urllib.request.Request(url, body, {"User-Agent": "research-client"})
                with urllib.request.urlopen(req, timeout=180) as rep:
                    cand = rep.read()
                cand = gzip.decompress(cand) if cand[:2] == b"\x1f\x8b" else cand
                text = cand.decode("utf-8", "replace")
                if text.startswith("ra,") or text.startswith('"ra",'):
                    raw = text
                    break
            except (OSError, http.client.HTTPException):
                pass
            time.sleep(3 * (attempt + 1))
        if raw is None:
            raise RuntimeError(f"gaia tile {num}")
        rows = np.array(list(csv.reader(io.StringIO(raw)))[1:], float)
        if len(rows) >= 2999000:
            raise RuntimeError(f"gaia tile {num} hit MAXREC cap at {len(rows)}")
        np.savez_compressed(new_tiles / f"{num}.npz", rows=rows)
        return rows

    with ThreadPoolExecutor(2) as pool:
        rows = np.concatenate(list(pool.map(get_tile, nums)))
    return {"ra": rows[:, 0], "dec": rows[:, 1], "g": rows[:, 2]}


def screen_plate_cells(d, bstar, bflat, bplace, center):
    """Return (good_grid_100x100, good_cell_fraction_within_own_footprint)."""
    here = vectors(d["ra"], d["dec"])
    box = np.percentile(plane(here, center), (1.0, 99.0), axis=0)
    in_box = np.all((bflat > box[0]) & (bflat < box[1]), axis=1)
    if not in_box.any():
        return np.zeros((100, 100), bool), 0.0
    found = cKDTree(here).query(bstar[in_box], distance_upper_bound=chord(MATCH))[0] < chord(MATCH)
    cnt, hit = np.zeros((100, 100)), np.zeros((100, 100))
    np.add.at(cnt, tuple(bplace[in_box].T), 1)
    np.add.at(hit, tuple(bplace[in_box][found].T), 1)
    good = (cnt >= FEWEST) & (hit >= SCREEN_LIMIT * cnt)
    valid = cnt >= FEWEST
    frac = float(good[valid].mean()) if valid.any() else 0.0
    return good, frac


def label_plate_clean(d, ref_trees, ref_boxes, sky_tree, bstar, bflat, bplace, center):
    """Label one image plate using ONLY astrometrically screened reference plates + Gaia G<15.5."""
    here = vectors(d["ra"], d["dec"])
    flat = plane(here, center)
    cover, match, near = (np.zeros(len(here), int) for _ in range(3))
    for q, rtree in ref_trees.items():
        box = ref_boxes[q]
        inside = np.all((flat > box[0]) & (flat < box[1]), axis=1)
        dist = rtree.query(here, distance_upper_bound=chord(NEAR))[0]
        cover += inside
        match += inside & (dist < chord(MATCH))
        near += inside & (dist < chord(NEAR))

    star_d = sky_tree.query(here, distance_upper_bound=chord(NEAR))[0]
    label = np.full(len(here), OPEN, dtype="int8")
    usable = (cover >= 10) & (d["dist_edge"] >= EDGE) & np.isfinite(d["mag_auto"])
    label[usable & (star_d < chord(MATCH)) & (match >= 0.3 * cover)] = STAR
    label[usable & (star_d >= chord(NEAR)) & (near == 0)] = FLAW

    # Screen image plate astrometry
    good_grid, good_frac = screen_plate_cells(d, bstar, bflat, bplace, center)
    cell_xy = np.clip(np.floor(flat / CELL).astype(int) + 50, 0, 99)
    in_good = good_grid[tuple(cell_xy.T)]
    label = np.where(in_good, label, OPEN).astype("int8")

    # Compute isolation at 20" and 60" against ALL plate detections and ALL Gaia G<15.5
    every = cKDTree(here)
    iso20 = (np.array([len(x) for x in every.query_ball_point(here, chord(20.0))]) == 1) & (
        np.array([len(x) for x in sky_tree.query_ball_point(here, chord(20.0))]) <= 1
    )
    iso60 = (np.array([len(x) for x in every.query_ball_point(here, chord(60.0))]) == 1) & (
        np.array([len(x) for x in sky_tree.query_ball_point(here, chord(60.0))]) <= 1
    )
    return label, iso20, iso60, in_good, cover, near, good_frac


def select_compact_rows(label, iso20, iso60, in_good, mag, is_eval, rng):
    """Select compact subset of detections to save, with exact brightness-matched star weights."""
    n = len(label)
    step = np.floor(np.nan_to_num(mag, nan=99.0) / 0.5).astype(int)
    min_stars_bin = 5  # keep bright/faint bins with >=5 stars (was 20)

    def bin_weights(iso_mask):
        w = np.zeros(n, dtype="float64")
        usable_flaw = np.zeros(n, dtype=bool)
        for b in np.unique(step):
            sm = (step == b) & (label == STAR) & iso_mask
            fm = (step == b) & (label == FLAW) & iso_mask
            if sm.sum() >= min_stars_bin and fm.any():
                w[sm] = fm.sum() / sm.sum()
                usable_flaw[fm] = True
        return w, usable_flaw

    w20_full, f20 = bin_weights(iso20)
    w60_full, f60 = bin_weights(iso60)

    keep_flaw = np.flatnonzero(f20 | f60)
    if not is_eval and len(keep_flaw) > 4000:
        keep_flaw = rng.choice(keep_flaw, 4000, replace=False)

    # Sample stars per 0.5-mag bin so BOTH iso20 and iso60 weighted distributions are accurately preserved!
    max_stars = 2000
    star_keep_set = set()
    # First allocate across bins proportional to flaw counts (with generous floor per bin)
    active_bins = sorted(set(step[keep_flaw].tolist()))
    if active_bins:
        per_bin_cap = max(40, max_stars // max(len(active_bins), 1))
        for b in active_bins:
            # Preferentially cover both iso60 and iso20-only stars cleanly
            s60 = np.flatnonzero((step == b) & (label == STAR) & iso60)
            s20_only = np.flatnonzero((step == b) & (label == STAR) & iso20 & ~iso60)
            n60 = min(len(s60), int(per_bin_cap * 0.75) if len(s20_only) else per_bin_cap)
            n20 = min(len(s20_only), per_bin_cap - n60)
            if n60 > 0:
                star_keep_set.update(rng.choice(s60, n60, replace=False).tolist())
            if n20 > 0:
                star_keep_set.update(rng.choice(s20_only, n20, replace=False).tolist())

    # Diagnostic sample of OPEN non-star detections in good cells on eval plates
    open_keep = np.empty(0, dtype=int)
    if is_eval:
        op_pool = np.flatnonzero((label == OPEN) & in_good & iso20 & np.isfinite(mag))
        if len(op_pool):
            open_keep = rng.choice(op_pool, min(200, len(op_pool)), replace=False)

    take = np.array(sorted(set(keep_flaw.tolist()) | star_keep_set | set(open_keep.tolist())), dtype=int)
    if len(take) == 0:
        return take, np.empty(0, dtype="float32"), np.empty(0, dtype="float32")

    # Compute exact unbiased post-subsampling star weights so sum(w_b) == full plate flaw count in bin b
    def rescaled_weights(iso_mask, usable_flaw):
        w_out = np.zeros(len(take), dtype="float32")
        sub_lbl = label[take]
        sub_iso = iso_mask[take]
        sub_step = step[take]
        for b in np.unique(sub_step):
            f_cnt = int(((step == b) & usable_flaw).sum())
            sm = (sub_step == b) & (sub_lbl == STAR) & sub_iso
            if f_cnt > 0 and sm.any():
                w_out[sm] = f_cnt / float(sm.sum())
        return w_out

    return take, rescaled_weights(iso20, f20), rescaled_weights(iso60, f60)


def score_frozen_full_plate(image, det, index_all, models_first, models_second):
    """Score ALL plate detections with exact legacy 20k-chunk normalize() for apples-to-apples frozen baseline."""
    col = np.rint(det["x_source"][index_all]).astype(int) - 1
    row = np.rint(det["y_source"][index_all]).astype(int) - 1
    n = len(index_all)
    s_first = np.empty(n, dtype="float32")
    s_sec = np.empty(n, dtype="float32")
    s_seeds = np.empty((3, n), dtype="float32")
    for i in range(0, n, 20000):
        j = min(i + 20000, n)
        cuts = np.empty((j - i, 2 * HALF, 2 * HALF), dtype="uint16")
        for t, (r, c) in enumerate(zip(row[i:j], col[i:j])):
            cuts[t] = image[r - HALF:r + HALF, c - HALF:c + HALF].astype("int32") + 32768
        normed = legacy_normalize(cuts)
        s_first[i:j] = np.mean([predict(m, normed) for m in models_first], axis=0)
        for sd, m in enumerate(models_second):
            s_seeds[sd, i:j] = predict(m, normed)
        s_sec[i:j] = s_seeds[:, i:j].mean(axis=0)
    return s_first, s_sec, s_seeds


def build_legacy_split(split_name, field_names, is_eval):
    """Rebuild existing disk fields with clean screened-reference labels & PSF grids (zero downloads)."""
    out_dir = OUT_ROOT / "fields" / split_name
    out_dir.mkdir(parents=True, exist_ok=True)
    flds = legacy_fields()
    rng = np.random.default_rng(SEED + (1 if is_eval else 0))

    for name in field_names:
        target = out_dir / f"{name}.npz"
        if target.exists():
            print(f"[skip] {split_name}/{name} exists", flush=True)
            continue
        t0 = time.time()
        f = flds[name]
        center = (f["center"][0] * 15 + 0.4, f["center"][1])
        gaia = np.load(DATA / f"gaia_{name}.npz")
        sky_tree = cKDTree(vectors(gaia["ra"], gaia["dec"]))
        bright = (gaia["g"] > 8.5) & (gaia["g"] < 10.5)
        bstar = vectors(gaia["ra"][bright], gaia["dec"][bright])
        bflat = plane(bstar, center)
        bplace = np.floor(bflat / CELL).astype(int) + 50

        # Screen reference plates ONLY (never include image plates in ref pool)
        ref_trees, ref_boxes = {}, {}
        for rp in f["reference"]:
            rd = np.load(DATA / "detections" / f"{rp}.npz")
            _, frac = screen_plate_cells(rd, bstar, bflat, bplace, center)
            if frac >= 0.80:
                rv = vectors(rd["ra"], rd["dec"])
                ref_trees[rp] = cKDTree(rv)
                ref_boxes[rp] = np.percentile(plane(rv, center), (0.2, 99.8), axis=0)
        if len(ref_trees) < 12:
            # Relax to >=0.65 if too few pass strict 0.80
            for rp in f["reference"]:
                if rp in ref_trees:
                    continue
                rd = np.load(DATA / "detections" / f"{rp}.npz")
                _, frac = screen_plate_cells(rd, bstar, bflat, bplace, center)
                if frac >= 0.65:
                    rv = vectors(rd["ra"], rd["dec"])
                    ref_trees[rp] = cKDTree(rv)
                    ref_boxes[rp] = np.percentile(plane(rv, center), (0.2, 99.8), axis=0)

        saved_scores = np.load(DATA / "scores" / f"{name}.npz") if is_eval and (DATA / "scores" / f"{name}.npz").exists() else None
        rows = defaultdict(list)
        plate_ids, stations, plate_wh, psf_grids, stats = [], [], [], [], []

        for plate, st in zip(f["images"], f["stations"]):
            pfile = DATA / "patches" / f"{plate}.npy"
            ifile = DATA / "patches" / f"{plate}_index.npy"
            if not pfile.exists() or not ifile.exists():
                continue
            d = np.load(DATA / "detections" / f"{plate}.npz")
            idx_disk = np.load(ifile)
            patches_mmap = np.load(pfile, mmap_mode="r")
            label_all, iso20_all, iso60_all, in_good_all, _, _, gfrac = label_plate_clean(
                d, ref_trees, ref_boxes, sky_tree, bstar, bflat, bplace, center
            )
            # Restrict to indices present in disk patches
            label = label_all[idx_disk]
            iso20 = iso20_all[idx_disk]
            iso60 = iso60_all[idx_disk]
            in_good = in_good_all[idx_disk]
            mag = d["mag_auto"][idx_disk]
            take_pos, w20, w60 = select_compact_rows(label, iso20, iso60, in_good, mag, is_eval, rng)
            if len(take_pos) == 0:
                continue
            take_det = idx_disk[take_pos]
            raw_f, psf_f = compute_local_psf_features(d, take_det)
            grid_i8, _, (pw, ph) = build_plate_psf_grid_from_patches(patches_mmap, idx_disk, d)
            gy, gx, mb = plate_grid_coords(d["x_source"][take_det], d["y_source"][take_det], d["mag_auto"][take_det], pw, ph)

            pidx = len(plate_ids)
            plate_ids.append(plate)
            stations.append(int(st))
            plate_wh.append([pw, ph])
            psf_grids.append(grid_i8)
            rows["plate_idx"].append(np.full(len(take_pos), pidx, dtype="int16"))
            rows["patches_i8"].append(normalize_patch_i8(np.array(patches_mmap[take_pos], dtype="uint16")))
            rows["label"].append(label[take_pos])
            rows["iso20"].append(iso20[take_pos])
            rows["iso60"].append(iso60[take_pos])
            rows["mag_auto"].append(mag[take_pos].astype("float32"))
            rows["x_source"].append(d["x_source"][take_det].astype("float32"))
            rows["y_source"].append(d["y_source"][take_det].astype("float32"))
            rows["ra"].append(d["ra"][take_det].astype("float64"))
            rows["dec"].append(d["dec"][take_det].astype("float64"))
            rows["applause"].append(d["model_prediction"][take_det].astype("float32"))
            rows["features_raw"].append(raw_f)
            rows["features_psf"].append(psf_f)
            rows["grid_cell"].append(np.column_stack([gy, gx, mb]).astype("int16"))
            rows["w20"].append(w20)
            rows["w60"].append(w60)
            if saved_scores is not None:
                rows["frozen_first"].append(saved_scores[f"first_{plate}"][take_pos].astype("float32"))
                rows["frozen_second"].append(saved_scores[f"second_{plate}"][take_pos].astype("float32"))
                for sd in range(3):
                    rows[f"frozen_second_s{sd}"].append(saved_scores[f"second_seed_{sd}_{plate}"][take_pos].astype("float32"))
            stats.append({"plate": plate, "station": int(st), "good_frac": round(gfrac, 3), "rows": int(len(take_pos)),
                          "flaws20": int(((label == FLAW) & iso20).sum()), "flaws60": int(((label == FLAW) & iso60).sum())})

        out = {k: np.concatenate(v) for k, v in rows.items()}
        out["plate_ids"] = np.array(plate_ids)
        out["stations"] = np.array(stations, dtype="int16")
        out["plate_wh"] = np.array(plate_wh, dtype="int32")
        out["psf_grids"] = np.stack(psf_grids)
        out["meta_json"] = np.array(json.dumps({"field": name, "center": f["center"], "screened_refs": len(ref_trees), "plates": stats}))
        np.savez_compressed(target, **out)
        mb_sz = target.stat().st_size / 1e6
        print(f"[done] {split_name}/{name}: {len(plate_ids)} plates, {len(out['label'])} rows, refs={len(ref_trees)}/30, {mb_sz:.1f} MB ({time.time()-t0:.0f}s)", flush=True)


def build_new_split(split_name, field_specs, is_eval, max_img_plates=8):
    """Download, screen, stream FITS scans in RAM, and save compact field .npz files."""
    out_dir = OUT_ROOT / "fields" / split_name
    tmp_dir = OUT_ROOT / "tmp_det"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Fetch Bamberg South exposure catalog once to select image + reference plates deterministically
    print(f"Querying Bamberg South exposure list for {split_name}...", flush=True)
    exposures = []
    for arch in (203, 204, 205):
        er = tap_query_ok(f"SELECT plate_id, ra_icrs, dec_icrs, exptime FROM applause_dr4.exposure WHERE archive_id={arch}")
        exposures += [(arch, *r) for r in er]
    cnt = Counter(e[1] for e in exposures)
    by_center = defaultdict(list)
    for arch, pid, ra, dec, sec in exposures:
        if ra and dec and cnt[pid] == 1 and sec in ("3600.0", "1800.0"):
            by_center[(round(float(ra) / 15.0) % 24, round(float(dec)))].append((arch, pid, sec))

    models_first = load_models("first") if is_eval else None
    models_second = load_models("second") if is_eval else None
    rng = np.random.default_rng(SEED + (100 if is_eval else 200))

    for spec in field_specs:
        free_mb = shutil.disk_usage(OUT_ROOT).free / 1e6
        if free_mb < 250:
            raise RuntimeError(f"Low disk on {OUT_ROOT}: {free_mb:.0f} MB free; aborting safely.")
        h, dec = spec["center"]
        name = f"f_{h:02d}_{dec:+03d}".replace("-", "m").replace("+", "p")
        target = out_dir / f"{name}.npz"
        if target.exists():
            print(f"[skip] {split_name}/{name} exists", flush=True)
            continue
        t0 = time.time()
        pool = sorted(by_center[(h, dec)])
        random.Random(f"{SEED}_{split_name}_{name}").shuffle(pool)
        known = {p: a for a, p, _ in pool}
        arg_pool = [p for a, p, _ in pool if a == 205]
        s203_pool = [p for a, p, s in pool if a == 203 and s == "3600.0"]
        s204_pool = [p for a, p, s in pool if a == 204 and s == "3600.0"]

        # Select image plates: balanced across stations (up to 3 Arg on dev, up to 5 Arg on train)
        arg_cap = 3 if is_eval else 5
        arg_want = arg_pool[:arg_cap]
        rem = max_img_plates - len(arg_want)
        n203 = (rem + 1) // 2
        n204 = rem // 2
        img_cands = arg_want + s203_pool[:n203 + 2] + s204_pool[:n204 + 2]
        # Candidate reference pool: 3600s plates from 203/204 not in img_cands
        ref_cands = [p for p in (s203_pool[n203 + 2:] + s204_pool[n204 + 2:]) if p not in set(img_cands)][:40]

        print(f"\n[{split_name}/{name}] center=({h},{dec}) gal_b={spec['gal_b']} arg_pool={len(arg_pool)} ...", flush=True)
        gaia = fetch_gaia_field(h, dec)
        center = (h * 15 + 0.4, dec)
        sky_tree = cKDTree(vectors(gaia["ra"], gaia["dec"]))
        bright = (gaia["g"] > 8.5) & (gaia["g"] < 10.5)
        bstar = vectors(gaia["ra"][bright], gaia["dec"][bright])
        bflat = plane(bstar, center)
        bplace = np.floor(bflat / CELL).astype(int) + 50

        # Download & astrometrically screen up to 30 clean reference plates (>=80% good cells!)
        with ThreadPoolExecutor(3) as th:
            ref_dets = list(th.map(lambda p: (p, fetch_plate_det(p, False, tmp_dir)), ref_cands))
        ref_trees, ref_boxes = {}, {}
        for rp, rd in ref_dets:
            if rd is None:
                continue
            _, frac = screen_plate_cells(rd, bstar, bflat, bplace, center)
            if frac >= 0.80:
                rv = vectors(rd["ra"], rd["dec"])
                ref_trees[rp] = cKDTree(rv)
                ref_boxes[rp] = np.percentile(plane(rv, center), (0.2, 99.8), axis=0)
                if len(ref_trees) >= 30:
                    break
        if len(ref_trees) < 15:
            print(f"  [warn] only {len(ref_trees)} refs >=0.80, relaxing to >=0.65", flush=True)
            for rp, rd in ref_dets:
                if rd is None or rp in ref_trees:
                    continue
                _, frac = screen_plate_cells(rd, bstar, bflat, bplace, center)
                if frac >= 0.65:
                    rv = vectors(rd["ra"], rd["dec"])
                    ref_trees[rp] = cKDTree(rv)
                    ref_boxes[rp] = np.percentile(plane(rv, center), (0.2, 99.8), axis=0)
                    if len(ref_trees) >= 25:
                        break
        print(f"  screened refs: {len(ref_trees)}", flush=True)

        # Download image plate detections and pick up to max_img_plates good plates (preserving station balance)
        with ThreadPoolExecutor(2) as th:
            img_dets = list(th.map(lambda p: (p, fetch_plate_det(p, True, tmp_dir)), img_cands))
        chosen_imgs = []
        picked_counts = Counter()
        quotas = {205: arg_cap, 203: n203, 204: n204}
        for pid, d in img_dets:
            if d is None:
                continue
            st = known[pid]
            if picked_counts[st] >= quotas[st]:
                continue
            _, gfrac = screen_plate_cells(d, bstar, bflat, bplace, center)
            if gfrac < 0.30:  # skip wrong-sky plates before downloading 300MB FITS
                print(f"    skip bad-sky image plate {pid} (arch {st}, good_frac={gfrac:.2f})", flush=True)
                continue
            chosen_imgs.append((pid, st, d))
            picked_counts[st] += 1
            if len(chosen_imgs) >= max_img_plates:
                break

        rows = defaultdict(list)
        plate_ids, stations, plate_wh, psf_grids, stats = [], [], [], [], []
        for pid, st, d in chosen_imgs:
            label, iso20, iso60, in_good, _, _, gfrac = label_plate_clean(
                d, ref_trees, ref_boxes, sky_tree, bstar, bflat, bplace, center
            )
            try:
                address = tap_query_ok(f"SELECT filename_scan FROM applause_dr4.scan WHERE scan_id={int(d['scan'])}")[0][0]
                image = read_scan(address)
            except Exception as err:
                print(f"    scan failed {pid}: {repr(err)[:120]}", flush=True)
                continue
            h_img, w_img = image.shape
            col = np.rint(d["x_source"]).astype(int) - 1
            row = np.rint(d["y_source"]).astype(int) - 1
            in_bounds = (d["dist_edge"] >= EDGE) & (col >= HALF) & (row >= HALF) & (col < w_img - HALF) & (row < h_img - HALF)
            # Zero out labels outside bounds before selecting rows
            label = np.where(in_bounds, label, OPEN).astype("int8")
            take, w20, w60 = select_compact_rows(label, iso20, iso60, in_good & in_bounds, d["mag_auto"], is_eval, rng)
            if len(take) == 0:
                del image
                continue

            # Cut raw uint16 patches ONLY for selected rows
            cuts = np.empty((len(take), 2 * HALF, 2 * HALF), dtype="uint16")
            for i_t, k in enumerate(take):
                cuts[i_t] = image[row[k] - HALF:row[k] + HALF, col[k] - HALF:col[k] + HALF].astype("int32") + 32768

            # Build subpixel-registered 6x6x5 local PSF grid in RAM
            grid_i8, _ = build_plate_psf_grid(image, d)
            raw_f, psf_f = compute_local_psf_features(d, take)
            gy, gx, mb = plate_grid_coords(d["x_source"][take], d["y_source"][take], d["mag_auto"][take], w_img, h_img)

            # On dev_expanded, score frozen first & second on the FULL plate (exact 20k chunk normalize)
            if is_eval:
                idx_all = np.flatnonzero(in_bounds)
                s_first_all, s_sec_all, s_seeds_all = score_frozen_full_plate(image, d, idx_all, models_first, models_second)
                pos_in_all = np.searchsorted(idx_all, take)
                assert np.array_equal(idx_all[pos_in_all], take)
                rows["frozen_first"].append(s_first_all[pos_in_all])
                rows["frozen_second"].append(s_sec_all[pos_in_all])
                for sd in range(3):
                    rows[f"frozen_second_s{sd}"].append(s_seeds_all[sd, pos_in_all])
            del image

            pidx = len(plate_ids)
            plate_ids.append(pid)
            stations.append(int(st))
            plate_wh.append([w_img, h_img])
            psf_grids.append(grid_i8)
            rows["plate_idx"].append(np.full(len(take), pidx, dtype="int16"))
            rows["patches_i8"].append(normalize_patch_i8(cuts))
            rows["label"].append(label[take])
            rows["iso20"].append(iso20[take])
            rows["iso60"].append(iso60[take])
            rows["mag_auto"].append(d["mag_auto"][take].astype("float32"))
            rows["x_source"].append(d["x_source"][take].astype("float32"))
            rows["y_source"].append(d["y_source"][take].astype("float32"))
            rows["ra"].append(d["ra"][take].astype("float64"))
            rows["dec"].append(d["dec"][take].astype("float64"))
            rows["applause"].append(d["model_prediction"][take].astype("float32"))
            rows["features_raw"].append(raw_f)
            rows["features_psf"].append(psf_f)
            rows["grid_cell"].append(np.column_stack([gy, gx, mb]).astype("int16"))
            rows["w20"].append(w20)
            rows["w60"].append(w60)
            stats.append({"plate": pid, "station": int(st), "good_frac": round(gfrac, 3), "rows": int(len(take)),
                          "flaws20": int(((label == FLAW) & iso20).sum()), "flaws60": int(((label == FLAW) & iso60).sum())})
            print(f"    plate {pid} (arch {st}): {len(take)} saved (flaws20={stats[-1]['flaws20']}, flaws60={stats[-1]['flaws60']}, good={gfrac:.2f})", flush=True)

        if not plate_ids:
            print(f"  [warn] no usable plates for {name}", flush=True)
            continue
        out = {k: np.concatenate(v) for k, v in rows.items()}
        out["plate_ids"] = np.array(plate_ids)
        out["stations"] = np.array(stations, dtype="int16")
        out["plate_wh"] = np.array(plate_wh, dtype="int32")
        out["psf_grids"] = np.stack(psf_grids)
        out["meta_json"] = np.array(json.dumps({"field": name, "center": [h, dec], "gal_b": spec["gal_b"], "screened_refs": len(ref_trees), "plates": stats}))
        np.savez_compressed(target, **out)
        mb_sz = target.stat().st_size / 1e6
        print(f"[done] {split_name}/{name}: {len(plate_ids)} plates, {len(out['label'])} rows, {mb_sz:.1f} MB ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    manifest = json.loads((Path(__file__).parent / "inputs" / "round0_partitions.json").read_text())

    if mode in ("legacy", "all"):
        build_legacy_split("legacy_train", manifest["existing_train_fields"], is_eval=False)
        build_legacy_split("legacy_eval", ["development", "test_cen", "test_dense", "test_sparse"], is_eval=True)
    if mode in ("dev", "all"):
        build_new_split("dev_expanded", manifest["dev_expanded"], is_eval=True, max_img_plates=8)
    if mode in ("train", "all"):
        build_new_split("round1_train_add", manifest["round1_train_add"], is_eval=False, max_img_plates=8)
    print("ALL REQUESTED BUILDS FINISHED.", flush=True)

"""Round 0 archive inventory and zero-cost physical audit using simultaneous glass-plate pairs.

Part 1: Inventory unused Bamberg South (203/204/205) fields, unused near-ecliptic plates,
        and Hamburg (110/111) direct-imaging plates & simultaneous pairs.
Part 2: Validate 10-12 Bamberg South simultaneous plate pairs (independent glass plates
        exposed on the same sky at the same time) and evaluate frozen second vs APPLAUSE
        on physically confirmed flaws (absent on simultaneous Plate B) and brightness-matched
        physically confirmed real sources (present on BOTH Plate A and Plate B).
"""
import json
import re
import time
import urllib.request
from collections import Counter, defaultdict
from math import asin, atan2, cos, degrees, hypot, radians, sin
from pathlib import Path

import numpy as np
import torch
from astropy.io import fits
from astropy.wcs import WCS
from scipy.spatial import cKDTree

from archive import query
from cut_patches import EDGE, HALF
from data_set import DATA, FEATURES, fields, normalize
from label_detections import chord, vectors
from test_round_two import load_models
from train import predict

SIM_DIR = DATA / "round0_sim"
COLUMNS = ["source_id", "x_source", "y_source", "elongation", "isoarea", "flux_max", "flux_radius",
           "mag_auto", "background", "a_source", "b_source", "sextractor_flags", "dist_edge",
           "model_prediction", "annular_bin"]


def query_ok(sql):
    rows, status = query(sql)
    if status != "OK":
        raise RuntimeError(f"TAP status {status} (possible overflow) for: {sql[:140]}")
    return rows


def galactic_latitude(ra_deg, dec_deg):
    # J2000 North Galactic Pole: RA=192.85948 deg, Dec=+27.12825 deg
    ra, dec = radians(ra_deg), radians(dec_deg)
    ra_g, dec_g = radians(192.85948), radians(27.12825)
    return degrees(asin(sin(dec) * sin(dec_g) + cos(dec) * cos(dec_g) * cos(ra - ra_g)))


def ecliptic_latitude(ra_deg, dec_deg):
    tilt = radians(23.44)
    return degrees(asin(sin(radians(dec_deg)) * cos(tilt) - cos(radians(dec_deg)) * sin(tilt) * sin(radians(ra_deg))))


def ang_sep_deg(ra1, dec1, ra2, dec2):
    a1, d1, a2, d2 = map(radians, (ra1, dec1, ra2, dec2))
    x = sin((d2 - d1) / 2) ** 2 + cos(d1) * cos(d2) * sin((a2 - a1) / 2) ** 2
    return degrees(2 * asin(min(1.0, x ** 0.5)))


def inventory_archives():
    """Inventory unused Bamberg South fields, ecliptic plates, Hamburg 110/111, and simultaneous pairs."""
    flds = fields()
    used_centers = [(f["center"][0] * 15 + 0.4, f["center"][1]) for f in flds.values()]
    used_plates = {p for f in flds.values() for p in f["images"] + f["reference"]}
    r1_ast = {r["plate"] for r in json.loads((DATA / "asteroid_rows.json").read_text())}
    r3_ast = {p["plate"] for p in json.loads((DATA / "asteroids_round_three.json").read_text())["plates"]}
    all_used_plates = used_plates | r1_ast | r3_ast

    # Check method_code / prism breakdown first
    method_rows = query_ok(
        "SELECT archive_id, method_code, prism, grating, COUNT(*) "
        "FROM applause_dr4.plate WHERE archive_id IN (110, 111, 203, 204, 205) "
        "GROUP BY archive_id, method_code, prism, grating"
    )

    # Fetch solved single-exposure direct-imaging plates for Bamberg South (203,204,205) and Hamburg (110,111)
    archive_plates = {}
    for arch in (203, 204, 205, 110, 111):
        # Plate metadata (direct imaging: no prism, no grating, numexp=1)
        p_rows = query_ok(
            f"SELECT plate_id, method_code, prism, grating, numexp FROM applause_dr4.plate WHERE archive_id={arch}"
        )
        direct = {
            r[0] for r in p_rows
            if (r[2] in ("", None)) and (r[3] in ("", None)) and (r[4] in ("1", "1.0", "", None))
        }
        e_rows = query_ok(
            f"SELECT plate_id, jd_mid, exptime, ra_icrs, dec_icrs FROM applause_dr4.exposure WHERE archive_id={arch}"
        )
        exp_by_p = defaultdict(list)
        for pid, jd, expt, ra, dec in e_rows:
            exp_by_p[pid].append((jd, expt, ra, dec))
        s_rows = query_ok(
            f"SELECT plate_id, process_id, scan_id, ra_icrs, dec_icrs, fov1, fov2, pixel_scale, scamp_sigma_mean, num_gaia_edr3 "
            f"FROM applause_dr4.solution WHERE archive_id={arch} AND solution_num=1"
        )
        sol_by_p = {}
        for r in s_rows:
            pid, proc = r[0], int(r[1])
            if pid not in sol_by_p or proc > sol_by_p[pid][0]:
                sol_by_p[pid] = (proc, r)

        clean = []
        for pid, (proc, sr) in sol_by_p.items():
            if pid not in direct or len(exp_by_p[pid]) != 1:
                continue
            jd, expt, era, edec = exp_by_p[pid][0]
            if not sr[3] or not sr[4]:
                continue
            clean.append({
                "plate": pid,
                "archive": arch,
                "process_id": proc,
                "scan_id": int(sr[2]),
                "ra": float(sr[3]),
                "dec": float(sr[4]),
                "fov1": float(sr[5]) if sr[5] else np.nan,
                "fov2": float(sr[6]) if sr[6] else np.nan,
                "scale": float(sr[7]) if sr[7] else np.nan,
                "sigma": float(sr[8]) if sr[8] else np.nan,
                "n_gaia": int(sr[9]) if sr[9] else 0,
                "jd_mid": float(jd) if jd else None,
                "exptime": float(expt) if expt else None,
            })
        archive_plates[arch] = clean
        print(f"Archive {arch}: {len(clean)} direct single-exp solved plates (median scale {np.nanmedian([p['scale'] for p in clean]):.2f}\"/px, fov {np.nanmedian([p['fov1'] for p in clean]):.1f}x{np.nanmedian([p['fov2'] for p in clean]):.1f} deg)", flush=True)

    # Bamberg South unused fields (separation >= 14 deg from any used field center -> footprint-disjoint)
    b_all = archive_plates[203] + archive_plates[204] + archive_plates[205]
    by_field = defaultdict(list)
    for p in b_all:
        if p["exptime"] in (1800.0, 3600.0):
            key = (round(p["ra"] / 15.0) % 24, round(p["dec"]))
            by_field[key].append(p)

    unused_fields = []
    for (h, dec), plist in sorted(by_field.items()):
        ra_c = h * 15.0 + 0.4
        min_sep = min(ang_sep_deg(ra_c, dec, ua, ud) for ua, ud in used_centers)
        if min_sep < 14.0:
            continue
        c = Counter(p["archive"] for p in plist)
        n_3600 = sum(1 for p in plist if p["exptime"] == 3600.0 and p["archive"] != 205)
        if n_3600 >= 30 and len(plist) >= 40:
            unused_fields.append({
                "center": [h, dec],
                "gal_b": round(galactic_latitude(ra_c, dec), 1),
                "min_sep_used_deg": round(min_sep, 1),
                "total": len(plist),
                "s203": c[203],
                "s204": c[204],
                "s205": c[205],
            })

    # Unused near-ecliptic plates (|beta|<5, valid jd_mid, >=10 deg from train centers, not in all_used_plates)
    train_centers = [(f["center"][0] * 15 + 0.4, f["center"][1]) for n, f in flds.items() if n.startswith("train")]
    unused_ecliptic = Counter()
    for p in b_all:
        if p["jd_mid"] is None or p["plate"] in all_used_plates:
            continue
        if abs(ecliptic_latitude(p["ra"], p["dec"])) >= 5.0:
            continue
        if any(ang_sep_deg(p["ra"], p["dec"], ca, cd) < 10.0 for ca, cd in train_centers):
            continue
        unused_ecliptic[p["archive"]] += 1

    # Find simultaneous pairs (|djd| < 0.02 d ~ 29 min, center sep < 3 deg, distinct plates)
    def find_pairs(plist):
        timed = [p for p in plist if p["jd_mid"] is not None]
        timed.sort(key=lambda x: x["jd_mid"])
        pairs = []
        for i, a in enumerate(timed):
            for j in range(i + 1, len(timed)):
                b = timed[j]
                if b["jd_mid"] - a["jd_mid"] > 0.02:
                    break
                sep = ang_sep_deg(a["ra"], a["dec"], b["ra"], b["dec"])
                if sep < 3.0 and a["plate"] != b["plate"]:
                    pairs.append({
                        "p1": a["plate"], "p2": b["plate"],
                        "a1": a["archive"], "a2": b["archive"],
                        "djd_min": round((b["jd_mid"] - a["jd_mid"]) * 1440.0, 2),
                        "sep_deg": round(sep, 2),
                        "exptime1": a["exptime"], "exptime2": b["exptime"],
                        "sigma1": a["sigma"], "sigma2": b["sigma"],
                        "n_gaia1": a["n_gaia"], "n_gaia2": b["n_gaia"],
                        "ra1": a["ra"], "dec1": a["dec"],
                        "proc1": a["process_id"], "proc2": b["process_id"],
                        "scan1": a["scan_id"], "scan2": b["scan_id"],
                    })
        return pairs

    bamberg_pairs = find_pairs(b_all)
    hamburg_pairs = find_pairs(archive_plates[110] + archive_plates[111])
    print(f"Unused Bamberg fields (>=14 deg from used, >=40 plates): {len(unused_fields)} "
          f"(dense |b|<20: {sum(abs(f['gal_b']) < 20 for f in unused_fields)}, "
          f"sparse |b|>=20: {sum(abs(f['gal_b']) >= 20 for f in unused_fields)}, "
          f"with Argentina>=3: {sum(f['s205'] >= 3 for f in unused_fields)})", flush=True)
    print(f"Unused ecliptic Bamberg plates: {dict(unused_ecliptic)} (total {sum(unused_ecliptic.values())})", flush=True)
    print(f"Simultaneous pairs found: Bamberg South={len(bamberg_pairs)}, Hamburg 110/111={len(hamburg_pairs)}", flush=True)

    return {
        "method_prism_breakdown": method_rows,
        "archive_plate_counts": {str(k): len(v) for k, v in archive_plates.items()},
        "unused_bamberg_fields": unused_fields,
        "unused_ecliptic_counts": {str(k): v for k, v in unused_ecliptic.items()},
        "bamberg_simultaneous_pairs_count": len(bamberg_pairs),
        "hamburg_simultaneous_pairs_count": len(hamburg_pairs),
        "hamburg_pair_examples": hamburg_pairs[:10],
    }, bamberg_pairs


def fetch_plate_detections(plate_id, proc_id, scan_id):
    SIM_DIR.mkdir(parents=True, exist_ok=True)
    target = SIM_DIR / f"{plate_id}.npz"
    if target.exists():
        return np.load(target)
    sol = query_ok(f"SELECT header_wcs FROM applause_dr4.solution WHERE plate_id={plate_id} AND process_id={proc_id} AND solution_num=1")
    header = sol[0][0]
    first = 4 * 10 ** 13 + int(proc_id) * 10 ** 7
    rows = query_ok(
        f"SELECT r.{', r.'.join(COLUMNS)} FROM applause_dr4.source AS r "
        f"WHERE r.source_id BETWEEN {first + 1} AND {first + 9999999}"
    )
    table = np.array([[float(v) if v not in ("", None) else np.nan for v in r[1:]] for r in rows], dtype="float64")
    wcs = WCS(fits.Header.fromstring(header.replace("\\n", "\n"), sep="\n"))
    ra, dec = wcs.all_pix2world(table[:, 0], table[:, 1], 1)
    out = {"id": np.array([int(r[0]) for r in rows]), "ra": ra, "dec": dec, "scan": int(scan_id)}
    out |= {name: table[:, i] for i, name in enumerate(COLUMNS[1:])}
    np.savez_compressed(target, **out)
    return np.load(target)


def fetch_range(url, span):
    req = urllib.request.Request(url, headers={"User-Agent": "research-client", "Range": f"bytes={span[0]}-{span[1]}"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                return r.read()
        except OSError:
            if attempt == 4:
                raise
            time.sleep(5 * (attempt + 1))


def cut_selected_patches(scan_id, xs, ys):
    """Fetch only the needed 32x32 cutouts from a FITS scan via HTTP Range requests."""
    address = query_ok(f"SELECT filename_scan FROM applause_dr4.scan WHERE scan_id={int(scan_id)}")[0][0]
    header = fetch_range(address, (0, 57599)).decode("ascii", "replace")
    cards = [header[i:i + 80] for i in range(0, len(header), 80)]
    end = next(i for i, c in enumerate(cards) if c.strip() == "END")
    val = {n: int(re.search(rf"^{n}\s*=\s*(-?\d+)", "\n".join(cards[:end]), re.M)[1]) for n in ("BITPIX", "NAXIS1", "NAXIS2", "BZERO")}
    assert val["BITPIX"] == 16 and val["BZERO"] == 32768, val
    start, width, height = (end * 80 // 2880 + 1) * 2880, val["NAXIS1"], val["NAXIS2"]

    # Sort by row to batch nearby strips into fewer Range requests
    cols = np.rint(xs).astype(int) - 1
    rows = np.rint(ys).astype(int) - 1
    order = np.argsort(rows)
    cuts = np.empty((len(xs), 2 * HALF, 2 * HALF), dtype="uint16")
    # Group rows within 64 rows into one range fetch (~1.8 MB max)
    i = 0
    while i < len(order):
        r0 = max(0, int(rows[order[i]]) - HALF)
        j = i
        while j + 1 < len(order) and int(rows[order[j + 1]]) - int(rows[order[i]]) <= 48:
            j += 1
        r1 = min(height, int(rows[order[j]]) + HALF)
        byte0 = start + r0 * width * 2
        byte1 = start + r1 * width * 2 - 1
        buf = np.frombuffer(fetch_range(address, (byte0, byte1)), ">i2").reshape(r1 - r0, width)
        for t in range(i, j + 1):
            idx = order[t]
            rr, cc = int(rows[idx]) - r0, int(cols[idx])
            cuts[idx] = (buf[rr - HALF:rr + HALF, cc - HALF:cc + HALF].astype("int32") + 32768).astype("uint16")
        i = j + 1
    return cuts


def normalize_fixed(patches, floor=1.0):
    p = patches.reshape(len(patches), -1).astype("float32")
    middle = np.median(p, axis=1, keepdims=True)
    noise = 1.4826 * np.median(np.abs(p - middle), axis=1, keepdims=True)
    noise = np.maximum(noise, floor)
    return np.clip(np.arcsinh((p - middle) / noise) * 16, -127, 127).astype("int8").reshape(patches.shape)


def audit_simultaneous_pairs(bamberg_pairs, models, limits, max_pairs=10):
    """Run zero-cost physical ground-truth audit on validated Bamberg South simultaneous pairs."""
    # Pick clean, well-aligned, matched-exposure pairs with high Gaia counts and non-overlapping plate IDs
    cands = [
        pr for pr in bamberg_pairs
        if pr["exptime1"] == pr["exptime2"] and pr["exptime1"] in (1800.0, 3600.0)
        and pr["sep_deg"] < 1.5 and pr["djd_min"] < 15.0
        and pr["n_gaia1"] >= 3000 and pr["n_gaia2"] >= 3000
        and (pr["sigma1"] or 9) < 1.5 and (pr["sigma2"] or 9) < 1.5
    ]
    # Balance stations and pick distinct plates
    cands.sort(key=lambda r: (0 if r["a1"] == 205 or r["a2"] == 205 else 1, abs(r["n_gaia1"] - r["n_gaia2"]) / max(r["n_gaia1"], 1), r["sep_deg"]))
    chosen, seen = [], set()
    for pr in cands:
        if pr["p1"] in seen or pr["p2"] in seen:
            continue
        chosen.append(pr)
        seen.add(pr["p1"])
        seen.add(pr["p2"])
        if len(chosen) >= max_pairs:
            break

    print(f"\nAuditing {len(chosen)} validated Bamberg South simultaneous pairs...", flush=True)
    rng = np.random.default_rng(20261217)
    pair_reports = []
    all_flaw_scores = {"app": [], "second": [], "second_fixed": [], "mag": []}
    all_star_scores = {"app": [], "second": [], "second_fixed": [], "mag": []}
    all_faint_star_scores = {"app": [], "second": [], "second_fixed": [], "mag": []}

    for pr in chosen:
        try:
            d1 = fetch_plate_detections(pr["p1"], pr["proc1"], pr["scan1"])
            d2 = fetch_plate_detections(pr["p2"], pr["proc2"], pr["scan2"])
        except Exception as err:
            print(f"  skip pair {pr['p1']}/{pr['p2']}: {err}", flush=True)
            continue

        # Check relative depth: keep Plate A as the shallower/equal plate so absence on B is physically decisive!
        if len(d1["ra"]) > len(d2["ra"]):
            d1, d2 = d2, d1
            pA, pB, scanA, archA = pr["p2"], pr["p1"], pr["scan2"], pr["a2"]
        else:
            pA, pB, scanA, archA = pr["p1"], pr["p2"], pr["scan1"], pr["a1"]

        depth_ratio = len(d2["ra"]) / max(len(d1["ra"]), 1)
        v1 = vectors(d1["ra"], d1["dec"])
        v2 = vectors(d2["ra"], d2["dec"])
        t1, t2 = cKDTree(v1), cKDTree(v2)

        # Verify mutual registration on bright stars (mag_auto < 40th percentile on A)
        bright_cut = np.nanpercentile(d1["mag_auto"], 40)
        b_mask = (d1["dist_edge"] >= EDGE) & (d1["mag_auto"] <= bright_cut)
        d12 = t2.query(v1, distance_upper_bound=chord(20.0))[0]
        b_hit_rate = float(np.mean(d12[b_mask] < chord(10.0)))

        # Compute interior overlap mask on Plate A: >= 85% of nearest 20 bright stars on A match B within 10",
        # AND nearest detection on B is not near B's edge (dist_edge_B >= 400).
        bright_idx = np.flatnonzero(b_mask)
        bt1 = cKDTree(v1[bright_idx])
        _, bnbrs = bt1.query(v1, k=min(20, len(bright_idx)))
        local_match_rate = np.mean(d12[bright_idx[bnbrs]] < chord(10.0), axis=1)
        nn_dist_b, nn_idx_b = t2.query(v1)
        inside_b = d2["dist_edge"][nn_idx_b] >= 400.0
        # Isolation on Plate A (> 20" from any other detection on A)
        iso_a = np.array([len(x) for x in t1.query_ball_point(v1, chord(20.0))]) == 1

        eligible = (d1["dist_edge"] >= EDGE) & inside_b & (local_match_rate >= 0.85) & iso_a & np.isfinite(d1["mag_auto"])
        # Physical truth:
        # - REAL source: counterpart on simultaneous independent Plate B within 8"
        # - PHYSICAL FLAW: NO detection on simultaneous Plate B within 20" (despite B being deeper/equal and locally aligned!)
        phys_real = eligible & (d12 < chord(8.0))
        phys_flaw = eligible & ~np.isfinite(d12)

        # Chance match rate at +60" shift
        v1_shift = vectors(d1["ra"][eligible], d1["dec"][eligible] + 60.0 / 3600.0)
        chance_real = float(np.mean(t2.query(v1_shift, distance_upper_bound=chord(8.0))[0] < chord(8.0))) if eligible.any() else np.nan

        if phys_flaw.sum() < 20 or phys_real.sum() < 200 or b_hit_rate < 0.75:
            print(f"  skip pair {pA}/{pB}: b_hit={b_hit_rate:.2f} real={phys_real.sum()} flaw={phys_flaw.sum()}", flush=True)
            continue

        # Sample up to 150 physical flaws + brightness-matched physical real sources + 60 faintest physical real sources
        flaw_idx = np.flatnonzero(phys_flaw)
        real_idx = np.flatnonzero(phys_real)
        flaw_take = rng.choice(flaw_idx, min(150, len(flaw_idx)), replace=False)

        # Match brightness distribution of flaw_take using 0.5-mag bins
        flaw_mags = d1["mag_auto"][flaw_take]
        real_mags = d1["mag_auto"][real_idx]
        real_take_list = []
        valid_flaw_mask = np.zeros(len(flaw_take), bool)
        for b in np.unique(np.floor(flaw_mags / 0.5).astype(int)):
            fm = np.floor(flaw_mags / 0.5).astype(int) == b
            rm = real_idx[np.floor(real_mags / 0.5).astype(int) == b]
            if len(rm) >= 5:
                valid_flaw_mask |= fm
                real_take_list.append(rng.choice(rm, min(int(fm.sum()), len(rm)), replace=False))
        flaw_take = flaw_take[valid_flaw_mask]
        if len(flaw_take) < 15 or not real_take_list:
            continue
        real_take = np.concatenate(real_take_list)
        # Also sample 60 faintest physically confirmed real sources (top 15% faintest mag_auto on A that STILL appear on B!)
        faint_cut = np.percentile(real_mags, 85)
        faint_pool = real_idx[real_mags >= faint_cut]
        faint_take = rng.choice(faint_pool, min(60, len(faint_pool)), replace=False)

        take_all = np.unique(np.concatenate([flaw_take, real_take, faint_take]))
        cuts = cut_selected_patches(scanA, d1["x_source"][take_all], d1["y_source"][take_all])
        # Score with both original normalize() (on this small batch) and deterministic fixed normalize()
        s_sec = np.mean([predict(m, normalize(cuts)) for m in models], axis=0)
        s_fix = np.mean([predict(m, normalize_fixed(cuts, floor=1.0)) for m in models], axis=0)
        pos_map = {int(k): i for i, k in enumerate(take_all)}

        def grab(idxs):
            ii = np.array([pos_map[int(k)] for k in idxs])
            return d1["model_prediction"][idxs], s_sec[ii], s_fix[ii], d1["mag_auto"][idxs]

        fa, fs, ff, fm = grab(flaw_take)
        ra, rs, rf, rm = grab(real_take)
        xa, xs, xf, xm = grab(faint_take)

        for dst, vals in ((all_flaw_scores, (fa, fs, ff, fm)), (all_star_scores, (ra, rs, rf, rm)), (all_faint_star_scores, (xa, xs, xf, xm))):
            dst["app"].append(vals[0]); dst["second"].append(vals[1]); dst["second_fixed"].append(vals[2]); dst["mag"].append(vals[3])

        rep = {
            "plate_A": pA, "plate_B": pB, "archive_A": archA,
            "depth_ratio_B_over_A": round(depth_ratio, 2),
            "bright_match_rate": round(b_hit_rate, 3),
            "chance_real_rate": round(chance_real, 4),
            "total_phys_flaws": int(phys_flaw.sum()),
            "sampled_flaws": int(len(flaw_take)),
            "sampled_stars": int(len(real_take)),
            "flaw_pass_app09": round(float(np.mean(fa >= 0.9)), 3),
            "flaw_pass_second_dev90": round(float(np.mean(fs >= limits["second"])), 3),
            "star_keep_app09": round(float(np.mean(ra >= 0.9)), 3),
            "star_keep_second_dev90": round(float(np.mean(rs >= limits["second"])), 3),
            "faint_real_keep_app09": round(float(np.mean(xa >= 0.9)), 3),
            "faint_real_keep_second_dev90": round(float(np.mean(xs >= limits["second"])), 3),
        }
        pair_reports.append(rep)
        print(f"  pair {pA}/{pB} (arch {archA}, B/A={rep['depth_ratio_B_over_A']}): "
              f"flaws pass app09={rep['flaw_pass_app09']:.3f} sec={rep['flaw_pass_second_dev90']:.3f} | "
              f"stars keep app09={rep['star_keep_app09']:.3f} sec={rep['star_keep_second_dev90']:.3f} | "
              f"faint-real keep app09={rep['faint_real_keep_app09']:.3f} sec={rep['faint_real_keep_second_dev90']:.3f}", flush=True)

    # Pooled summary on pure physical simultaneous-plate ground truth
    pooled = {}
    if pair_reports:
        fa, fs, ff = (np.concatenate(all_flaw_scores[k]) for k in ("app", "second", "second_fixed"))
        ra, rs, rf = (np.concatenate(all_star_scores[k]) for k in ("app", "second", "second_fixed"))
        xa, xs, xf = (np.concatenate(all_faint_star_scores[k]) for k in ("app", "second", "second_fixed"))
        t90_sec = float(np.percentile(rs, 10))
        t95_sec = float(np.percentile(rs, 5))
        t90_app = float(np.percentile(ra, 10))
        pooled = {
            "pairs_audited": len(pair_reports),
            "total_sampled_phys_flaws": int(len(fa)),
            "total_sampled_phys_stars": int(len(ra)),
            "total_sampled_faint_phys_stars": int(len(xa)),
            "at_fixed_limits": {
                "applause_09": {"star_keep": round(float(np.mean(ra >= 0.9)), 4), "flaw_pass": round(float(np.mean(fa >= 0.9)), 4), "faint_real_keep": round(float(np.mean(xa >= 0.9)), 4)},
                "applause_dev90": {"star_keep": round(float(np.mean(ra >= limits["filter"])), 4), "flaw_pass": round(float(np.mean(fa >= limits["filter"])), 4), "faint_real_keep": round(float(np.mean(xa >= limits["filter"])), 4)},
                "second_dev90": {"star_keep": round(float(np.mean(rs >= limits["second"])), 4), "flaw_pass": round(float(np.mean(fs >= limits["second"])), 4), "faint_real_keep": round(float(np.mean(xs >= limits["second"])), 4)},
                "second_fixed_norm_dev90": {"star_keep": round(float(np.mean(rf >= limits["second"])), 4), "flaw_pass": round(float(np.mean(ff >= limits["second"])), 4), "faint_real_keep": round(float(np.mean(xf >= limits["second"])), 4)},
            },
            "at_exact_matched_physical_star_recall": {
                "applause_flaw_pass_at_90pct_stars": round(float(np.mean(fa >= t90_app)), 4),
                "second_flaw_pass_at_90pct_stars": round(float(np.mean(fs >= t90_sec)), 4),
                "second_flaw_pass_at_95pct_stars": round(float(np.mean(fs >= t95_sec)), 4),
            },
        }
    return {"pooled": pooled, "pairs": pair_reports}


if __name__ == "__main__":
    t0 = time.time()
    torch.set_num_threads(4)
    limits = json.loads((Path(__file__).parent / "results" / "limits.json").read_text())["limits"]
    models = load_models("second")

    inv, bamberg_pairs = inventory_archives()
    sim = audit_simultaneous_pairs(bamberg_pairs, models, limits, max_pairs=10)
    out = {"inventory": inv, "simultaneous_physical_audit": sim, "elapsed_seconds": round(time.time() - t0, 1)}
    dest = Path(__file__).parent / "results" / "audit_round_zero_inventory_and_sim.json"
    dest.write_text(json.dumps(out, indent=1))
    print("\n=== POOLED SIMULTANEOUS-PAIR PHYSICAL AUDIT ===")
    print(json.dumps(sim["pooled"], indent=2), flush=True)
    print(f"Done in {out['elapsed_seconds']} s -> {dest}", flush=True)

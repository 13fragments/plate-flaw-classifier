"""Phase 3 Confirmation B: single-use moving-object test on 450 fresh Bamberg ecliptic plates.

Stratifies SkyBoT-matched isolated asteroids into:
  - static_like (trail_px < 1.5): primary recall confirmation for Specialist #1
  - trailed (trail_px >= 1.5): diagnostic boundary for a future moving-object specialist

Every plate with >=1 matched asteroid streams the full FITS scan in RAM to compute:
  - exact 6x6x5 subpixel-registered local PSF grid (zero shortcut)
  - exact 9 plate-relative local-PSF z-scores
  - exact legacy 20k-chunk normalize() frozen_second scores (zero batch drift)
"""
import gc
import json
import random
import shutil
import time
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from math import asin, cos, degrees, hypot, radians, sin
from pathlib import Path

import numpy as np
import torch

from build_phase1_data import fetch_plate_det, score_frozen_full_plate, tap_query_ok
from cut_patches import EDGE, HALF, read_scan
from data_set import DATA
from eval_phase1 import RESULTS_DIR, load_phase1_models, train_tabular_baselines
from eval_phase2 import load_phase2_models
from preprocessing import build_plate_psf_grid, compute_local_psf_features, normalize_patch_i8, plate_grid_coords
from test_round_two import load_models as load_legacy_models
from train_phase1 import OUT_ROOT, predict_norm
from train_phase2 import make_3ch_batch

OBSERVER = {203: "074", 204: "474", 205: "839"}
SKYBOT = "https://ssp.imcce.fr/webservices/skybot/api/conesearch.php"
GAIA_MIRRORS = (
    ("https://gea.esac.esa.int/tap-server/tap/sync", "gaiadr3.gaia_source", False),
    ("https://dc.g-vo.org/tap/sync", "gaia.dr3lite", True),
    ("https://datalab.noirlab.edu/tap/sync", "gaia_dr3.gaia_source", False),
)
SHIFTS = [(60, 0), (-60, 0), (0, 60), (0, -60), (90, 90), (-90, 90), (90, -90), (-90, -90)]
MATCH_ARCSEC = 10.0
ALONE_ARCSEC = 20.0
FAINT_V = 14.5
N_PLATES = 450
SEED = 20261217

LOCKED_P2_THR = 0.3446      # dev_expanded iso20 dev-93% (primary locked)
P2_DEV90_THR = 0.70782      # dev_expanded iso20 dev-90% (reference)
P1_DEV90_THR = 0.35088      # dev_expanded iso20 dev-90%
SEC_DEV90_THR = 0.30764     # dev_expanded iso20 dev-90%
SEC_LEGACY_THR = 0.283095   # Round 3 legacy development-90%
GBDT_PSF_THR = -0.06614     # dev_expanded iso20 dev-90%


def fetch_url(address, data=None, timeout=180):
    headers = {"User-Agent": "research-client"}
    err = None
    for attempt in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(address, data, headers), timeout=timeout) as reply:
                return reply.read()
        except OSError as failure:
            err = failure
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"{address[:90]}: {err}")


def ecliptic_latitude(ra, dec):
    tilt = radians(23.44)
    return degrees(asin(sin(radians(dec)) * cos(tilt) - cos(radians(dec)) * sin(tilt) * sin(radians(ra))))


def ang_sep_deg(ra1, dec1, ra2, dec2):
    a1, d1, a2, d2 = map(radians, (ra1, dec1, ra2, dec2))
    x = sin((d2 - d1) / 2) ** 2 + cos(d1) * cos(d2) * sin((a2 - a1) / 2) ** 2
    return degrees(2 * asin(min(1.0, x ** 0.5)))


def collect_used_plates_and_train_centers():
    used = set()
    flds = json.loads((DATA / "fields.json").read_text())
    for f in flds.values():
        used.update(f["images"])
        used.update(f["reference"])
    used.update(r["plate"] for r in json.loads((DATA / "asteroid_rows.json").read_text()))
    used.update(p["plate"] for p in json.loads((Path(__file__).parent / "inputs" / "asteroids_round_three.json").read_text())["plates"])

    # Also exclude any image plates already built in dev_expanded / round1_train_add / sealed_confirm_a_bamberg
    for split in ("dev_expanded", "round1_train_add", "sealed_confirm_a_bamberg"):
        folder = OUT_ROOT / "fields" / split
        if folder.exists():
            for path in folder.glob("*.npz"):
                z = np.load(path, allow_pickle=False)
                used.update(str(p) for p in z["plate_ids"])

    # All 22 training field centers (train_a..h + round1_train_add)
    train_centers = [(f["center"][0] * 15 + 0.4, f["center"][1]) for n, f in flds.items() if n.startswith("train")]
    parts = json.loads((Path(__file__).parent / "inputs" / "round0_partitions.json").read_text())
    for spec in parts["round1_train_add"]:
        train_centers.append((spec["center"][0] * 15 + 0.4, spec["center"][1]))
    return used, train_centers


def freeze_confirm_b_manifest():
    manifest_path = Path(__file__).parent / "inputs" / "confirm_b_plates.json"
    if manifest_path.exists():
        return json.loads(manifest_path.read_text())["plates"]

    used, train_centers = collect_used_plates_and_train_centers()
    pool = []
    for arch in (203, 204, 205):
        p_rows = tap_query_ok(f"SELECT plate_id, prism, grating, numexp FROM applause_dr4.plate WHERE archive_id={arch}")
        direct = {r[0] for r in p_rows if (r[1] in ("", None)) and (r[2] in ("", None)) and (r[3] in ("1", "1.0", "", None))}
        e_rows = tap_query_ok(f"SELECT plate_id, jd_mid, exptime FROM applause_dr4.exposure WHERE archive_id={arch}")
        exp_by_p = {}
        ecnt = Counter()
        for pid, jd, expt in e_rows:
            ecnt[pid] += 1
            exp_by_p[pid] = (jd, expt)
        s_rows = tap_query_ok(
            f"SELECT plate_id, process_id, scan_id, ra_icrs, dec_icrs, pixel_scale "
            f"FROM applause_dr4.solution WHERE archive_id={arch} AND solution_num=1"
        )
        sol = {}
        for r in s_rows:
            if r[0] not in sol or int(r[1]) > int(sol[r[0]][1]):
                sol[r[0]] = r
        for pid, sr in sol.items():
            if pid not in direct or ecnt[pid] != 1 or pid in used:
                continue
            jd, expt = exp_by_p[pid]
            if not (jd and expt and sr[3] and sr[4]):
                continue
            ra, dec, jd_f, expt_f = float(sr[3]), float(sr[4]), float(jd), float(expt)
            scale = float(sr[5]) if sr[5] else 3.55
            if expt_f <= 0 or abs(ecliptic_latitude(ra, dec)) >= 5.0:
                continue
            if any(ang_sep_deg(ra, dec, ta, td) < 10.0 for ta, td in train_centers):
                continue
            pool.append({"plate": pid, "archive": arch, "scan_id": int(sr[2]), "ra": ra, "dec": dec,
                         "jd_mid": jd_f, "exptime": expt_f, "pixel_scale": scale})

    by_arch = {a: sorted([p for p in pool if p["archive"] == a], key=lambda x: x["plate"]) for a in (203, 204, 205)}
    rng = random.Random(SEED)
    for a in by_arch:
        rng.shuffle(by_arch[a])
    # Include all unused Argentina (205) ecliptic plates + balanced 203 and 204 up to 450
    chosen = list(by_arch[205])
    rem = N_PLATES - len(chosen)
    n204 = min(len(by_arch[204]), rem // 2)
    n203 = min(len(by_arch[203]), rem - n204)
    chosen += by_arch[204][:n204] + by_arch[203][:n203]
    if len(chosen) < N_PLATES:
        extras = by_arch[204][n204:] + by_arch[203][n203:]
        chosen += extras[:N_PLATES - len(chosen)]
    chosen = sorted(chosen, key=lambda x: (x["archive"], x["plate"]))

    payload = {
        "seed": SEED,
        "total_unused_pool": len(pool),
        "pool_by_archive": {str(a): len(by_arch[a]) for a in (203, 204, 205)},
        "selected_by_archive": {str(a): sum(p["archive"] == a for p in chosen) for a in (203, 204, 205)},
        "plates": chosen,
    }
    manifest_path.write_text(json.dumps(payload, indent=1))
    print(f"Froze Confirm B manifest -> {manifest_path} ({len(chosen)} plates: {payload['selected_by_archive']})", flush=True)
    return chosen


def query_skybot_with_rates(jd, ra, dec, observer):
    """Query SkyBoT -output=all returning list of dicts with position, V, and angular rate."""
    values = {
        "-ep": f"{jd:.5f}", "-ra": f"{ra:.4f}", "-dec": f"{dec:.4f}", "-rd": 6.0,
        "-mime": "text", "-output": "all", "-loc": observer, "-filter": 120, "-objFilter": 100,
    }
    text = fetch_url(SKYBOT + "?" + urllib.parse.urlencode(values)).decode("utf-8", "replace")
    rows = []
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        part = [p.strip() for p in line.split("|")]
        if len(part) < 10:
            continue
        try:
            mv = float(part[5])
            err = float(part[6])
            if mv > FAINT_V or err >= 5.0:
                continue
            h, m, s = map(float, part[2].split())
            dd, dm, ds = map(float, part[3].lstrip("+-").split())
            ra_deg = 15.0 * (h + m / 60.0 + s / 3600.0)
            dec_deg = (-1.0 if part[3].startswith("-") else 1.0) * (dd + dm / 60.0 + ds / 3600.0)
            dra = float(part[8])   # arcsec/h
            ddec = float(part[9])  # arcsec/h
            rows.append({
                "name": part[1], "class": part[4], "ra": ra_deg, "dec": dec_deg, "V": mv,
                "err_arcsec": err, "dra_arcsec_h": dra, "ddec_arcsec_h": ddec,
                "rate_arcsec_h": hypot(dra, ddec),
            })
        except ValueError:
            continue
    return rows


def query_gaia_near(places):
    if not places:
        return []
    out = []
    for i in range(0, len(places), 25):
        chunk = places[i:i + 25]
        body_text = None
        for attempt in range(6):
            url, tbl, use_icrs = GAIA_MIRRORS[attempt % len(GAIA_MIRRORS)]
            if use_icrs:
                near = " OR ".join(f"1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{a:.6f},{b:.6f},0.05))" for a, b in chunk)
            else:
                boxes = []
                for a, b in chunk:
                    da = 0.06 / max(cos(radians(b)), 0.1)
                    if a - da < 0:
                        ra_cond = f"(ra >= {360 + a - da:.6f} OR ra <= {a + da:.6f})"
                    elif a + da > 360:
                        ra_cond = f"(ra >= {a - da:.6f} OR ra <= {a + da - 360:.6f})"
                    else:
                        ra_cond = f"ra BETWEEN {a - da:.6f} AND {a + da:.6f}"
                    boxes.append(f"(dec BETWEEN {b - 0.06:.6f} AND {b + 0.06:.6f} AND {ra_cond})")
                near = " OR ".join(boxes)
            sql = f"SELECT ra, dec FROM {tbl} WHERE ({near}) AND phot_g_mean_mag<15.5"
            data = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": sql}).encode()
            try:
                req = urllib.request.Request(url, data, {"User-Agent": "research-client"})
                with urllib.request.urlopen(req, timeout=120) as rep:
                    cand = rep.read().decode("utf-8", "replace")
                if cand.startswith("ra,") or cand.startswith('"ra",'):
                    body_text = cand
                    break
            except OSError:
                pass
            time.sleep(3 * (attempt + 1))
        if body_text is None:
            raise RuntimeError("All Gaia TAP mirrors failed for cone query")
        for line in body_text.splitlines()[1:]:
            if "," in line:
                a, b = line.split(",")[:2]
                out.append((float(a), float(b)))
    return out


def match_plate_skybot(pinfo, cache_dir):
    """Stage 1 (parallel I/O): query SkyBoT + Gaia + detections, return matched indices without downloading FITS yet."""
    cfile = cache_dir / f"{pinfo['plate']}_meta.json"
    if cfile.exists():
        return json.loads(cfile.read_text())

    plate = pinfo["plate"]
    rec = {"plate": plate, "archive": pinfo["archive"], "exptime": pinfo["exptime"],
           "pixel_scale": pinfo["pixel_scale"], "known": 0, "alone": 0, "trials": 0, "chance": 0, "matched": []}
    try:
        known = query_skybot_with_rates(pinfo["jd_mid"], pinfo["ra"], pinfo["dec"], OBSERVER[pinfo["archive"]])
        rec["known"] = len(known)
        if not known:
            cfile.write_text(json.dumps(rec))
            return rec
        d = fetch_plate_det(plate, full=True)
        if d is None:
            rec["failed"] = "det_none"
            cfile.write_text(json.dumps(rec))
            return rec
        sky = query_gaia_near([(k["ra"], k["dec"]) for k in known])
        for ast in known:
            a, b = ast["ra"], ast["dec"]
            x = (d["ra"] - a) * cos(radians(b)) * 3600.0
            y = (d["dec"] - b) * 3600.0

            def look(dx, dy):
                free = all(hypot((s[0] - a) * cos(radians(b)) * 3600.0 - dx, (s[1] - b) * 3600.0 - dy) > ALONE_ARCSEC for s in sky)
                dist = np.hypot(x - dx, y - dy)
                k = int(np.argmin(dist))
                return free, (k, float(dist[k])) if (dist[k] < MATCH_ARCSEC and d["dist_edge"][k] >= EDGE and np.isfinite(d["mag_auto"][k])) else None

            for sx, sy in SHIFTS:
                free, hit = look(sx, sy)
                rec["trials"] += int(free)
                rec["chance"] += int(free and hit is not None)
            free, hit = look(0.0, 0.0)
            rec["alone"] += int(free)
            if not free or hit is None:
                continue
            k, sep = hit
            trail_px = (ast["rate_arcsec_h"] * pinfo["exptime"] / 3600.0) / max(pinfo["pixel_scale"], 0.1)
            rec["matched"].append({
                **ast,
                "det_idx": int(k),
                "source_id": int(d["id"][k]),
                "match_sep_arcsec": round(sep, 3),
                "trail_px": round(trail_px, 3),
                "static_like": bool(trail_px < 1.5),
                "mag_auto": round(float(d["mag_auto"][k]), 3),
                "applause": float(d["model_prediction"][k]),
            })
        # Cache compact detection table ONLY for plates that actually have >=1 matched asteroid!
        if rec["matched"]:
            np.savez_compressed(cache_dir / f"{plate}_det.npz", **d)
        cfile.write_text(json.dumps(rec))
    except Exception as err:
        rec["failed"] = repr(err)[:160]
    return rec


def fetch_scan_urls_batched(with_hits, cache_dir):
    """Fetch all needed scan_id -> filename_scan URLs in one batched TAP query and cache them."""
    ufile = cache_dir / "scan_urls.json"
    urls = json.loads(ufile.read_text()) if ufile.exists() else {}
    needed = []
    for rec in with_hits:
        plate = rec["plate"]
        if (cache_dir / f"{plate}_scored.json").exists():
            continue
        det_path = cache_dir / f"{plate}_det.npz"
        if not det_path.exists():
            continue
        sid = str(int(np.load(det_path, allow_pickle=False)["scan"]))
        if sid not in urls:
            needed.append(sid)
    needed = sorted(set(needed))
    if needed:
        for i in range(0, len(needed), 150):
            chunk = needed[i:i + 150]
            rows = tap_query_ok(f"SELECT scan_id, filename_scan FROM applause_dr4.scan WHERE scan_id IN ({','.join(chunk)})")
            for sid, fname in rows:
                urls[str(int(sid))] = fname
        ufile.write_text(json.dumps(urls, indent=1))
    return urls


def score_matched_plate(rec, cache_dir, scan_urls, models_first, models_second, m_p1, m_p2, gbdt_psf):
    """Stage 2: stream full FITS scan in RAM once to compute exact 6x6x5 PSF grid, z9, and all model scores."""
    sfile = cache_dir / f"{rec['plate']}_scored.json"
    if sfile.exists():
        return json.loads(sfile.read_text())

    free_mb = shutil.disk_usage(OUT_ROOT).free / 1e6
    if free_mb < 250:
        raise RuntimeError(f"Low disk on {OUT_ROOT}: {free_mb:.0f} MB free")

    plate = rec["plate"]
    d = dict(np.load(cache_dir / f"{plate}_det.npz", allow_pickle=False))
    scan_id = str(int(d["scan"]))
    address = scan_urls[scan_id]
    image = read_scan(address)
    h_img, w_img = image.shape

    col = np.rint(d["x_source"]).astype(int) - 1
    row = np.rint(d["y_source"]).astype(int) - 1
    in_bounds = (d["dist_edge"] >= EDGE) & (col >= HALF) & (row >= HALF) & (col < w_img - HALF) & (row < h_img - HALF)

    valid_rows = [m for m in rec["matched"] if in_bounds[m["det_idx"]]]
    if not valid_rows:
        del image
        out = {"plate": plate, "archive": rec["archive"], "rows": []}
        sfile.write_text(json.dumps(out))
        return out

    take = np.array([m["det_idx"] for m in valid_rows], dtype=int)
    cuts = np.empty((len(take), 2 * HALF, 2 * HALF), dtype="uint16")
    for i, k in enumerate(take):
        cuts[i] = image[row[k] - HALF:row[k] + HALF, col[k] - HALF:col[k] + HALF].astype("int32") + 32768

    # Exact inference-authentic full-plate 6x6x5 PSF grid + local-PSF features
    grid_i8, _ = build_plate_psf_grid(image, d)
    _, psf_f = compute_local_psf_features(d, take)
    gy, gx, mb = plate_grid_coords(d["x_source"][take], d["y_source"][take], d["mag_auto"][take], w_img, h_img)

    # Exact legacy full-plate 20k-chunk normalize() for frozen_first / frozen_second
    idx_all = np.flatnonzero(in_bounds)
    s_first_all, s_sec_all, s_seeds_all = score_frozen_full_plate(image, d, idx_all, models_first, models_second)
    pos_in_all = np.searchsorted(idx_all, take)
    assert np.array_equal(idx_all[pos_in_all], take)
    del image
    gc.collect()

    # Score Phase 1, Phase 2 (fused), and local-PSF GBDT
    cuts_i8 = normalize_patch_i8(cuts)
    cuts_f = cuts_i8.astype("float32") / 16.0
    p1_preds = [predict_norm(m, cuts_f) for m in m_p1]
    s_p1 = np.mean(p1_preds, axis=0)

    refs_i8 = grid_i8[gy, gx, mb]
    z9 = np.clip(np.nan_to_num(psf_f[:, 13:22], nan=0.0), -15.0, 15.0).astype("float32") / 5.0
    xb = make_3ch_batch(cuts_i8, refs_i8).to(memory_format=torch.channels_last)
    zb = torch.from_numpy(z9)
    with torch.inference_mode():
        p2_preds = [m(xb, zb).numpy() for m in m_p2]
    s_p2 = np.mean(p2_preds, axis=0)
    s_gbdt = gbdt_psf.decision_function(psf_f)

    scored = []
    for i, m in enumerate(valid_rows):
        scored.append({
            **m,
            "plate": plate,
            "archive": rec["archive"],
            "exptime": rec["exptime"],
            "pixel_scale": rec["pixel_scale"],
            "frozen_first": round(float(s_first_all[pos_in_all[i]]), 5),
            "frozen_second": round(float(s_sec_all[pos_in_all[i]]), 5),
            "gbdt_local_psf": round(float(s_gbdt[i]), 5),
            "phase1_full": round(float(s_p1[i]), 5),
            "phase2_plate_aware": round(float(s_p2[i]), 5),
            "phase2_seeds": [round(float(p2_preds[sd][i]), 5) for sd in range(3)],
        })
    # Remove temporary full-plate detection cache after scoring to keep disk tiny
    det_path = cache_dir / f"{plate}_det.npz"
    if det_path.exists():
        det_path.unlink()
    out = {"plate": plate, "archive": rec["archive"], "rows": scored}
    sfile.write_text(json.dumps(out))
    return out


def summarize_subset(rows, label):
    n = len(rows)
    if n == 0:
        return {"label": label, "n": 0}
    plates = sorted({r["plate"] for r in rows})
    p_idx = {p: i for i, p in enumerate(plates)}
    n_p = len(plates)
    counts = {
        "applause_09": np.zeros(n_p),
        "gbdt_local_psf": np.zeros(n_p),
        "frozen_second_dev90": np.zeros(n_p),
        "frozen_second_0283": np.zeros(n_p),
        "phase1_full_dev90": np.zeros(n_p),
        "phase2_dev90_ref": np.zeros(n_p),
        "phase2_locked_03446": np.zeros(n_p),
        "total": np.zeros(n_p),
    }
    for r in rows:
        pi = p_idx[r["plate"]]
        counts["total"][pi] += 1
        counts["applause_09"][pi] += int(r["applause"] >= 0.9)
        counts["gbdt_local_psf"][pi] += int(r["gbdt_local_psf"] >= GBDT_PSF_THR)
        counts["frozen_second_dev90"][pi] += int(r["frozen_second"] >= SEC_DEV90_THR)
        counts["frozen_second_0283"][pi] += int(r["frozen_second"] >= SEC_LEGACY_THR)
        counts["phase1_full_dev90"][pi] += int(r["phase1_full"] >= P1_DEV90_THR)
        counts["phase2_dev90_ref"][pi] += int(r["phase2_plate_aware"] >= P2_DEV90_THR)
        counts["phase2_locked_03446"][pi] += int(r["phase2_plate_aware"] >= LOCKED_P2_THR)

    rates = {k: {"kept": int(v.sum()), "rate": round(float(v.sum() / n), 4)} for k, v in counts.items() if k != "total"}

    rng = np.random.default_rng(0)
    draws = rng.integers(0, n_p, (5000, n_p))
    den = np.maximum(counts["total"][draws].sum(axis=1), 1.0)
    diffs = {}
    for ref in ("frozen_second_dev90", "frozen_second_0283", "phase1_full_dev90", "applause_09"):
        d_boot = 100.0 * (counts["phase2_locked_03446"][draws].sum(axis=1) - counts[ref][draws].sum(axis=1)) / den
        d0 = 100.0 * float((counts["phase2_locked_03446"].sum() - counts[ref].sum()) / n)
        diffs[f"phase2_locked_minus_{ref}_pp"] = {
            "diff_pp": round(d0, 2),
            "ci95_by_plate_pp": [round(float(x), 2) for x in np.percentile(d_boot, (2.5, 97.5))],
            "lower_95_onesided_pp": round(float(np.percentile(d_boot, 5.0)), 2),
        }
    return {"label": label, "n": n, "n_plates": n_p, "kept": rates, "paired_diff_by_plate": diffs}


if __name__ == "__main__":
    torch.set_num_threads(4)
    t0 = time.time()
    cache_dir = OUT_ROOT / "confirm_b_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    plates = freeze_confirm_b_manifest()
    print(f"Stage 1: SkyBoT + Gaia + detection matching across {len(plates)} plates...", flush=True)
    meta_records = []
    for start in range(0, len(plates), 25):
        chunk = plates[start:start + 25]
        with ThreadPoolExecutor(5) as pool:
            res = list(pool.map(lambda p: match_plate_skybot(p, cache_dir), chunk))
        meta_records.extend(res)
        n_found = sum(len(r["matched"]) for r in meta_records)
        n_stat = sum(sum(1 for m in r["matched"] if m["static_like"]) for r in meta_records)
        n_fail = sum("failed" in r for r in meta_records)
        print(f"  matched {len(meta_records):3d}/{len(plates)} plates | asteroids={n_found} (static_like={n_stat}) failed={n_fail}", flush=True)

    with_hits = [r for r in meta_records if r["matched"]]
    print(f"\nStage 2: batch-fetching scan URLs & streaming full FITS scans for {len(with_hits)} plates...", flush=True)
    scan_urls = fetch_scan_urls_batched(with_hits, cache_dir)
    models_first = load_legacy_models("first")
    models_second = load_legacy_models("second")
    m_p1 = load_phase1_models("full")
    m_p2 = load_phase2_models(fuse=True)
    _, gbdt_psf = train_tabular_baselines(["legacy_train", "round1_train_add"])
    gc.collect()

    all_rows = []
    scan_failed = 0
    for idx, rec in enumerate(with_hits, 1):
        try:
            res = score_matched_plate(rec, cache_dir, scan_urls, models_first, models_second, m_p1, m_p2, gbdt_psf)
            all_rows.extend(res["rows"])
        except Exception as err:
            scan_failed += 1
            print(f"  [warn] scan failed plate {rec['plate']}: {repr(err)[:120]}", flush=True)
        if idx % 20 == 0 or idx == len(with_hits):
            print(f"  scored {idx:3d}/{len(with_hits)} plates | total asteroids={len(all_rows)} scan_failed={scan_failed} ({time.time()-t0:.0f}s)", flush=True)

    static_rows = [r for r in all_rows if r["static_like"]]
    trailed_rows = [r for r in all_rows if not r["static_like"]]
    trials = sum(r["trials"] for r in meta_records)
    chances = sum(r["chance"] for r in meta_records)

    sum_static = summarize_subset(static_rows, "static_like_lt_1.5px")
    sum_trailed = summarize_subset(trailed_rows, "trailed_ge_1.5px")
    sum_all = summarize_subset(all_rows, "all_matched")

    by_station = {str(st): summarize_subset([r for r in static_rows if r["archive"] == st], f"static_station_{st}") for st in (203, 204, 205)}
    by_mag = {
        "V_lt_13": summarize_subset([r for r in static_rows if r["V"] < 13.0], "static_V<13"),
        "V_13_to_14": summarize_subset([r for r in static_rows if 13.0 <= r["V"] < 14.0], "static_13<=V<14"),
        "V_14_to_14.5": summarize_subset([r for r in static_rows if r["V"] >= 14.0], "static_14<=V<=14.5"),
    }

    checks = {}
    if sum_static["n"] > 0:
        d_dev90 = sum_static["paired_diff_by_plate"]["phase2_locked_minus_frozen_second_dev90_pp"]["lower_95_onesided_pp"]
        d_0283 = sum_static["paired_diff_by_plate"]["phase2_locked_minus_frozen_second_0283_pp"]["lower_95_onesided_pp"]
        checks = {
            "static_lower95_vs_second_dev90_gt_minus3pp": d_dev90 > -3.0,
            "static_lower95_vs_second_0283_gt_minus3pp": d_0283 > -3.0,
        }

    out = {
        "locked_candidate": "phase2_plate_aware",
        "locked_threshold": LOCKED_P2_THR,
        "plates_queried": len(meta_records),
        "plates_with_matches": len(with_hits),
        "plates_scan_failed": scan_failed,
        "shifted_trials": trials,
        "shifted_chance_matches": chances,
        "chance_rate": round(chances / max(trials, 1), 5),
        "static_like_primary": sum_static,
        "trailed_diagnostic": sum_trailed,
        "pooled_all": sum_all,
        "static_by_station": by_station,
        "static_by_V": by_mag,
        "preregistered_checks": checks,
        "confirm_b_passed": bool(checks) and all(checks.values()),
        "rows": all_rows,
        "elapsed_seconds": round(time.time() - t0, 1),
    }

    dest = RESULTS_DIR / "phase3_confirm_b_asteroids.json"
    dest.write_text(json.dumps(out, indent=1))
    print("\n=== CONFIRMATION B SUMMARY ===")
    for blk in (sum_static, sum_trailed, sum_all):
        print(f"  {blk['label']:24s} (n={blk['n']}, plates={blk.get('n_plates', 0)}):", json.dumps(blk.get("kept", {})))
        if "paired_diff_by_plate" in blk:
            print("    paired diffs:", json.dumps(blk["paired_diff_by_plate"]))
    print("  Chance rate:", f"{chances}/{trials} ({out['chance_rate']:.5f})")
    print("  Preregistered checks:", checks, "-> PASSED=" + str(out["confirm_b_passed"]))
    print(f"Saved -> {dest}", flush=True)

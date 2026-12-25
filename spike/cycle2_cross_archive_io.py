"""Reusable Cycle 2 cross-archive TAP, Gaia HEALPix, manifest, and memmap scan I/O."""

from __future__ import annotations

import csv
import gc
import gzip
import http.client
import io
import json
import math
import re
import shutil
import time
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
from astropy_healpix import HEALPix
from scipy.spatial import cKDTree

from build_phase1_data import COLUMNS, OUT_ROOT, fetch_sources_paged, tap_query_ok

ROOT = Path(__file__).resolve().parent.parent
RESULTS = Path(__file__).resolve().parent / "results"
INPUTS = Path(__file__).resolve().parent / "inputs"
C2_DIR = OUT_ROOT / "cycle2"
META_DIR = C2_DIR / "meta"
GAIA_DIR = C2_DIR / "gaia_hp"
AUDIT_DIR = C2_DIR / "audit_npz_v2"
DET_CACHE = C2_DIR / "det_cache_v2"
FIELD_REP_DIR = C2_DIR / "field_reports_v2"
MODEL_DIR = C2_DIR / "models"
TMP_FITS = C2_DIR / "tmp_scan.fits"

AUDIT_ARCHIVES = [
    (208, "Bamberg North", False),
    (101, "Hamburg Lippert", False),
    (103, "Hamburg 1m-Spiegel", True),
    (106, "Hamburg AG", False),
    (102, "Hamburg Grosser Schmidt", True),
]


def safe_float(val) -> float | None:
    if val in ("", None, "None", "nan", "NaN"):
        return None
    try:
        v = float(val)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def chord(arcsec: float) -> float:
    return 2.0 * math.sin(math.radians(arcsec / 3600.0) / 2.0)


def unit_vecs(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    r = np.radians(ra_deg)
    d = np.radians(dec_deg)
    cd = np.cos(d)
    return np.column_stack([cd * np.cos(r), cd * np.sin(r), np.sin(d)])


def build_stage0b_manifest() -> dict:
    """Select 2 disjoint fields (1 dense, 1 sparse) x 2 image + 12 ref physical plates per archive."""
    manifest_path = INPUTS / "cycle2_stage0b_manifest.json"
    if manifest_path.exists():
        return json.loads(manifest_path.read_text())

    retired = []
    hb_c = json.loads((INPUTS / "confirm_c_hamburg_fields.json").read_text())
    for f in hb_c.get("fields", []):
        retired.append((f["ra"], f["dec"]))
    legacy = json.loads((ROOT / "spike" / "data" / "fields.json").read_text())
    for k, v in legacy.items():
        if k.startswith("test_"):
            retired.append((v["center"][0] * 15.0, float(v["center"][1])))
    parts = json.loads((INPUTS / "round0_partitions.json").read_text())
    for f in parts.get("sealed_confirm_a_bamberg", []):
        if isinstance(f, dict) and "center" in f:
            retired.append((f["center"][0] * 15.0, float(f["center"][1])))
    c_ret = SkyCoord(ra=[x[0] for x in retired] * u.deg, dec=[x[1] for x in retired] * u.deg)

    arch_plates = {}
    for aid, _name, _ in AUDIT_ARCHIVES:
        raw = json.loads((META_DIR / f"arch_{aid}_raw.json").read_text())
        p_ok = {}
        for r in raw["plate"]:
            pid = int(r[0])
            m = r[2].strip()
            pr, gr = r[3].strip().lower(), r[4].strip().lower()
            ne = safe_float(r[5])
            if pr in ("", "none", "0") and gr in ("", "none", "0") and m in ("", "1") and (ne is None or ne <= 1):
                p_ok[pid] = True
        exp_cnt = Counter()
        exp_map = {}
        for r in raw["exposure"]:
            pid = int(r[0])
            exp_cnt[pid] += 1
            exp_map[pid] = {"exptime": safe_float(r[2]), "year_mid": safe_float(r[4]) or 1950.0}
        cal_map = {(int(r[0]), int(r[1])): safe_float(r[4]) for r in raw["phot_calib"]}
        best_sol = {}
        for r in raw["solution"]:
            pid, proc, sid = int(r[0]), int(r[1]), int(r[2])
            if pid not in p_ok or exp_cnt[pid] != 1:
                continue
            ra, dec = safe_float(r[4]), safe_float(r[5])
            f1, f2 = safe_float(r[6]), safe_float(r[7])
            sc, dens, sig = safe_float(r[8]), safe_float(r[9]), safe_float(r[10])
            if None in (ra, dec, f1, f2, sc, dens) or f1 < 1.0 or f2 < 1.0:
                continue
            if pid not in best_sol or proc > best_sol[pid]["process_id"]:
                best_sol[pid] = {
                    "plate": pid, "archive": aid, "process_id": proc, "scan_id": sid,
                    "ra": ra, "dec": dec, "fov1": f1, "fov2": f2,
                    "pixel_scale": sc, "density": dens, "sigma": sig if sig is not None else 9.9,
                    "year_mid": exp_map[pid]["year_mid"], "exptime": exp_map[pid]["exptime"],
                    "faint_limit": cal_map.get((pid, proc)),
                }
        arch_plates[aid] = [p for p in best_sol.values() if p["faint_limit"] is not None]

    supp_pool = [p for a in (101, 208) for p in arch_plates[a] if p["faint_limit"] >= 13.5 and p["sigma"] <= 8.0]
    supp_tree = cKDTree(unit_vecs(np.array([p["ra"] for p in supp_pool]), np.array([p["dec"] for p in supp_pool])))

    manifest = {"created": "2026-12-22", "archives": {}}
    used_img_ids = set()
    for aid, name, prefer_deep in AUDIT_ARCHIVES:
        plist = list(arch_plates[aid])
        med_fov = float(np.median([min(p["fov1"], p["fov2"]) for p in plist]))
        med_scale = float(np.median([p["pixel_scale"] for p in plist]))
        plist = [p for p in plist if 0.5 * med_scale <= p["pixel_scale"] <= 1.8 * med_scale]

        c_p = SkyCoord(ra=[p["ra"] for p in plist] * u.deg, dec=[p["dec"] for p in plist] * u.deg)
        _, sep_ret, _ = c_p.match_to_catalog_sky(c_ret)
        min_ret_sep = 6.0 if med_fov < 5.0 else 10.0
        plist = [p for p, s in zip(plist, sep_ret.deg) if s >= min_ret_sep]

        r_clust = min(max(0.25 * med_fov, 0.45), 4.0)
        vecs = unit_vecs(np.array([p["ra"] for p in plist]), np.array([p["dec"] for p in plist]))
        tree = cKDTree(vecs)
        nb_lists = tree.query_ball_point(vecs, chord(r_clust * 3600.0))

        faint_vals = [p["faint_limit"] for p in plist]
        deep_cut = float(np.percentile(faint_vals, 55)) if prefer_deep else float(np.percentile(faint_vals, 25))
        sig_cut = float(np.percentile([p["sigma"] for p in plist], 85))

        candidates = []
        used_cross_refs = False
        for allow_cross in (False, True):
            for idx, nbs in enumerate(nb_lists):
                members = [plist[j] for j in nbs]
                if not allow_cross and len(members) < 16:
                    continue
                if allow_cross and len(members) < 2:
                    continue
                good_img = [m for m in members if m["sigma"] <= sig_cut and m["faint_limit"] >= deep_cut]
                if len(good_img) < 2:
                    continue
                if allow_cross:
                    snbs = supp_tree.query_ball_point(vecs[idx], chord(3.2 * 3600.0))
                    if len(snbs) < 14:
                        c_i = SkyCoord(ra=plist[idx]["ra"] * u.deg, dec=plist[idx]["dec"] * u.deg)
                        snbs = [
                            j for j in supp_tree.query_ball_point(vecs[idx], chord(8.0 * 3600.0))
                            if supp_pool[j]["archive"] == 208
                            or c_i.separation(SkyCoord(ra=supp_pool[j]["ra"] * u.deg, dec=supp_pool[j]["dec"] * u.deg)).deg <= 3.2
                        ]
                    ext_refs = [supp_pool[j] for j in snbs if supp_pool[j]["plate"] not in used_img_ids]
                    if len(members) - 2 + len(ext_refs) < 14:
                        continue
                else:
                    ext_refs = []
                med_dens = float(np.median([m["density"] for m in members]))
                med_flim = float(np.median([m["faint_limit"] for m in members]))
                candidates.append({
                    "idx": idx, "ra": plist[idx]["ra"], "dec": plist[idx]["dec"],
                    "n_plates": len(members) + len(ext_refs), "med_density": med_dens, "med_faint_limit": med_flim,
                    "members": members, "good_img": good_img, "ext_refs": ext_refs, "cross_ref_mode": allow_cross,
                })
            if len(candidates) >= 2:
                used_cross_refs = allow_cross
                break

        if not candidates:
            raise RuntimeError(f"No usable overlapping clusters found for archive {aid}")
        candidates.sort(key=lambda x: x["med_density"])
        min_sep_fields = max(2.0 * med_fov, 6.0)
        sparse_pool = [c for c in candidates[: max(len(candidates) // 3, 20)]]
        sparse = max(
            sparse_pool,
            key=lambda x: (x["med_faint_limit"] if prefer_deep else 0.0, min(x["n_plates"], 30), -x["med_density"]),
        )
        cs = SkyCoord(ra=sparse["ra"] * u.deg, dec=sparse["dec"] * u.deg)
        dense_pool = []
        for c in reversed(candidates):
            cd = SkyCoord(ra=c["ra"] * u.deg, dec=c["dec"] * u.deg)
            if cs.separation(cd).deg >= min_sep_fields:
                dense_pool.append(c)
            if len(dense_pool) >= max(len(candidates) // 3, 20):
                break
        if not dense_pool:
            for c in reversed(candidates):
                cd = SkyCoord(ra=c["ra"] * u.deg, dec=c["dec"] * u.deg)
                if cs.separation(cd).deg >= max(1.1 * med_fov, 3.0):
                    dense_pool.append(c)
        dense = max(
            dense_pool,
            key=lambda x: (x["med_faint_limit"] if prefer_deep else 0.0, min(x["n_plates"], 30), x["med_density"]),
        )

        chosen_fields = []
        for tag, fld in [("sparse", sparse), ("dense", dense)]:
            imgs = sorted(fld["good_img"], key=lambda m: (-(m["faint_limit"] if prefer_deep else 0.0), m["sigma"]))[:2]
            img_ids = {m["plate"] for m in imgs}
            used_img_ids |= img_ids
            same_refs = [m for m in fld["members"] if m["plate"] not in img_ids]
            ext_refs = [m for m in fld["ext_refs"] if m["plate"] not in img_ids and m["plate"] not in used_img_ids]
            same_refs.sort(key=lambda m: (-m["faint_limit"], m["sigma"]))
            ext_refs.sort(key=lambda m: (0 if m["archive"] == 101 else 1, -m["faint_limit"], m["sigma"]))
            refs = (same_refs + ext_refs)[:16]
            chosen_fields.append({
                "field_id": f"a{aid}_{tag}", "archive": aid, "archive_name": name, "density_tag": tag,
                "cross_archive_refs_used": fld["cross_ref_mode"],
                "ra": round(fld["ra"], 4), "dec": round(fld["dec"], 4), "fov_med_deg": round(med_fov, 2),
                "med_density": round(fld["med_density"], 1), "med_faint_limit": round(fld["med_faint_limit"], 2),
                "images": imgs, "refs": refs,
            })
        manifest["archives"][str(aid)] = chosen_fields
        print(
            f"Selected archive {aid} ({name}, cross_refs={used_cross_refs}): "
            + ", ".join(f"{f['field_id']} (dens={f['med_density']}, flim={f['med_faint_limit']}, {len(f['images'])}img+{len(f['refs'])}ref)" for f in chosen_fields),
            flush=True,
        )

    manifest_path.write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def fetch_plate_det_by_proc(plate: int, scan_id: int, full: bool) -> dict | None:
    """Fetch complete, overflow-checked detections for (plate_id, scan_id), resolving true process_id via applause_dr4.process."""
    DET_CACHE.mkdir(parents=True, exist_ok=True)
    tag = "full" if full else "pos"
    cpath = DET_CACHE / f"p{plate}_s{scan_id}_{tag}.npz"
    if cpath.exists():
        z = np.load(cpath, allow_pickle=False)
        out = {k: z[k] for k in z.files if k not in ("scan", "sigma", "pixel_scale")}
        out["scan"] = int(z["scan"])
        out["sigma"] = float(z["sigma"])
        out["pixel_scale"] = float(z["pixel_scale"])
        return out
    for retry in range(2):
        try:
            sol = tap_query_ok(
                f"SELECT scan_id, header_wcs, scamp_sigma_mean, pixel_scale "
                f"FROM applause_dr4.solution WHERE plate_id={plate} AND scan_id={scan_id} AND solution_num=1"
            )
            time.sleep(0.5)
            sol = [r for r in sol if "TPV" in r[1]]
            if not sol:
                return None
            scan, header, sigma, pscale = sol[0]
            # Always resolve source process_id from applause_dr4.process (archive 208 solution.process_id is off by +1!)
            prc = tap_query_ok(f"SELECT process_id FROM applause_dr4.process WHERE plate_id={plate} AND scan_id={scan_id}")
            time.sleep(0.5)
            if not prc:
                return None
            run = int(max(int(r[0]) for r in prc))
            first = 4 * 10 ** 13 + run * 10 ** 7
            chk = tap_query_ok(f"SELECT TOP 2 plate_id, scan_id FROM applause_dr4.source WHERE source_id BETWEEN {first + 1} AND {first + 1000}")
            if not chk or int(chk[0][0]) != plate or int(chk[0][1]) != scan_id:
                print(f"    OWNERSHIP MISMATCH plate={plate} scan={scan_id} proc={run}: got {chk}", flush=True)
                return None
            rows = fetch_sources_paged(first + 1, first + 9999999)
            time.sleep(0.8)
            if len(rows) < 500:
                return None
            table = np.array([[float(v) if v not in ("", None) else np.nan for v in r[1:]] for r in rows], dtype="float64")
            wcs = WCS(fits.Header.fromstring(header.replace("\\n", "\n"), sep="\n"))
            ra, dec = wcs.all_pix2world(table[:, 0], table[:, 1], 1)
            out = {
                "id": np.array([int(r[0]) for r in rows]),
                "ra": ra, "dec": dec, "scan": int(scan),
                "sigma": float(sigma) if sigma else np.nan,
                "pixel_scale": float(pscale) if pscale else np.nan,
            }
            if full:
                out |= {name: table[:, i] for i, name in enumerate(COLUMNS[1:])}
            save_d = {k: (np.array(v) if not isinstance(v, np.ndarray) else v) for k, v in out.items()}
            np.savez_compressed(cpath, **save_d)
            return out
        except ConnectionError:
            if retry == 0:
                print(f"    APPLAUSE slots busy on plate={plate}; waiting 30s politely...", flush=True)
                time.sleep(30)
                continue
            raise
        except Exception as exc:
            print(f"    det fetch failed plate={plate} scan={scan_id}: {repr(exc)[:140]}", flush=True)
            return None
    return None


def fetch_gaia_range_pm(lo_id: int, hi_id: int, g_max: float) -> np.ndarray:
    """Fetch Gaia DR3 (ra, dec, pmra, pmdec, g) for an indexed source_id range, bisecting if >= 90k rows."""
    esa = ("https://gea.esac.esa.int/tap-server/tap/sync", "gaiadr3.gaia_source", 90)
    gavo = ("https://dc.g-vo.org/tap/sync", "gaia.dr3lite", 60)
    noir = ("https://datalab.noirlab.edu/tap/sync", "gaia_dr3.gaia_source", 45)
    schedule = (esa, esa, esa, gavo, esa, noir, esa, esa, gavo, esa)
    raw_txt = None
    for attempt, (url, tbl, t_out) in enumerate(schedule):
        q = (
            f"SELECT ra, dec, pmra, pmdec, phot_g_mean_mag FROM {tbl} "
            f"WHERE source_id BETWEEN {lo_id} AND {hi_id} AND phot_g_mean_mag < {g_max:.2f}"
        )
        body = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "MAXREC": 3000000, "QUERY": q}).encode()
        try:
            req = urllib.request.Request(url, body, {"User-Agent": "plate-flaw-audit/1.0"})
            with urllib.request.urlopen(req, timeout=t_out) as rep:
                cand = rep.read()
            cand = gzip.decompress(cand) if cand[:2] == b"\x1f\x8b" else cand
            txt = cand.decode("utf-8", "replace")
            if txt.startswith("ra,") or txt.startswith('"ra",'):
                raw_txt = txt
                break
        except (OSError, http.client.HTTPException):
            pass
        time.sleep(min(30, 3 * (attempt + 1)))
    if raw_txt is None:
        raise RuntimeError(f"Gaia tile range {lo_id}..{hi_id} failed on all mirrors")
    reader = csv.reader(io.StringIO(raw_txt))
    next(reader)
    rows = []
    for r in reader:
        if len(r) < 5 or not r[0] or not r[1] or not r[4]:
            continue
        rows.append([
            float(r[0]), float(r[1]),
            float(r[2]) if r[2] else 0.0,
            float(r[3]) if r[3] else 0.0,
            float(r[4]),
        ])
    if len(rows) >= 90000 and hi_id - lo_id > 1000:
        mid = (lo_id + hi_id) // 2
        return np.concatenate([fetch_gaia_range_pm(lo_id, mid, g_max), fetch_gaia_range_pm(mid + 1, hi_id, g_max)], axis=0)
    return np.array(rows, dtype="float32") if rows else np.zeros((0, 5), dtype="float32")


def fetch_gaia_cone_pm(
    field_id: str, ra: float, dec: float, radius_deg: float, g_max: float,
    box_ra: tuple[float, float] | None = None, box_dec: tuple[float, float] | None = None,
) -> dict:
    """Fetch complete untruncated Gaia DR3 + PM over a field cone via indexed HEALPix tiles (cropped to footprint box)."""
    GAIA_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = GAIA_DIR / f"{field_id}_g{g_max:.1f}_crop.npz"
    if cache_path.exists():
        z = np.load(cache_path)
        return {k: z[k] for k in z.files}

    level = 4 if g_max <= 16.5 else 5
    nside = 2 ** level
    hp = HEALPix(nside=nside, order="nested")
    tile_size = (2 ** 35) * (4 ** (12 - level))
    tiles = [int(t) for t in hp.cone_search_lonlat(ra * u.deg, dec * u.deg, radius_deg * u.deg)]

    def crop_arr(arr: np.ndarray) -> np.ndarray:
        if len(arr) == 0 or box_dec is None or box_ra is None:
            return arr.astype("float32", copy=False)
        m = (arr[:, 1] >= box_dec[0]) & (arr[:, 1] <= box_dec[1])
        if box_ra[1] - box_ra[0] < 180.0:
            m &= (arr[:, 0] >= box_ra[0]) & (arr[:, 0] <= box_ra[1])
        return arr[m].astype("float32", copy=False)

    def get_one_tile(t: int) -> np.ndarray:
        tpath = GAIA_DIR / f"hp{nside}_{t}_g{g_max:.1f}.npz"
        if tpath.exists():
            arr = np.load(tpath)["arr"]
        else:
            arr = fetch_gaia_range_pm(t * tile_size, (t + 1) * tile_size - 1, g_max)
            np.savez_compressed(tpath, arr=arr.astype("float32", copy=False))
            time.sleep(0.5)
        return crop_arr(arr)

    chunks = [get_one_tile(t) for t in tiles]
    all_arr = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 5), dtype="float32")
    del chunks
    gc.collect()
    out = {"ra": all_arr[:, 0], "dec": all_arr[:, 1], "pmra": all_arr[:, 2], "pmdec": all_arr[:, 3], "g": all_arr[:, 4]}
    np.savez_compressed(cache_path, **out)
    print(f"    Gaia HEALPix {field_id} ({len(tiles)} nside={nside} tiles, r={radius_deg:.2f}°, G<{g_max:.1f}): {len(all_arr):,} cropped stars cached", flush=True)
    return out


def propagate_gaia(gaia: dict, year_mid: float) -> tuple[np.ndarray, np.ndarray]:
    """Propagate Gaia DR3 (epoch 2016.0) to plate epoch year_mid."""
    dt = year_mid - 2016.0
    pmra = np.clip(np.nan_to_num(gaia["pmra"], nan=0.0, posinf=0.0, neginf=0.0), -5000.0, 5000.0)
    pmdec = np.clip(np.nan_to_num(gaia["pmdec"], nan=0.0, posinf=0.0, neginf=0.0), -5000.0, 5000.0)
    ra = np.nan_to_num(gaia["ra"], nan=0.0)
    dec = np.nan_to_num(gaia["dec"], nan=0.0)
    cos_d = np.clip(np.cos(np.radians(dec)), 0.05, 1.0)
    ra_ep = (ra + pmra * dt / (3.6e6 * cos_d)) % 360.0
    dec_ep = np.clip(dec + pmdec * dt / 3.6e6, -90.0, 90.0)
    return ra_ep, dec_ep


def stream_scan_memmap(url: str) -> tuple[np.memmap, int, int, int]:
    """Stream FITS scan to reusable scratch file on /mnt/data and return (memmap, H, W, bzero)."""
    TMP_FITS.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "plate-flaw-audit/1.0"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=300) as rep, open(TMP_FITS, "wb") as fh:
                shutil.copyfileobj(rep, fh, length=1024 * 1024)
            break
        except OSError:
            time.sleep(10 * (attempt + 1))
    else:
        raise RuntimeError(f"Scan download failed: {url}")

    with open(TMP_FITS, "rb") as fh:
        hdr_bytes = fh.read(57600)
    header = hdr_bytes.decode("ascii", "replace")
    end = next(i for i in range(0, len(header), 80) if header[i:i + 80].strip() == "END")
    cards = "\n".join(header[i:i + 80] for i in range(0, end, 80))
    bitpix = int(re.search(r"^BITPIX\s*=\s*(-?\d+)", cards, re.M)[1])
    naxis1 = int(re.search(r"^NAXIS1\s*=\s*(-?\d+)", cards, re.M)[1])
    naxis2 = int(re.search(r"^NAXIS2\s*=\s*(-?\d+)", cards, re.M)[1])
    m_bz = re.search(r"^BZERO\s*=\s*(-?\d+(?:\.\d+)?)", cards, re.M)
    bzero = int(float(m_bz[1])) if m_bz else 0
    if bitpix != 16:
        raise RuntimeError(f"Unsupported BITPIX={bitpix} in {url}")
    offset = (end // 2880 + 1) * 2880
    mm = np.memmap(TMP_FITS, dtype=">i2", mode="r", offset=offset, shape=(naxis2, naxis1))
    return mm, naxis2, naxis1, bzero

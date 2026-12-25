"""Build Cycle 2 Track 1 Phase 1 catalog-only dataset across 203/204/205, 208, 101, 106, and 102.

Zero FITS scan downloads. Uses one serial APPLAUSE TAP queue, resolves process_id via
applause_dr4.process with (plate_id, scan_id) ownership checks, computes true Gaia->plate
6x6 astrometric cell screening, keeps STAR/FLAW/OPEN counts + inverse sampling weights,
and caches uniform label-free unsupervised anchor features per plate for plate adaptation.
"""

from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
from scipy.spatial import cKDTree

from build_phase1_data import OPEN, OUT_ROOT, tap_query_ok
from cycle2_cross_archive_io import (
    C2_DIR,
    DET_CACHE,
    INPUTS,
    RESULTS,
    chord,
    fetch_gaia_cone_pm,
    propagate_gaia,
    unit_vecs,
)
from data_set import FLAW, STAR
from features_t2 import T2_SOURCE_COLS, compute_t2_features
from preprocessing import compute_local_psf_features

T1_DIR = C2_DIR / "t1_phase1"
DET_T2_DIR = T1_DIR / "det_t2"
DET_POS_DIR = T1_DIR / "det_pos"
FIELD_OUT_DIR = T1_DIR / "fields"
POS_COLS = ["source_id", "x_source", "y_source"]


def _fetch_cols_paged(cols: list[str], lo_id: int, hi_id: int) -> list[list[str]]:
    sql = f"SELECT r.{', r.'.join(cols)} FROM applause_dr4.source AS r WHERE r.source_id BETWEEN {lo_id} AND {hi_id}"
    try:
        return tap_query_ok(sql)
    except OverflowError:
        mid = (lo_id + hi_id) // 2
        return _fetch_cols_paged(cols, lo_id, mid) + _fetch_cols_paged(cols, mid + 1, hi_id)


def fetch_plate_catalog(plate: int, scan_id: int | None, full_t2: bool) -> dict | None:
    """Fetch complete, ownership-verified catalog for a plate (39 cols if full_t2, else 3 pos cols)."""
    if not full_t2 and scan_id is not None:
        # Reuse Stage 0B pos cache if already present
        old_pos = DET_CACHE / f"p{plate}_s{scan_id}_pos.npz"
        if old_pos.exists():
            z = np.load(old_pos, allow_pickle=False)
            return {"ra": z["ra"], "dec": z["dec"], "scan": int(z["scan"])}

    cdir = DET_T2_DIR if full_t2 else DET_POS_DIR
    cdir.mkdir(parents=True, exist_ok=True)
    stag = f"s{scan_id}" if scan_id is not None else "best"
    cpath = cdir / f"p{plate}_{stag}.npz"
    if cpath.exists():
        z = np.load(cpath, allow_pickle=False)
        out = {k: z[k] for k in z.files if k not in ("scan", "sigma", "pixel_scale", "header_wcs")}
        out["scan"] = int(z["scan"])
        out["sigma"] = float(z["sigma"])
        out["pixel_scale"] = float(z["pixel_scale"])
        if "header_wcs" in z.files:
            out["header_wcs"] = str(z["header_wcs"].item())
        if "filename_scan" in z.files:
            out["filename_scan"] = str(z["filename_scan"].item())
        return out

    cols = T2_SOURCE_COLS if full_t2 else POS_COLS
    for retry in range(4):
        try:
            where = f"s.plate_id={plate} AND s.scan_id={scan_id} AND s.solution_num=1" if scan_id is not None else f"s.plate_id={plate} AND s.solution_num=1"
            sol = tap_query_ok(
                "SELECT s.scan_id, s.header_wcs, s.scamp_sigma_mean, s.pixel_scale, p.process_id, sc.filename_scan "
                "FROM applause_dr4.solution AS s "
                "JOIN applause_dr4.process AS p ON s.plate_id = p.plate_id AND s.scan_id = p.scan_id "
                "JOIN applause_dr4.scan AS sc ON s.scan_id = sc.scan_id "
                f"WHERE {where}"
            )
            time.sleep(5.0)
            sol = [r for r in sol if "TPV" in r[1]]
            if not sol:
                return None
            # Deterministic scan & max process_id choice (immune to archive 208 solution.process_id +1 shift!)
            scan, header, sigma, pscale, run_s, fname_scan = max(sol, key=lambda r: (int(r[0]), int(r[4])))
            scan_int, run = int(scan), int(run_s)
            first = 4 * 10 ** 13 + run * 10 ** 7
            rows = _fetch_cols_paged(["plate_id", "scan_id"] + cols, first + 1, first + 9999999)
            time.sleep(5.0)
            if len(rows) < 400:
                return None
            if int(rows[0][0]) != plate or int(rows[0][1]) != scan_int:
                print(f"    OWNERSHIP MISMATCH plate={plate} scan={scan_int} proc={run}: got {rows[0][:2]}", flush=True)
                return None
            rows = [r[2:] for r in rows]
            table = np.array([[float(v) if v not in ("", None) else np.nan for v in r[1:]] for r in rows], dtype="float64")
            wcs = WCS(fits.Header.fromstring(header.replace("\\n", "\n"), sep="\n"))
            ra, dec = wcs.all_pix2world(table[:, 0], table[:, 1], 1)
            out = {
                "ra": ra.astype("float64"), "dec": dec.astype("float64"),
                "scan": scan_int, "filename_scan": fname_scan,
                "sigma": float(sigma) if sigma else np.nan,
                "pixel_scale": float(pscale) if pscale else np.nan,
            }
            if full_t2:
                out["id"] = np.array([int(r[0]) for r in rows], dtype="int64")
                out["header_wcs"] = header
                for i, name in enumerate(cols[1:]):
                    out[name] = table[:, i].astype("float32") if name not in ("x_source", "y_source") else table[:, i].astype("float64")
            save_d = {k: (np.array(v) if not isinstance(v, np.ndarray) else v) for k, v in out.items()}
            np.savez_compressed(cpath, **save_d)
            return out
        except ConnectionError:
            if retry < 3:
                wait_s = (180, 300, 600)[retry]
                print(f"    APPLAUSE slots busy on plate={plate}; waiting {wait_s}s politely...", flush=True)
                time.sleep(wait_s)
                continue
            raise
        except Exception as exc:
            print(f"    catalog fetch failed plate={plate} scan={scan_id}: {repr(exc)[:140]}", flush=True)
            return None
    return None


def _gaia_to_plate_cells(
    d: dict, gra: np.ndarray, gdec: np.ndarray, gmag: np.ndarray,
    wcs: WCS, cover: np.ndarray, min_cov: int, c_assoc: float, faint_limit: float,
    x_lo: float, x_hi: float, y_lo: float, y_hi: float,
) -> tuple[np.ndarray, float]:
    """True Gaia -> plate 6x6 astrometric cell screening on blue-visible bright stars."""
    g_cut = min(13.5, faint_limit - 2.0)
    bmask = np.isfinite(gmag) & (gmag < g_cut)
    gx_p = np.clip(((d["x_source"] - x_lo) / max(x_hi - x_lo, 1.0) * 6).astype(int), 0, 5)
    gy_p = np.clip(((d["y_source"] - y_lo) / max(y_hi - y_lo, 1.0) * 6).astype(int), 0, 5)

    good_cell = np.zeros((6, 6), dtype=bool)
    valid_cell = np.zeros((6, 6), dtype=bool)
    if bmask.sum() >= 30:
        px_g, py_g = wcs.all_world2pix(gra[bmask], gdec[bmask], 1)
        in_p = np.isfinite(px_g) & np.isfinite(py_g) & (px_g >= x_lo) & (px_g <= x_hi) & (py_g >= y_lo) & (py_g <= y_hi)
        if in_p.sum() >= 20:
            g_vecs_b = unit_vecs(gra[bmask][in_p], gdec[bmask][in_p])
            det_tree = cKDTree(unit_vecs(d["ra"], d["dec"]))
            d_g2p = det_tree.query(g_vecs_b, distance_upper_bound=c_assoc)[0]
            rec_b = d_g2p < c_assoc
            gxc = np.clip(((px_g[in_p] - x_lo) / max(x_hi - x_lo, 1.0) * 6).astype(int), 0, 5)
            gyc = np.clip(((py_g[in_p] - y_lo) / max(y_hi - y_lo, 1.0) * 6).astype(int), 0, 5)
            for cy in range(6):
                for cx in range(6):
                    pm = (gy_p == cy) & (gx_p == cx)
                    gm = (gyc == cy) & (gxc == cx)
                    if gm.sum() < 3 or pm.sum() < 10:
                        continue
                    valid_cell[cy, cx] = True
                    cov_ok = float(np.median(cover[pm])) >= min_cov
                    good_cell[cy, cx] = cov_ok and (float(rec_b[gm].mean()) >= 0.65)
            area = float(good_cell[valid_cell].mean()) if valid_cell.any() else 0.0
            return good_cell[gy_p, gx_p], area
    return np.zeros(len(d["x_source"]), dtype=bool), 0.0


def build_cross_archive_field(fld: dict) -> dict:
    """Build catalog-only labeled + unsupervised-anchor dataset for one cross-archive field."""
    aid = fld["archive"]
    fid = fld["field_id"]
    out_dir = FIELD_OUT_DIR / f"arch_{aid}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_npz = out_dir / f"{fid}.npz"
    out_meta = out_dir / f"{fid}.json"
    if out_npz.exists() and out_meta.exists():
        return json.loads(out_meta.read_text())

    print(f"\n=== Track 1 build {fid} (arch {aid} {fld['role']}, dens={fld['med_density']}, flim={fld['med_faint_limit']}) ===", flush=True)
    img_dets = []
    for pinfo in fld["images"]:
        d = fetch_plate_catalog(pinfo["plate"], pinfo["scan_id"], full_t2=True)
        if d is not None:
            img_dets.append((pinfo, d))
    if not img_dets:
        return {"field_id": fid, "archive": aid, "status": "no_img_plates"}

    ref_dets = []
    for rinfo in fld["refs"]:
        d = fetch_plate_catalog(rinfo["plate"], rinfo["scan_id"], full_t2=False)
        if d is not None:
            ref_dets.append((rinfo, d))
        if len(ref_dets) >= 12:
            break
    if len(ref_dets) < 8:
        return {"field_id": fid, "archive": aid, "status": f"few_refs_{len(ref_dets)}"}

    prim_refs = ref_dets[:-2]
    audit_refs = ref_dets[-2:]

    all_ra = np.concatenate([d["ra"] for _, d in img_dets])
    all_dec = np.concatenate([d["dec"] for _, d in img_dets])
    c_ctr = SkyCoord(ra=fld["ra"] * u.deg, dec=fld["dec"] * u.deg)
    c_pts = SkyCoord(ra=all_ra[:: max(1, len(all_ra) // 2000)] * u.deg, dec=all_dec[:: max(1, len(all_dec) // 2000)] * u.deg)
    rad_deg = min(float(c_ctr.separation(c_pts).deg.max()) + 0.3, 25.0)
    max_flim = max(p["faint_limit"] for p, _ in img_dets)
    g_max = min(19.5 if fld["med_density"] > 3000 else 20.5, max(16.0, max_flim + 1.0))
    if rad_deg > 12.0:
        g_max = min(g_max, 15.8)
    box_ra = (float(np.min(all_ra)) - 0.25, float(np.max(all_ra)) + 0.25)
    box_dec = (float(np.min(all_dec)) - 0.25, float(np.max(all_dec)) + 0.25)
    gaia_raw = fetch_gaia_cone_pm(fid, fld["ra"], fld["dec"], rad_deg, g_max, box_ra=box_ra, box_dec=box_dec)

    prim_trees = [(r["plate"], cKDTree(unit_vecs(rd["ra"], rd["dec"])), rd["ra"], rd["dec"]) for r, rd in prim_refs]
    audit_trees = [(r["plate"], cKDTree(unit_vecs(rd["ra"], rd["dec"])), rd["ra"], rd["dec"]) for r, rd in audit_refs]

    rng = np.random.default_rng(20261222 + aid * 100 + int(fid[-2:]))
    chunks = {k: [] for k in ("X_t2", "X_t0", "applause", "label", "iso_psf", "mag_auto", "mag_rank", "plate_idx", "sample_weight")}
    anc_chunks = {k: [] for k in ("X_t2", "X_t0", "mag_rank", "plate_idx")}
    plate_ids, plate_reports = [], []

    for pinfo, d in img_dets:
        pid = pinfo["plate"]
        w_img, h_img = float(pinfo["width"]), float(pinfo["height"])
        pscale = pinfo["pixel_scale"]
        sigma = pinfo["sigma"] if math.isfinite(pinfo["sigma"]) else pscale
        r_assoc = float(np.clip(max(5.0 * sigma, 2.5 * pscale), 3.0, 30.0))
        r_veto = float(min(40.0, max(r_assoc * 1.5, 4.0 * pscale)))
        c_assoc, c_veto = chord(r_assoc), chord(r_veto)

        gra, gdec = propagate_gaia(gaia_raw, pinfo["year_mid"])
        g_tree = cKDTree(unit_vecs(gra, gdec))
        here = unit_vecs(d["ra"], d["dec"])
        n_det = len(here)

        # Compute T2 & T0 features on the FULL plate catalog (strictly inference-available)
        X_t2_all, anc_mask, mag_rank_all, t2_stats = compute_t2_features(d, w_img, h_img)
        _, X_t0_all = compute_local_psf_features(d, np.arange(n_det, dtype=int))
        med_fr = t2_stats["med_fr"]
        edge_px = t2_stats["edge_px"]
        iso_arcsec = float(np.clip(4.0 * med_fr * pscale, 6.0, 25.0))

        # Reference coverage & match counts
        cover = np.zeros(n_det, dtype=np.int16)
        match = np.zeros(n_det, dtype=np.int16)
        near = np.zeros(n_det, dtype=np.int16)
        for _, rtree, rra, rdec in prim_trees:
            rmin_a, rmax_a = np.percentile(rra, (0.5, 99.5))
            rmin_d, rmax_d = np.percentile(rdec, (0.5, 99.5))
            inside = (d["dec"] >= rmin_d) & (d["dec"] <= rmax_d) if (rmax_a - rmin_a > 180.0) else (
                (d["ra"] >= rmin_a) & (d["ra"] <= rmax_a) & (d["dec"] >= rmin_d) & (d["dec"] <= rmax_d)
            )
            dist = rtree.query(here, distance_upper_bound=c_veto)[0]
            cover += inside
            match += inside & (dist < c_assoc)
            near += inside & (dist < c_veto)

        audit_cover = np.zeros(n_det, dtype=np.int16)
        audit_hit = np.zeros(n_det, dtype=np.int16)
        for _, atree, ara, adec in audit_trees:
            amin_a, amax_a = np.percentile(ara, (0.5, 99.5))
            amin_d, amax_d = np.percentile(adec, (0.5, 99.5))
            inside = (d["dec"] >= amin_d) & (d["dec"] <= amax_d) if (amax_a - amin_a > 180.0) else (
                (d["ra"] >= amin_a) & (d["ra"] <= amax_a) & (d["dec"] >= amin_d) & (d["dec"] <= amax_d)
            )
            dist = atree.query(here, distance_upper_bound=c_assoc)[0]
            audit_cover += inside
            audit_hit += inside & (dist < c_assoc)

        wcs = WCS(fits.Header.fromstring(d["header_wcs"].replace("\\n", "\n"), sep="\n"))
        min_cov = min(8, len(prim_refs))
        x_lo, x_hi = float(np.nanmin(d["x_source"])), float(np.nanmax(d["x_source"]))
        y_lo, y_hi = float(np.nanmin(d["y_source"])), float(np.nanmax(d["y_source"]))
        in_good, true_area = _gaia_to_plate_cells(
            d, gra, gdec, gaia_raw["g"], wcs, cover, min_cov, c_assoc, pinfo["faint_limit"], x_lo, x_hi, y_lo, y_hi,
        )

        g_dist = g_tree.query(here, distance_upper_bound=c_veto)[0]
        mag_ok = np.isfinite(d["mag_auto"]) & in_good & (cover >= min_cov)
        mag_comp = float(np.nanpercentile(d["mag_auto"][mag_ok & (g_dist < c_assoc)], 95)) if (mag_ok & (g_dist < c_assoc)).any() else 99.0

        det_tree = cKDTree(here)
        c_iso = chord(iso_arcsec)
        d2_det = det_tree.query(here, k=2, distance_upper_bound=c_iso)[0][:, 1]
        d2_gaia = g_tree.query(here, k=2, distance_upper_bound=c_iso)[0][:, 1]
        iso_psf = (d2_det >= c_iso) & (d2_gaia >= c_iso)

        usable = (d["dist_edge"] >= edge_px) & in_good & (cover >= min_cov) & np.isfinite(d["mag_auto"])
        label = np.full(n_det, OPEN, dtype=np.int8)
        label[usable & (g_dist < c_assoc) & (match >= 0.30 * cover)] = STAR
        label[usable & (g_dist >= c_veto) & (near == 0) & (d["mag_auto"] <= mag_comp)] = FLAW

        # Shifted-position chance control & 2-ref contamination estimate
        u_idx = np.flatnonzero(usable & iso_psf)
        samp = rng.choice(u_idx, min(len(u_idx), 600), replace=False) if len(u_idx) else np.array([], int)
        ch_aud = []
        if len(samp):
            s_ra, s_dec = d["ra"][samp], d["dec"][samp]
            cos_d = np.clip(np.cos(np.radians(s_dec)), 0.1, 1.0)
            for ang in np.linspace(0, 2 * math.pi, 8, endpoint=False):
                sv = unit_vecs((s_ra + (45.0 / 3600.0) * math.cos(ang) / cos_d) % 360.0, np.clip(s_dec + (45.0 / 3600.0) * math.sin(ang), -89.9, 89.9))
                ah = np.zeros(len(sv), dtype=bool)
                for _, atree, _, _ in audit_trees:
                    ah |= atree.query(sv, distance_upper_bound=c_assoc)[0] < c_assoc
                ch_aud.append(float(ah.mean()))
        p_ch_aud = float(np.mean(ch_aud)) if ch_aud else 0.0
        fl_aud = (label == FLAW) & iso_psf & (audit_cover >= 1)
        st_aud = (label == STAR) & iso_psf & (audit_cover >= 1)
        raw_fl_rep = float((audit_hit[fl_aud] >= 1).mean()) if fl_aud.any() else 0.0
        st_rep_eff = float((audit_hit[st_aud] >= 1).mean()) if st_aud.any() else 0.85
        est_contam = max(0.0, raw_fl_rep - p_ch_aud) / max(st_rep_eff, 0.2)

        # Keep ALL isolated flaws + up to 5,000 stars + up to 4,000 OPEN usable rows (with exact inverse weights)
        st_iso = np.flatnonzero((label == STAR) & iso_psf)
        fl_iso = np.flatnonzero((label == FLAW) & iso_psf)
        op_use = np.flatnonzero((label == OPEN) & usable)
        keep_s = rng.choice(st_iso, min(len(st_iso), 5000), replace=False) if len(st_iso) else np.array([], int)
        keep_f = rng.choice(fl_iso, min(len(fl_iso), 8000), replace=False) if len(fl_iso) else np.array([], int)
        keep_o = rng.choice(op_use, min(len(op_use), 3500), replace=False) if len(op_use) else np.array([], int)
        take = np.concatenate([keep_s, keep_f, keep_o])
        wts = np.concatenate([
            np.full(len(keep_s), len(st_iso) / max(len(keep_s), 1), dtype="float32"),
            np.full(len(keep_f), len(fl_iso) / max(len(keep_f), 1), dtype="float32"),
            np.full(len(keep_o), len(op_use) / max(len(keep_o), 1), dtype="float32"),
        ])

        p_slot = len(plate_ids)
        plate_ids.append(pid)
        if len(take):
            chunks["X_t2"].append(X_t2_all[take])
            chunks["X_t0"].append(X_t0_all[take])
            chunks["applause"].append(np.nan_to_num(d["model_prediction"][take], nan=-1.0).astype("float32"))
            chunks["label"].append(label[take])
            chunks["iso_psf"].append(iso_psf[take])
            chunks["mag_auto"].append(d["mag_auto"][take].astype("float32"))
            chunks["mag_rank"].append(mag_rank_all[take])
            chunks["plate_idx"].append(np.full(len(take), p_slot, dtype="int16"))
            chunks["sample_weight"].append(wts)

        # Label-free uniform sample of unsupervised stellar anchors on this plate
        anc_idx = np.flatnonzero(anc_mask)
        if len(anc_idx):
            anc_take = rng.choice(anc_idx, min(len(anc_idx), 2000), replace=False)
            anc_chunks["X_t2"].append(X_t2_all[anc_take])
            anc_chunks["X_t0"].append(X_t0_all[anc_take])
            anc_chunks["mag_rank"].append(mag_rank_all[anc_take])
            anc_chunks["plate_idx"].append(np.full(len(anc_take), p_slot, dtype="int16"))

        rep = {
            "plate": pid, "scan_id": pinfo["scan_id"], "faint_limit": round(pinfo["faint_limit"], 2),
            "true_area": round(true_area, 3), "est_contam": round(est_contam, 4),
            "n_det": n_det, "n_anchors": t2_stats["n_anchors"],
            "n_star_iso": int(len(st_iso)), "n_flaw_iso": int(len(fl_iso)), "n_open_usable": int(len(op_use)),
        }
        plate_reports.append(rep)
        print(
            f"  p{pid}: area={true_area:.2f}, contam={est_contam*100:.2f}%, "
            f"stars={len(st_iso):,}, flaws={len(fl_iso):,}, open={len(op_use):,}, anchors={t2_stats['n_anchors']:,}",
            flush=True,
        )
        del g_tree, det_tree, X_t2_all, X_t0_all
        gc.collect()

    meta = {"field_id": fid, "archive": aid, "role": fld["role"], "plates": plate_reports}
    if chunks["label"]:
        np.savez_compressed(
            out_npz,
            **{k: np.concatenate(v) for k, v in chunks.items()},
            plate_ids=np.array(plate_ids, dtype="int64"),
            anchor_X_t2=np.concatenate(anc_chunks["X_t2"]) if anc_chunks["X_t2"] else np.zeros((0, 64), dtype="float32"),
            anchor_X_t0=np.concatenate(anc_chunks["X_t0"]) if anc_chunks["X_t0"] else np.zeros((0, 22), dtype="float32"),
            anchor_mag_rank=np.concatenate(anc_chunks["mag_rank"]) if anc_chunks["mag_rank"] else np.zeros((0,), dtype="float32"),
            anchor_plate_idx=np.concatenate(anc_chunks["plate_idx"]) if anc_chunks["plate_idx"] else np.zeros((0,), dtype="int16"),
            meta_json=np.array(json.dumps(meta)),
        )
        out_meta.write_text(json.dumps(meta, indent=1) + "\n")
    del gaia_raw, prim_trees, audit_trees, img_dets, ref_dets
    gc.collect()
    return meta


def build_bamberg_field(entry: dict, target_group: str) -> dict:
    """Join expanded 39-col APPLAUSE catalog onto existing labeled Bamberg South Phase 1 field."""
    fid = entry["field_id"]
    out_dir = FIELD_OUT_DIR / f"bamberg_{target_group}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_npz = out_dir / f"{fid}.npz"
    out_meta = out_dir / f"{fid}.json"
    if out_npz.exists() and out_meta.exists():
        return json.loads(out_meta.read_text())

    z = np.load(entry["npz_path"], allow_pickle=False)
    z_pids = [int(p) for p in z["plate_ids"]]
    pid_to_slot = {p: i for i, p in enumerate(z_pids)}
    rng = np.random.default_rng(20261222 + sum(ord(c) for c in fid))

    chunks = {k: [] for k in ("X_t2", "X_t0", "applause", "label", "iso20", "iso60", "mag_auto", "mag_rank", "plate_idx", "w20")}
    anc_chunks = {k: [] for k in ("X_t2", "X_t0", "mag_rank", "plate_idx")}
    plate_ids, plate_stats = [], []

    for pinfo in entry["plates"]:
        pid = pinfo["plate"]
        slot = pid_to_slot[pid]
        rows_m = np.flatnonzero(z["plate_idx"] == slot)
        if len(rows_m) == 0:
            continue
        d = fetch_plate_catalog(pid, scan_id=None, full_t2=True)
        if d is None:
            continue
        w_img, h_img = float(pinfo["width"]), float(pinfo["height"])
        X_t2_all, anc_mask, mag_rank_all, t2_stats = compute_t2_features(d, w_img, h_img)
        _, X_t0_all = compute_local_psf_features(d, np.arange(len(d["x_source"]), dtype=int))

        # Exact (x_source, y_source) match from existing labeled rows to full fetched catalog
        tree = cKDTree(np.column_stack([d["x_source"], d["y_source"]]))
        q_xy = np.column_stack([z["x_source"][rows_m], z["y_source"][rows_m]])
        dist, idx = tree.query(q_xy, distance_upper_bound=0.5)
        ok = dist < 0.5
        match_frac = float(ok.mean())
        if match_frac < 0.90:
            print(f"  WARN Bamberg {fid} p{pid}: low XY match {match_frac*100:.1f}% — skipping plate", flush=True)
            continue
        src_i = idx[ok]
        lbl_i = rows_m[ok]
        p_slot = len(plate_ids)
        plate_ids.append(pid)

        chunks["X_t2"].append(X_t2_all[src_i])
        chunks["X_t0"].append(z["features_psf"][lbl_i].astype("float32"))
        chunks["applause"].append(z["applause"][lbl_i].astype("float32"))
        chunks["label"].append(z["label"][lbl_i].astype("int8"))
        chunks["iso20"].append(z["iso20"][lbl_i].astype(bool))
        chunks["iso60"].append(z["iso60"][lbl_i].astype(bool))
        chunks["mag_auto"].append(z["mag_auto"][lbl_i].astype("float32"))
        chunks["mag_rank"].append(mag_rank_all[src_i])
        chunks["plate_idx"].append(np.full(len(lbl_i), p_slot, dtype="int16"))
        chunks["w20"].append(z["w20"][lbl_i].astype("float32"))

        anc_idx = np.flatnonzero(anc_mask)
        if len(anc_idx):
            anc_take = rng.choice(anc_idx, min(len(anc_idx), 2000), replace=False)
            anc_chunks["X_t2"].append(X_t2_all[anc_take])
            anc_chunks["X_t0"].append(X_t0_all[anc_take])
            anc_chunks["mag_rank"].append(mag_rank_all[anc_take])
            anc_chunks["plate_idx"].append(np.full(len(anc_take), p_slot, dtype="int16"))

        plate_stats.append({
            "plate": pid, "station": pinfo["station"], "matched": int(ok.sum()),
            "total": int(len(rows_m)), "match_frac": round(match_frac, 4), "n_anchors": t2_stats["n_anchors"],
        })

    meta = {"field_id": fid, "group": target_group, "plates": plate_stats}
    if chunks["label"]:
        np.savez_compressed(
            out_npz,
            **{k: np.concatenate(v) for k, v in chunks.items()},
            plate_ids=np.array(plate_ids, dtype="int64"),
            anchor_X_t2=np.concatenate(anc_chunks["X_t2"]) if anc_chunks["X_t2"] else np.zeros((0, 64), dtype="float32"),
            anchor_X_t0=np.concatenate(anc_chunks["X_t0"]) if anc_chunks["X_t0"] else np.zeros((0, 22), dtype="float32"),
            anchor_mag_rank=np.concatenate(anc_chunks["mag_rank"]) if anc_chunks["mag_rank"] else np.zeros((0,), dtype="float32"),
            anchor_plate_idx=np.concatenate(anc_chunks["plate_idx"]) if anc_chunks["plate_idx"] else np.zeros((0,), dtype="int16"),
            meta_json=np.array(json.dumps(meta)),
        )
        out_meta.write_text(json.dumps(meta, indent=1) + "\n")
    print(f"  Bamberg {target_group} {fid}: {len(plate_stats)}/{len(entry['plates'])} plates matched", flush=True)
    return meta


def main() -> None:
    t0 = time.time()
    manifest = json.loads((INPUTS / "cycle2_track1_manifest.json").read_text())
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    summary = {"cross_archive": {}, "bamberg_south": {"train": [], "dev_expanded": []}}

    if mode in ("all", "cross"):
        for aid_str, ainfo in manifest["archives"].items():
            f_reps = [build_cross_archive_field(fld) for fld in ainfo["fields"]]
            summary["cross_archive"][aid_str] = f_reps

    if mode in ("all", "bamberg"):
        for grp in ("train", "dev_expanded"):
            for entry in manifest["bamberg_south"][grp]:
                summary["bamberg_south"][grp].append(build_bamberg_field(entry, grp))

    summary["elapsed_seconds"] = round(time.time() - t0, 1)
    out = RESULTS / "cycle2_track1_build_summary.json"
    out.write_text(json.dumps(summary, indent=1) + "\n")
    print(f"\nTrack 1 Phase 1 data build finished in {summary['elapsed_seconds']}s -> {out}", flush=True)


if __name__ == "__main__":
    main()

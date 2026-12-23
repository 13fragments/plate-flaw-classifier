"""Build Track 2 Phase 1 32-plate real-trail physical-fitter pilot (streams 1 scan at a time).

Processes ALL 32 plates in track2_partitions.json['pilot_32'] (INCLUDING zero-asteroid plates)
so full-plate unconfirmed workload W_p is measured without selection bias.
  - Fetches 39-col APPLAUSE catalog (reusing T1 cache), SkyBoT topocentric predictions at mid-exposure,
    and epoch-propagated Gaia DR3 stars (to label isolated asteroids and stationary stars).
  - Streams one FITS scan via memmap (< 50 MB RAM, zero raw scan retained on disk).
  - Builds a 3x3 local 48x48 stellar PSF template bank, computes catalog excess covariance relative to
    the local stellar PSF (no hard elongation>=1.5 gate), runs the 48x48 canonical rotated physical
    trail fitter (Veres et al., 2012), and scores frozen_second + plate_flaw_bamberg_v1 (phase2).
"""

from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path

import astropy.units as u
import numpy as np
import torch
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
from scipy.spatial import cKDTree

from build_cycle2_track1_data import fetch_plate_catalog
from build_phase1_data import OUT_ROOT, tap_query_ok
from cycle2_cross_archive_io import (
    C2_DIR,
    INPUTS,
    RESULTS,
    TMP_FITS,
    chord,
    fetch_gaia_cone_pm,
    propagate_gaia,
    stream_scan_memmap,
    unit_vecs,
)
from eval_phase2 import load_phase2_models
from features_t2 import compute_t2_features
from preprocessing import (
    build_plate_psf_grid,
    choose_plate_mag_edges,
    compute_local_psf_features,
    normalize_patch_i8,
    plate_grid_coords,
)
from run_confirm_b_asteroids import OBSERVER, query_gaia_near, query_skybot_with_rates
from test_round_two import load_models as load_frozen_second
from track2_physics import (
    HALF_48,
    PHYS_FEATURE_NAMES,
    SIZE_48,
    build_template_bank,
    extract_rotated_48,
    fit_physical_trail,
    to_positive_signal,
)
from train import predict as predict_frozen_second
from train_phase2 import predict_phase2_field

T2_DIR = C2_DIR / "track2_pilot"
SKYBOT_CACHE = T2_DIR / "skybot"
PLATE_OUT = T2_DIR / "plates"

CAT_TRAIL_NAMES = [
    "L_cat", "lam1_cat", "lam2_cat", "cos_psf_align", "elong_ratio_vs_psf",
    "a_over_psf", "b_over_psf", "log_elong", "fill_factor", "dmag_wing",
    "peak_to_mean", "peak_offset", "log_snr_auto", "mag_rank", "r_norm",
]


def _wcs_predicted_trail(wcs: WCS, ra: float, dec: float, dra_arcsec_h: float, ddec_arcsec_h: float, exptime_s: float) -> tuple[float, float]:
    """Project topocentric SkyBoT motion through local WCS Jacobian to (L_pred_px, theta_pred_deg)."""
    dt_h = exptime_s / 3600.0
    dra_deg = (dra_arcsec_h * dt_h / 3600.0) / max(math.cos(math.radians(dec)), 0.1)
    ddec_deg = ddec_arcsec_h * dt_h / 3600.0
    x1, y1 = wcs.all_world2pix([ra - 0.5 * dra_deg, ra + 0.5 * dra_deg], [dec - 0.5 * ddec_deg, dec + 0.5 * ddec_deg], 1)
    dx, dy = float(x1[1] - x1[0]), float(y1[1] - y1[0])
    L_px = math.hypot(dx, dy)
    th_deg = math.degrees(math.atan2(dy, dx)) % 180.0
    if th_deg >= 90.0:
        th_deg -= 180.0
    return L_px, th_deg


def compute_catalog_excess_cov(d: dict, anchors: np.ndarray, mag_rank: np.ndarray, w_img: float, h_img: float) -> tuple[np.ndarray, float]:
    """Compute catalog excess covariance (Q_cat - Q_*,cat) relative to K=32 local stellar anchors."""
    n = len(d["x_source"])
    a = np.maximum(np.nan_to_num(d["a_source"], nan=0.5), 0.1).astype("float64")
    b = np.maximum(np.nan_to_num(d["b_source"], nan=0.5), 0.1).astype("float64")
    th = np.radians(np.nan_to_num(d["theta_source"], nan=0.0).astype("float64"))
    c, s = np.cos(th), np.sin(th)
    qxx = (a * a) * (c * c) + (b * b) * (s * s)
    qyy = (a * a) * (s * s) + (b * b) * (c * c)
    qxy = (a * a - b * b) * c * s

    anc_idx = np.flatnonzero(anchors)
    spots = np.column_stack([d["x_source"], d["y_source"]]).astype("float32")
    k = min(32, max(len(anc_idx), 1))
    dist, nbrs = cKDTree(spots[anc_idx]).query(spots, k=k)
    if k == 1:
        dist, nbrs = dist[:, None], nbrs[:, None]
    n_idx = anc_idx[nbrs]
    use = dist > 20.0
    use = np.where(use.sum(axis=1, keepdims=True) >= 5, use, dist > 0.0)

    m_qxx = np.nanmedian(np.where(use, qxx[n_idx], np.nan), axis=1)
    m_qyy = np.nanmedian(np.where(use, qyy[n_idx], np.nan), axis=1)
    m_qxy = np.nanmedian(np.where(use, qxy[n_idx], np.nan), axis=1)
    m_el = np.nanmedian(np.where(use, np.nan_to_num(d["elongation"][n_idx], nan=1.0), np.nan), axis=1)
    m_a = np.nanmedian(np.where(use, a[n_idx], np.nan), axis=1)
    m_b = np.nanmedian(np.where(use, b[n_idx], np.nan), axis=1)

    dxx = qxx - np.nan_to_num(m_qxx, nan=1.0)
    dyy = qyy - np.nan_to_num(m_qyy, nan=1.0)
    dxy = qxy - np.nan_to_num(m_qxy, nan=0.0)
    tr = dxx + dyy
    disc = np.sqrt(np.maximum((dxx - dyy) ** 2 + 4.0 * dxy * dxy, 0.0))
    lam1 = 0.5 * (tr + disc)
    lam2 = 0.5 * (tr - disc)
    L_cat = np.sqrt(np.maximum(12.0 * lam1, 0.0))

    # Cosine alignment between candidate major axis and local PSF major axis (2*theta spin-2)
    psf_th = 0.5 * np.arctan2(2.0 * np.nan_to_num(m_qxy, nan=0.0), np.nan_to_num(m_qxx - m_qyy, nan=0.0))
    cos_align = np.abs(np.cos(th - psf_th))

    iso = np.maximum(np.nan_to_num(d["isoarea"], nan=1.0), 1.0)
    fmax = np.maximum(np.nan_to_num(d["flux_max"], nan=0.0), 0.0)
    fiso = np.maximum(np.nan_to_num(d["flux_iso"], nan=1e-6), 1e-6)
    fauto = np.maximum(np.nan_to_num(d["flux_auto"], nan=1e-6), 1e-6)
    feauto = np.maximum(np.nan_to_num(d["fluxerr_auto"], nan=1e-6), 1e-6)
    fr = np.maximum(np.nan_to_num(d["flux_radius"], nan=1.0), 0.2)
    pk_off = np.clip(
        np.hypot(np.nan_to_num(d["x_peak"] - d["x_image"], nan=0.0), np.nan_to_num(d["y_peak"] - d["y_image"], nan=0.0)) / fr,
        0.0, 10.0,
    )
    dmag = np.clip(np.nan_to_num(d["mag_auto"] - d["mag_iso"], nan=0.0), -3.0, 3.0)
    r_norm = np.clip(np.nan_to_num(d["dist_center"], nan=0.0) / max(0.5 * math.hypot(w_img, h_img), 1.0), 0.0, 1.5)

    X_cat = np.column_stack([
        L_cat, lam1, lam2, cos_align,
        np.maximum(np.nan_to_num(d["elongation"], nan=1.0), 1.0) / np.maximum(np.nan_to_num(m_el, nan=1.0), 1.0),
        a / np.maximum(np.nan_to_num(m_a, nan=0.5), 0.1),
        b / np.maximum(np.nan_to_num(m_b, nan=0.5), 0.1),
        np.log(np.maximum(np.nan_to_num(d["elongation"], nan=1.0), 1.0)),
        np.log(np.clip(math.pi * a * b / iso, 1e-3, 1e3)),
        dmag,
        np.log(np.clip(fmax * iso / fiso, 1e-3, 1e4)),
        pk_off,
        np.log1p(np.clip(fauto / feauto, 0.0, 1e5)),
        mag_rank,
        r_norm,
    ]).astype("float32")
    med_el_plate = float(np.median(np.nan_to_num(d["elongation"][anc_idx], nan=1.0))) if len(anc_idx) else 1.0
    return X_cat, med_el_plate


def build_3x3_psf_banks(mm, d: dict, anchors: np.ndarray, h_img: int, w_img: int, bzero: int, inverted: bool) -> dict:
    """Build 3x3 spatial 48x48 local stellar PSF median templates & Veres template banks."""
    anc_idx = np.flatnonzero(anchors)
    rng = np.random.default_rng(20261222)
    gx = np.clip((d["x_source"][anc_idx] / max(w_img, 1.0) * 3).astype(int), 0, 2)
    gy = np.clip((d["y_source"][anc_idx] / max(h_img, 1.0) * 3).astype(int), 0, 2)

    def _median_psf(idxs: np.ndarray) -> np.ndarray | None:
        if len(idxs) > 24:
            idxs = rng.choice(idxs, 24, replace=False)
        sigs = []
        for k in idxs:
            # Extract unrotated (theta=0) PSF first? NO: keep plate-frame local PSF, then rotate by -cand_theta?
            # Wait: for fast per-candidate scoring, use azimuthally-matched PSF OR rotate PSF per candidate!
            # We store the raw 48x48 median plate-frame PSF per 3x3 cell so each candidate rotates PSF by -theta_source!
            c48 = extract_rotated_48(mm, float(d["x_source"][k]), float(d["y_source"][k]), 0.0, bzero=bzero)
            if c48 is not None:
                s48, _ = to_positive_signal(c48, inverted_scan=inverted)
                peak = float(np.max(s48[18:30, 18:30]))
                if peak > 10.0:
                    sigs.append(s48 / peak)
        return np.median(sigs, axis=0).astype("float32") if len(sigs) >= 5 else None

    global_psf = _median_psf(anc_idx)
    if global_psf is None:
        yy, xx = np.mgrid[:SIZE_48, :SIZE_48]
        global_psf = np.exp(-((xx - 23.5) ** 2 + (yy - 23.5) ** 2) / (2 * 4.0)).astype("float32")

    # Precompute 3x3 x 12 orientation bins (every 15 deg from -90 to +90) so PSF rotates IDENTICALLY to candidate!
    from scipy.ndimage import rotate as nd_rotate
    grid_banks = {}
    for cy in range(3):
        for cx in range(3):
            sub = anc_idx[(gy == cy) & (gx == cx)]
            psf_cell = _median_psf(sub) if len(sub) >= 8 else global_psf
            if psf_cell is None:
                psf_cell = global_psf
            orient_banks = []
            for b_i in range(12):
                ang_deg = -90.0 + (b_i + 0.5) * 15.0  # -82.5 .. +82.5 deg
                # Rotate plate-frame PSF by -ang_deg to match extract_rotated_48(..., theta_deg=ang_deg)
                p_rot = nd_rotate(psf_cell, angle=ang_deg, reshape=False, order=1, mode="constant", cval=0.0)
                orient_banks.append(build_template_bank(p_rot))
            grid_banks[(cy, cx)] = orient_banks
    return grid_banks


def process_pilot_plate(pinfo: dict, f2_models, p2_models) -> dict:
    pid = int(pinfo["plate"])
    PLATE_OUT.mkdir(parents=True, exist_ok=True)
    SKYBOT_CACHE.mkdir(parents=True, exist_ok=True)
    out_npz = PLATE_OUT / f"p{pid}.npz"
    out_meta = PLATE_OUT / f"p{pid}.json"
    if out_npz.exists() and out_meta.exists():
        return json.loads(out_meta.read_text())

    print(f"\n=== Track 2 pilot plate {pid} (arch={pinfo['archive']}, |b|={pinfo['abs_beta']}°, exp={pinfo['exptime']:.0f}s) ===", flush=True)
    d = fetch_plate_catalog(pid, scan_id=None, full_t2=True)
    if d is None:
        return {"plate": pid, "status": "no_catalog"}

    # 1. SkyBoT topocentric predictions (cached)
    sb_path = SKYBOT_CACHE / f"p{pid}.json"
    if sb_path.exists():
        known = json.loads(sb_path.read_text())
    else:
        known = query_skybot_with_rates(pinfo["jd"], pinfo["ra"], pinfo["dec"], OBSERVER[pinfo["archive"]])
        sb_path.write_text(json.dumps(known, indent=1))
        time.sleep(0.35)

    # 2. Gaia DR3 over plate footprint (G < 15.0 for stationary-star false-alarm rate; G < 18 near asteroids below)
    year_mid = 2000.0 + (pinfo["jd"] - 2451545.0) / 365.25
    box_ra = (float(np.min(d["ra"])) - 0.2, float(np.max(d["ra"])) + 0.2)
    box_dec = (float(np.min(d["dec"])) - 0.2, float(np.max(d["dec"])) + 0.2)
    gaia_raw = fetch_gaia_cone_pm(f"t2_p{pid}", pinfo["ra"], pinfo["dec"], 8.5, 15.0, box_ra=box_ra, box_dec=box_dec)
    gra, gdec = propagate_gaia(gaia_raw, year_mid)
    g_tree = cKDTree(unit_vecs(gra, gdec))

    # Match isolated SkyBoT asteroids strictly by position & isolation (never direction/morphology!)
    wcs = WCS(fits.Header.fromstring(d["header_wcs"].replace("\\n", "\n"), sep="\n"))
    det_vecs = unit_vecs(d["ra"], d["dec"])
    det_tree = cKDTree(det_vecs)
    n_det = len(det_vecs)

    ast_l_pred = np.zeros(n_det, dtype="float32")
    ast_th_pred = np.full(n_det, np.nan, dtype="float32")
    ast_isolated = np.zeros(n_det, dtype=bool)
    ast_records = []

    if known:
        gaia_near = query_gaia_near([(a["ra"], a["dec"]) for a in known])
        c_gn = SkyCoord(ra=[g[0] for g in gaia_near] * u.deg, dec=[g[1] for g in gaia_near] * u.deg) if gaia_near else None
        for a in known:
            l_px, th_px = _wcs_predicted_trail(wcs, a["ra"], a["dec"], a.get("dra_arcsec_h", 0.0), a.get("ddec_arcsec_h", 0.0), pinfo["exptime"])
            if l_px < 0.01:
                l_px = a["rate_arcsec_h"] * (pinfo["exptime"] / 3600.0) / pinfo["pixel_scale"]
            iso_ok = True
            if c_gn is not None and len(c_gn):
                sep_g = float(SkyCoord(ra=a["ra"] * u.deg, dec=a["dec"] * u.deg).separation(c_gn).arcsec.min())
                iso_ok = sep_g >= 20.0
            av = unit_vecs(np.array([a["ra"]]), np.array([a["dec"]]))[0]
            dist_c, best_j = det_tree.query(av, distance_upper_bound=chord(10.0))
            matched = bool(dist_c < chord(10.0))
            if matched and iso_ok and l_px > ast_l_pred[best_j]:
                ast_l_pred[best_j] = float(l_px)
                ast_th_pred[best_j] = float(th_px)
                ast_isolated[best_j] = True
            ast_records.append({
                "name": a.get("name", ""), "mv": a.get("mv"), "L_pred_px": round(l_px, 2),
                "theta_pred_deg": round(th_px, 1), "isolated_20arcsec": iso_ok, "matched_det": matched,
                "det_idx": int(best_j) if matched else -1,
            })

    # Confirmed stationary stars (< 8" to epoch-propagated Gaia star)
    g_dist = g_tree.query(det_vecs, distance_upper_bound=chord(12.0))[0]
    is_gaia_star = (g_dist < chord(8.0)) & (~ast_isolated)

    # 3. Stream single FITS scan via memmap (< 50 MB RAM!)
    scan_url = d.get("filename_scan")
    if not scan_url:
        srow = tap_query_ok(f"SELECT filename_scan FROM applause_dr4.scan WHERE scan_id={d['scan']}")
        time.sleep(3.5)
        if not srow:
            return {"plate": pid, "status": "no_scan_url"}
        scan_url = srow[0][0]
    mm, h_img, w_img, bzero = stream_scan_memmap(scan_url)

    # Compute T2 + catalog excess covariance across ALL detections (strictly inference-available)
    X_t2_all, anc_mask, mag_rank_all, t2_stats = compute_t2_features(d, float(w_img), float(h_img))
    X_cat_all, med_el_plate = compute_catalog_excess_cov(d, anc_mask, mag_rank_all, float(w_img), float(h_img))
    poorly_guided = bool(med_el_plate >= 1.35)

    # Infer polarity from bright unsupervised anchors
    anc_i = np.flatnonzero(anc_mask)[:200]
    pvals = []
    for k in anc_i:
        c0 = int(round(d["x_source"][k])) - 1
        r0 = int(round(d["y_source"][k])) - 1
        if 16 <= r0 < h_img - 16 and 16 <= c0 < w_img - 16:
            p = mm[r0 - 16:r0 + 16, c0 - 16:c0 + 16].astype("int32") + bzero
            pvals.append(float(p[14:18, 14:18].mean() - np.median(p)))
    inverted = (float(np.median(pvals)) > 0.0) if pvals else False

    # Eligible interior detections (NO hard gate at elongation>=1.5!)
    edge_px = 150.0
    x_s, y_s = d["x_source"], d["y_source"]
    elig = (
        (d["dist_edge"] >= edge_px)
        & (x_s >= 40) & (x_s < w_img - 40)
        & (y_s >= 40) & (y_s < h_img - 40)
        & (d["isoarea"] >= 5)
        & (d["flux_max"] > 0)
        & np.isfinite(d["mag_auto"])
    )
    elig_idx = np.flatnonzero(elig)

    # Candidate trail pool (soft pre-filter: L_cat >= 2.0 OR elong >= 1.25 OR matched asteroid) + 1,500 random Gaia stars!
    L_cat_all = X_cat_all[:, 0]
    el_all = np.nan_to_num(d["elongation"], nan=1.0)
    cand_mask = elig & ((L_cat_all >= 2.0) | (el_all >= 1.25) | (ast_isolated & (ast_l_pred >= 2.0)))
    cand_idx = np.flatnonzero(cand_mask)

    rng = np.random.default_rng(20261222 + pid)
    gaia_elig = np.flatnonzero(elig & is_gaia_star & (~cand_mask))
    star_ctrl = rng.choice(gaia_elig, min(len(gaia_elig), 1500), replace=False) if len(gaia_elig) else np.array([], int)
    eval_idx = np.sort(np.unique(np.concatenate([cand_idx, star_ctrl])))

    # Build 3x3 x 12-angle rotated 48x48 PSF banks + run physical trail fitter on ALL eval_idx!
    grid_banks = build_3x3_psf_banks(mm, d, anc_mask, h_img, w_img, bzero, inverted)
    phys_feats = np.zeros((len(eval_idx), len(PHYS_FEATURE_NAMES)), dtype="float32")
    cuts32 = np.empty((len(eval_idx), 32, 32), dtype="uint16")
    saved_48 = {}

    for pos, k in enumerate(eval_idx):
        th = float(d["theta_source"][k]) if math.isfinite(float(d["theta_source"][k])) else 0.0
        c48 = extract_rotated_48(mm, float(x_s[k]), float(y_s[k]), th, bzero=bzero)
        if c48 is None:
            cuts32[pos] = 0
            continue
        cy = min(2, max(0, int(y_s[k] / h_img * 3)))
        cx = min(2, max(0, int(x_s[k] / w_img * 3)))
        th_norm = ((th + 90.0) % 180.0)
        ob = min(11, max(0, int(th_norm / 15.0)))
        phys_feats[pos] = fit_physical_trail(c48, grid_banks[(cy, cx)][ob], inverted_scan=inverted)

        # Also extract unrotated 32x32 cutout for frozen_second & phase2_bamberg scoring
        col, row = int(round(x_s[k])) - 1, int(round(y_s[k])) - 1
        raw32 = mm[row - 16:row + 16, col - 16:col + 16].astype("int32") + bzero
        if inverted:
            raw32 = 65535 - raw32
        cuts32[pos] = np.clip(raw32, 0, 65535).astype("uint16")
        if ast_isolated[k] and ast_l_pred[k] >= 2.0:
            saved_48[int(pos)] = c48.astype("float16")

    # Score frozen_second (3-seed ensemble on int8 normalized cutouts) & plate_flaw_bamberg_v1 (phase2 3-seed ensemble)
    cuts_i8 = normalize_patch_i8(cuts32)
    f2_scores = np.mean([predict_frozen_second(m, cuts_i8) for m in f2_models], axis=0).astype("float32")

    mag_edges, _, _ = choose_plate_mag_edges(d, adaptive=False)
    psf_grid_i8, _ = build_plate_psf_grid(mm, d, mag_edges=mag_edges)
    if inverted:
        psf_grid_i8 = (-psf_grid_i8).astype("int8")
    _, psf22 = compute_local_psf_features(d, eval_idx)
    z9 = np.clip(np.nan_to_num(psf22[:, 13:22], nan=0.0), -15.0, 15.0).astype("float32") / 5.0
    gy, gx, mb = plate_grid_coords(x_s[eval_idx], y_s[eval_idx], d["mag_auto"][eval_idx], w_img, h_img, mag_edges=mag_edges)
    fake_f = {
        "patches_i8": cuts_i8, "psf_grids": psf_grid_i8[None],
        "plate_idx": np.zeros(len(eval_idx), dtype="int16"),
        "grid_cell": np.column_stack([gy, gx, mb]).astype("int8"), "z9": z9,
    }
    p2_scores = np.mean([predict_phase2_field(m, fake_f) for m in p2_models], axis=0).astype("float32")

    del mm, cuts32, cuts_i8, g_tree, det_tree
    gc.collect()
    if TMP_FITS.exists():
        TMP_FITS.write_bytes(b"")

    n_ge5_sb = sum(1 for a in ast_records if a["isolated_20arcsec"] and a["L_pred_px"] >= 5.0)
    n_ge5_match = int((ast_isolated[eval_idx] & (ast_l_pred[eval_idx] >= 5.0)).sum())
    n_gaia_total = int((elig & is_gaia_star).sum())

    meta = {
        "plate": pid, "archive": pinfo["archive"], "band": pinfo["band"], "night": pinfo["night"],
        "abs_beta": pinfo["abs_beta"], "exptime": pinfo["exptime"], "med_el_plate": round(med_el_plate, 3),
        "poorly_guided": poorly_guided, "inverted": inverted, "shape": [h_img, w_img],
        "n_elig_total": int(len(elig_idx)), "n_cand_soft": int(len(cand_idx)), "n_eval_saved": int(len(eval_idx)),
        "n_gaia_stars_elig": n_gaia_total,
        "n_skybot_iso_ge5px": n_ge5_sb, "n_matched_iso_ge5px": n_ge5_match,
        "asteroids": ast_records,
    }
    np.savez_compressed(
        out_npz,
        phys_feats=phys_feats,
        cat_feats=X_cat_all[eval_idx],
        t2_feats=X_t2_all[eval_idx],
        applause=np.nan_to_num(d["model_prediction"][eval_idx], nan=-1.0).astype("float32"),
        frozen_second=f2_scores,
        phase2_bamberg=p2_scores,
        is_soft_cand=cand_mask[eval_idx],
        is_gaia_star=is_gaia_star[eval_idx],
        ast_isolated=ast_isolated[eval_idx],
        ast_l_pred=ast_l_pred[eval_idx],
        ast_th_pred=ast_th_pred[eval_idx],
        theta_source=d["theta_source"][eval_idx].astype("float32"),
        elongation=d["elongation"][eval_idx].astype("float32"),
        mag_auto=d["mag_auto"][eval_idx].astype("float32"),
        meta_json=np.array(json.dumps(meta)),
    )
    out_meta.write_text(json.dumps(meta, indent=1) + "\n")
    print(
        f"  p{pid} (med_el={med_el_plate:.2f}, guided_bad={poorly_guided}): elig={len(elig_idx):,}, "
        f"soft_cand={len(cand_idx):,}, skybot_iso>=5px={n_ge5_sb}, matched={n_ge5_match}",
        flush=True,
    )
    return meta


def main() -> None:
    t0 = time.time()
    parts = json.loads((INPUTS / "track2_partitions.json").read_text())
    pilot = parts["pilot_32"]
    f2_models = load_frozen_second("second")
    p2_models = load_phase2_models(fuse=True)

    reports = [process_pilot_plate(p, f2_models, p2_models) for p in pilot]
    out = {
        "n_plates": len(reports),
        "total_skybot_iso_ge5px": sum(r.get("n_skybot_iso_ge5px", 0) for r in reports),
        "total_matched_iso_ge5px": sum(r.get("n_matched_iso_ge5px", 0) for r in reports),
        "plates": reports,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    out_path = RESULTS / "cycle2_track2_pilot_build.json"
    out_path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"\nTrack 2 32-plate pilot build done in {out['elapsed_seconds']}s: {out['total_matched_iso_ge5px']} matched >=5px trails -> {out_path}", flush=True)


if __name__ == "__main__":
    main()

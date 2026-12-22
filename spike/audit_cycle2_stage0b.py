"""Cycle 2 Stage 0B: Cross-archive 20-scan ground-truth, physics, and T0/T1 transfer audit.

Audits 5 candidate archives (208 Bamberg North, 101 Lippert, 103 1m-Spiegel, 106 AG,
102 Grosser Schmidt) with 2 disjoint fields (1 dense, 1 sparse) x 2 image plates each
(20 image scans total) + 12 independent physical reference plates per field (10 primary
+ 2 held-out contamination-audit references). Streams one FITS scan at a time via memmap
on /mnt/data (< 50 MB scan RAM) using one serial APPLAUSE TAP connection.
"""

from __future__ import annotations

import gc
import json
import math
import time
from collections import defaultdict

import astropy.units as u
import joblib
import numpy as np
from astropy.coordinates import SkyCoord
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingClassifier

from build_phase1_data import OPEN, OUT_ROOT, tap_query_ok
from cycle2_cross_archive_io import (
    AUDIT_ARCHIVES,
    AUDIT_DIR,
    FIELD_REP_DIR,
    MODEL_DIR,
    RESULTS,
    TMP_FITS,
    build_stage0b_manifest,
    chord,
    fetch_gaia_cone_pm,
    fetch_plate_det_by_proc,
    propagate_gaia,
    stream_scan_memmap,
    unit_vecs,
)
from data_set import FLAW, STAR
from eval_phase2 import load_phase2_models
from preprocessing import (
    build_plate_psf_grid,
    choose_plate_mag_edges,
    compute_local_psf_features,
    normalize_patch_i8,
    plate_grid_coords,
)
from train_phase2 import load_phase2_fields, predict_phase2_field

HALF = 16


def fit_bamberg_t0_t1():
    """Fit/load Bamberg-trained T0 (22-feat GBDT) and T1 (9-residual-only GBDT)."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    p_t0 = MODEL_DIR / "gbdt_t0_22feat.joblib"
    p_t1 = MODEL_DIR / "gbdt_t1_9resid.joblib"
    if p_t0.exists() and p_t1.exists():
        return joblib.load(p_t0), joblib.load(p_t1)

    print("Training Bamberg T0 (22-feat) and T1 (9-residual-only) GBDT baselines...", flush=True)
    fields = load_phase2_fields(["legacy_train", "round1_train_add"])
    X22, X9, y = [], [], []
    rng = np.random.default_rng(20261222)
    for f in fields:
        iso = f["iso20"]
        fl = np.flatnonzero((f["label"] == FLAW) & iso)
        st = np.flatnonzero((f["label"] == STAR) & iso)
        if len(st) > len(fl):
            st = rng.choice(st, len(fl), replace=False)
        take = np.concatenate([fl, st])
        fp = np.load(OUT_ROOT / "fields" / f["split"] / f"{f['name']}.npz", allow_pickle=False)["features_psf"]
        X22.append(fp[take])
        X9.append(f["z9"][take])
        y.append(f["label"][take])
    X22 = np.concatenate(X22); X9 = np.concatenate(X9); y = np.concatenate(y)
    t0 = HistGradientBoostingClassifier(max_iter=200, max_depth=6, random_state=0).fit(X22, y)
    t1 = HistGradientBoostingClassifier(max_iter=200, max_depth=6, random_state=0).fit(X9, y)
    joblib.dump(t0, p_t0); joblib.dump(t1, p_t1)
    print(f"  Trained T0 & T1 on {len(y):,} Bamberg rows -> {MODEL_DIR}", flush=True)
    return t0, t1


def matched90_fpr(scores: np.ndarray, labels: np.ndarray) -> dict:
    sm = labels == STAR
    fm = labels == FLAW
    if sm.sum() < 20 or fm.sum() < 20:
        return {"n_star": int(sm.sum()), "n_flaw": int(fm.sum()), "fpr90": None}
    thr = float(np.quantile(scores[sm], 0.10))
    return {
        "n_star": int(sm.sum()), "n_flaw": int(fm.sum()),
        "thr90": round(thr, 4),
        "star_keep": round(float((scores[sm] >= thr).mean()), 4),
        "fpr90": round(float((scores[fm] >= thr).mean()), 4),
    }


def audit_field(fld: dict, t0_gbdt, t1_gbdt, p2_models) -> dict:
    fid = fld["field_id"]
    aid = fld["archive"]
    FIELD_REP_DIR.mkdir(parents=True, exist_ok=True)
    rep_cache = FIELD_REP_DIR / f"{fid}.json"
    if rep_cache.exists():
        print(f"\n=== Loaded cached field report {fid} ===", flush=True)
        return json.loads(rep_cache.read_text())
    print(f"\n=== Auditing {fid} ({fld['archive_name']}, dens={fld['med_density']}, flim={fld['med_faint_limit']}) ===", flush=True)

    # 1. Fetch detections for image plates + up to 12 reference physical plates (10 primary + 2 audit)
    img_dets = []
    for pinfo in fld["images"]:
        d = fetch_plate_det_by_proc(pinfo["plate"], pinfo["scan_id"], full=True)
        if d is not None:
            img_dets.append((pinfo, d))
    if not img_dets:
        return {"field_id": fid, "archive": aid, "status": "no_usable_image_plates"}

    ref_dets = []
    for rinfo in fld["refs"]:
        d = fetch_plate_det_by_proc(rinfo["plate"], rinfo["scan_id"], full=False)
        if d is not None:
            ref_dets.append((rinfo, d))
        if len(ref_dets) >= 12:
            break
    if len(ref_dets) < 8:
        return {"field_id": fid, "archive": aid, "status": f"insufficient_refs_{len(ref_dets)}"}

    prim_refs = ref_dets[:-2]
    audit_refs = ref_dets[-2:]

    # 2. Fetch Gaia cone once covering the image plates' footprints to archive-appropriate depth
    all_ra = np.concatenate([d["ra"] for _, d in img_dets])
    all_dec = np.concatenate([d["dec"] for _, d in img_dets])
    c_ctr = SkyCoord(ra=fld["ra"] * u.deg, dec=fld["dec"] * u.deg)
    c_img_pts = SkyCoord(ra=all_ra[:: max(1, len(all_ra) // 2000)] * u.deg, dec=all_dec[:: max(1, len(all_dec) // 2000)] * u.deg)
    rad_deg = min(float(c_ctr.separation(c_img_pts).deg.max()) + 0.3, 25.0)
    max_flim = max(p["faint_limit"] for p, _ in img_dets)
    # Keep Gaia depth tight enough on ultra-dense Galactic fields (avoid 15M-star OOM while staying >=1.0 mag past faint_limit)
    g_max = min(19.5 if fld["med_density"] > 3500 else 20.5, max(16.0, max_flim + 1.0))
    if rad_deg > 12.0:
        g_max = min(g_max, 15.8)
    box_ra = (float(np.min(all_ra)) - 0.25, float(np.max(all_ra)) + 0.25)
    box_dec = (float(np.min(all_dec)) - 0.25, float(np.max(all_dec)) + 0.25)
    gaia_raw = fetch_gaia_cone_pm(fid, fld["ra"], fld["dec"], rad_deg, g_max, box_ra=box_ra, box_dec=box_dec)

    # Batch scan URLs for image plates
    sids = sorted({str(int(d["scan"])) for _, d in img_dets})
    scan_urls = {}
    for sid, fname in tap_query_ok(f"SELECT scan_id, filename_scan FROM applause_dr4.scan WHERE scan_id IN ({','.join(sids)})"):
        scan_urls[str(int(sid))] = fname
    time.sleep(0.3)

    # Pre-build reference KD-trees & WCS bounding boxes
    prim_trees = [(rinfo["plate"], cKDTree(unit_vecs(rd["ra"], rd["dec"])), rd["ra"], rd["dec"]) for rinfo, rd in prim_refs]
    audit_trees = [(rinfo["plate"], cKDTree(unit_vecs(rd["ra"], rd["dec"])), rd["ra"], rd["dec"]) for rinfo, rd in audit_refs]

    plate_reports = []
    field_scores = defaultdict(list)
    field_labels = []
    rng = np.random.default_rng(20261222 + aid)

    for pinfo, d in img_dets:
        pid = pinfo["plate"]
        pscale = pinfo["pixel_scale"]
        sigma = pinfo["sigma"] if math.isfinite(pinfo["sigma"]) else pscale
        r_assoc = float(np.clip(max(5.0 * sigma, 2.5 * pscale), 3.0, 30.0))
        r_veto = float(min(40.0, max(r_assoc * 1.5, 4.0 * pscale)))

        # Propagate Gaia to plate epoch
        gra, gdec = propagate_gaia(gaia_raw, pinfo["year_mid"])
        g_vecs = unit_vecs(gra, gdec)
        g_tree = cKDTree(g_vecs)

        here = unit_vecs(d["ra"], d["dec"])
        n_det = len(here)
        # Dynamic PSF-width isolation in pixels
        clean_mask = (d["sextractor_flags"] == 0) & np.isfinite(d["flux_radius"]) & (d["flux_radius"] > 0.5) & (d["flux_radius"] < 30.0)
        med_fr = float(np.median(d["flux_radius"][clean_mask])) if clean_mask.any() else 2.5
        iso_arcsec = float(np.clip(4.0 * med_fr * pscale, 6.0, 25.0))

        # Reference coverage & match counts (bounding box in tangent plane around plate center)
        c_p = SkyCoord(ra=pinfo["ra"] * u.deg, dec=pinfo["dec"] * u.deg)
        cover = np.zeros(n_det, dtype=np.int16)
        match = np.zeros(n_det, dtype=np.int16)
        near = np.zeros(n_det, dtype=np.int16)
        c_assoc = chord(r_assoc)
        c_veto = chord(r_veto)
        for _, rtree, rra, rdec in prim_trees:
            rmin_a, rmax_a = np.percentile(rra, (0.5, 99.5))
            rmin_d, rmax_d = np.percentile(rdec, (0.5, 99.5))
            # Handle RA wrap near 0/360 cleanly via chord to ref median if needed
            if rmax_a - rmin_a > 180.0:
                inside = (d["dec"] >= rmin_d) & (d["dec"] <= rmax_d)
            else:
                inside = (d["ra"] >= rmin_a) & (d["ra"] <= rmax_a) & (d["dec"] >= rmin_d) & (d["dec"] <= rmax_d)
            dist = rtree.query(here, distance_upper_bound=c_veto)[0]
            cover += inside
            match += inside & (dist < c_assoc)
            near += inside & (dist < c_veto)

        # Held-out 2 independent audit references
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

        # Gaia match & veto
        g_dist = g_tree.query(here, distance_upper_bound=c_veto)[0]

        # Local 6x6 astrometric cell screening on image coordinates
        x_lo, x_hi = float(np.nanmin(d["x_source"])), float(np.nanmax(d["x_source"]))
        y_lo, y_hi = float(np.nanmin(d["y_source"])), float(np.nanmax(d["y_source"]))
        gx_c = np.clip(((d["x_source"] - x_lo) / max(x_hi - x_lo, 1.0) * 6).astype(int), 0, 5)
        gy_c = np.clip(((d["y_source"] - y_lo) / max(y_hi - y_lo, 1.0) * 6).astype(int), 0, 5)
        # Check cell-wise Gaia recovery among clean bright detections + reference coverage >= 8
        bright_clean = clean_mask & np.isfinite(d["mag_auto"]) & (d["mag_auto"] <= np.nanpercentile(d["mag_auto"][clean_mask], 40))
        good_cell = np.zeros((6, 6), dtype=bool)
        valid_cell = np.zeros((6, 6), dtype=bool)
        for cy in range(6):
            for cx in range(6):
                cm = (gy_c == cy) & (gx_c == cx)
                if cm.sum() < 20:
                    continue
                valid_cell[cy, cx] = True
                cov_ok = np.median(cover[cm]) >= min(8, len(prim_refs))
                bc = cm & bright_clean
                g_rec = float((g_dist[bc] < c_assoc).mean()) if bc.sum() >= 5 else 0.0
                good_cell[cy, cx] = cov_ok and (g_rec >= 0.65)
        eligible_area_frac = float(good_cell[valid_cell].mean()) if valid_cell.any() else 0.0
        in_good = good_cell[gy_c, gx_c]

        # Empirical completeness magnitude cutoff: brightest bin where Gaia+repeat recovery drops below 50%
        mag_ok = np.isfinite(d["mag_auto"]) & in_good & (cover >= min(8, len(prim_refs)))
        mag_comp = float(np.nanpercentile(d["mag_auto"][mag_ok & (g_dist < c_assoc)], 95)) if (mag_ok & (g_dist < c_assoc)).any() else 99.0

        # Isolation (adaptive PSF width in arcsec)
        det_tree = cKDTree(here)
        c_iso = chord(iso_arcsec)
        # Vectorized neighbor count: 2nd nearest neighbor distance > c_iso
        d2_det = det_tree.query(here, k=2, distance_upper_bound=c_iso)[0][:, 1]
        d2_gaia = g_tree.query(here, k=2, distance_upper_bound=c_iso)[0][:, 1]
        iso_psf = (d2_det >= c_iso) & (d2_gaia >= c_iso)

        # Stream FITS via memmap (< 50 MB RAM!)
        try:
            mm, h_img, w_img, bzero = stream_scan_memmap(scan_urls[str(int(d["scan"]))])
        except Exception as exc:
            print(f"    scan failed {pid}: {repr(exc)[:140]}", flush=True)
            continue

        # Edge margin: adaptive 2.5% of scan min dim (capped [150, 350] px)
        edge_px = float(np.clip(0.025 * min(h_img, w_img), 150.0, 350.0))
        col = np.rint(d["x_source"]).astype(int) - 1
        row = np.rint(d["y_source"]).astype(int) - 1
        in_bounds = (d["dist_edge"] >= edge_px) & (col >= HALF) & (row >= HALF) & (col < w_img - HALF) & (row < h_img - HALF)

        # 3-class label contract
        min_cov = min(8, len(prim_refs))
        label = np.full(n_det, OPEN, dtype=np.int8)
        usable = in_bounds & in_good & (cover >= min_cov) & np.isfinite(d["mag_auto"])
        label[usable & (g_dist < c_assoc) & (match >= 0.30 * cover)] = STAR
        label[usable & (g_dist >= c_veto) & (near == 0) & (d["mag_auto"] <= mag_comp)] = FLAW

        # Shifted-position chance-match controls (8 shifts by 45" on up to 2,000 random usable positions)
        u_idx = np.flatnonzero(usable & iso_psf)
        samp = rng.choice(u_idx, min(len(u_idx), 1000), replace=False) if len(u_idx) else np.array([], int)
        ch_gaia_assoc, ch_gaia_veto, ch_audit = [], [], []
        if len(samp):
            s_ra, s_dec = d["ra"][samp], d["dec"][samp]
            cos_d = np.clip(np.cos(np.radians(s_dec)), 0.1, 1.0)
            for ang in np.linspace(0, 2 * math.pi, 8, endpoint=False):
                dra = (45.0 / 3600.0) * math.cos(ang) / cos_d
                ddec = (45.0 / 3600.0) * math.sin(ang)
                sv = unit_vecs((s_ra + dra) % 360.0, np.clip(s_dec + ddec, -89.9, 89.9))
                gd_s = g_tree.query(sv, distance_upper_bound=c_veto)[0]
                ch_gaia_assoc.append(float((gd_s < c_assoc).mean()))
                ch_gaia_veto.append(float((gd_s < c_veto).mean()))
                ah = np.zeros(len(sv), dtype=bool)
                for _, atree, _, _ in audit_trees:
                    ah |= atree.query(sv, distance_upper_bound=c_assoc)[0] < c_assoc
                ch_audit.append(float(ah.mean()))
        p_ch_gaia_assoc = float(np.mean(ch_gaia_assoc)) if ch_gaia_assoc else 0.0
        p_ch_gaia_veto = float(np.mean(ch_gaia_veto)) if ch_gaia_veto else 0.0
        p_ch_audit = float(np.mean(ch_audit)) if ch_audit else 0.0

        # Independent 2-reference flaw contamination estimate
        fl_aud = (label == FLAW) & iso_psf & (audit_cover >= 1)
        st_aud = (label == STAR) & iso_psf & (audit_cover >= 1)
        raw_fl_rep = float((audit_hit[fl_aud] >= 1).mean()) if fl_aud.any() else 0.0
        st_rep_eff = float((audit_hit[st_aud] >= 1).mean()) if st_aud.any() else 0.85
        est_contam = max(0.0, raw_fl_rep - p_ch_audit) / max(st_rep_eff, 0.2)

        # Sample compact detections (up to 2,500 stars + 2,500 flaws, brightness-stratified)
        st_idx = np.flatnonzero((label == STAR) & iso_psf)
        fl_idx = np.flatnonzero((label == FLAW) & iso_psf)
        take_s = rng.choice(st_idx, min(len(st_idx), 2500), replace=False) if len(st_idx) else np.array([], int)
        take_f = rng.choice(fl_idx, min(len(fl_idx), 2500), replace=False) if len(fl_idx) else np.array([], int)
        take = np.sort(np.concatenate([take_s, take_f]))

        # Infer polarity on bright clean stars BEFORE normalization
        pol_idx = take_s[: min(len(take_s), 200)]
        pol_vals = []
        for k in pol_idx:
            patch = mm[row[k] - HALF:row[k] + HALF, col[k] - HALF:col[k] + HALF].astype("int32") + bzero
            pol_vals.append(float(patch[14:18, 14:18].mean() - np.median(patch)))
        med_pol_raw = float(np.median(pol_vals)) if pol_vals else -1.0
        inverted = med_pol_raw > 0.0

        # Extract compact cutouts + adaptive local PSF grid
        if len(take) > 0:
            cuts = np.empty((len(take), 2 * HALF, 2 * HALF), dtype="uint16")
            for i_t, k in enumerate(take):
                raw_p = mm[row[k] - HALF:row[k] + HALF, col[k] - HALF:col[k] + HALF].astype("int32") + bzero
                if inverted:
                    raw_p = 65535 - raw_p
                cuts[i_t] = np.clip(raw_p, 0, 65535).astype("uint16")

            mag_edges, shifted_bins, med_mag = choose_plate_mag_edges(d, adaptive=True)
            grid_i8, _ = build_plate_psf_grid(mm, d, mag_edges=mag_edges)
            if inverted:
                grid_i8 = (-grid_i8).astype("int8")

            raw_f, psf_f = compute_local_psf_features(d, take)
            gy, gx, mb = plate_grid_coords(d["x_source"][take], d["y_source"][take], d["mag_auto"][take], w_img, h_img, mag_edges=mag_edges)
            cuts_i8 = normalize_patch_i8(cuts)
            pt_f = cuts_i8.astype("float32") / 16.0
        else:
            cuts_i8 = np.zeros((0, 2 * HALF, 2 * HALF), dtype="int8")
            pt_f = np.zeros((0, 2 * HALF, 2 * HALF), dtype="float32")
        del mm, g_tree, g_vecs, det_tree
        gc.collect()

        # Pixel physics diagnostics on stars vs flaws
        sm_t = label[take] == STAR
        fm_t = label[take] == FLAW
        s_ctr = float(np.median(pt_f[sm_t, 14:18, 14:18].mean((1, 2)))) if sm_t.any() else None
        f_ctr = float(np.median(pt_f[fm_t, 14:18, 14:18].mean((1, 2)))) if fm_t.any() else None
        s_dx = float(np.median(np.abs(np.diff(pt_f[sm_t, 10:22, 10:22], axis=2)).mean((1, 2)))) if sm_t.any() else None
        f_dx = float(np.median(np.abs(np.diff(pt_f[fm_t, 10:22, 10:22], axis=2)).mean((1, 2)))) if fm_t.any() else None
        s_bg = float(np.median(pt_f[sm_t, :6, :6].std((1, 2)))) if sm_t.any() else None

        # Score zero-shot baselines: APPLAUSE, T0 (22-feat GBDT), T1 (9-resid GBDT), Phase 2
        if len(take) > 0:
            AUDIT_DIR.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                AUDIT_DIR / f"{fid}_p{pid}.npz",
                patches_i8=cuts_i8,
                psf_grid_i8=grid_i8,
                grid_cell=np.column_stack([gy, gx, mb]).astype("int8"),
                features_raw=raw_f.astype("float32"),
                features_psf=psf_f.astype("float32"),
                label=label[take],
                mag_auto=d["mag_auto"][take].astype("float32"),
                applause=np.nan_to_num(d["model_prediction"][take], nan=-1.0).astype("float32"),
            )
            z9 = np.clip(np.nan_to_num(psf_f[:, 13:22], nan=0.0), -15.0, 15.0).astype("float32") / 5.0
            s_app = np.nan_to_num(d["model_prediction"][take], nan=-1.0).astype("float32")
            s_t0 = t0_gbdt.decision_function(psf_f).astype("float32")
            s_t1 = t1_gbdt.decision_function(z9).astype("float32")
            fake_f = {
                "patches_i8": cuts_i8,
                "psf_grids": grid_i8[None],
                "plate_idx": np.zeros(len(take), dtype="int16"),
                "grid_cell": np.column_stack([gy, gx, mb]).astype("int8"),
                "z9": z9,
            }
            s_p2 = np.mean([predict_phase2_field(m, fake_f) for m in p2_models], axis=0).astype("float32")
            field_scores["applause"].append(s_app)
            field_scores["t0_gbdt_22feat"].append(s_t0)
            field_scores["t1_gbdt_9resid"].append(s_t1)
            field_scores["phase2_bamberg"].append(s_p2)
            field_labels.append(label[take])

        # SExtractor flags audit
        flg = np.nan_to_num(d["sextractor_flags"], nan=-1).astype(int)
        flag0_frac = float((flg == 0).mean())

        rep = {
            "plate": pid, "scan_id": int(d["scan"]), "shape": [h_img, w_img], "bzero": bzero,
            "inverted_polarity": inverted, "med_pol_raw": round(med_pol_raw, 1),
            "n_det_total": n_det, "flag0_frac": round(flag0_frac, 3),
            "r_assoc_arcsec": round(r_assoc, 2), "r_veto_arcsec": round(r_veto, 2),
            "iso_psf_arcsec": round(iso_arcsec, 2), "med_flux_radius_px": round(med_fr, 2),
            "faint_limit": pinfo["faint_limit"], "gaia_g_max": round(g_max, 2), "mag_comp_95": round(mag_comp, 2),
            "eligible_area_frac": round(eligible_area_frac, 3),
            "n_star_iso": int(len(st_idx)), "n_flaw_iso": int(len(fl_idx)),
            "open_frac_usable": round(float((label[usable] == OPEN).mean()), 3) if usable.any() else 1.0,
            "chance_gaia_assoc": round(p_ch_gaia_assoc, 4),
            "chance_gaia_veto": round(p_ch_gaia_veto, 4),
            "chance_audit_ref": round(p_ch_audit, 4),
            "audit_raw_flaw_repeat": round(raw_fl_rep, 4),
            "audit_star_repeat_eff": round(st_rep_eff, 4),
            "est_flaw_contamination": round(est_contam, 4),
            "pixel_physics": {
                "star_center": round(s_ctr, 2) if s_ctr is not None else None,
                "flaw_center": round(f_ctr, 2) if f_ctr is not None else None,
                "star_dx": round(s_dx, 3) if s_dx is not None else None,
                "flaw_dx": round(f_dx, 3) if f_dx is not None else None,
                "star_bg_std": round(s_bg, 3) if s_bg is not None else None,
            },
        }
        plate_reports.append(rep)
        print(
            f"  plate {pid} ({h_img}x{w_img}, inv={inverted}): area={eligible_area_frac:.2f} | "
            f"stars={len(st_idx):,} flaws={len(fl_idx):,} | contam={est_contam*100:.1f}% (ch_g={p_ch_gaia_assoc*100:.1f}%) | "
            f"|dx| star={rep['pixel_physics']['star_dx']} flaw={rep['pixel_physics']['flaw_dx']}",
            flush=True,
        )

    transfer = {}
    if field_labels:
        yl = np.concatenate(field_labels)
        for mname, slist in field_scores.items():
            transfer[mname] = matched90_fpr(np.concatenate(slist), yl)
        print(
            f"  {fid} matched-90% FPR: "
            + ", ".join(f"{k}={v['fpr90']*100:.1f}%" for k, v in transfer.items() if v["fpr90"] is not None),
            flush=True,
        )
    fld_rep = {
        "field_id": fid, "archive": aid, "archive_name": fld["archive_name"],
        "density_tag": fld["density_tag"], "n_prim_refs": len(prim_refs), "n_audit_refs": len(audit_refs),
        "plates": plate_reports, "zero_shot_transfer_matched90": transfer,
    }
    if plate_reports:
        rep_cache.write_text(json.dumps(fld_rep, indent=1))
    del gaia_raw, prim_trees, audit_trees, img_dets, ref_dets
    gc.collect()
    return fld_rep


def main() -> None:
    t0 = time.time()
    manifest = build_stage0b_manifest()
    t0_gbdt, t1_gbdt = fit_bamberg_t0_t1()
    p2_models = load_phase2_models(fuse=True)

    results = {"archives": {}, "elapsed_seconds": 0.0}
    for aid, name, _ in AUDIT_ARCHIVES:
        f_reps = []
        for fld in manifest["archives"][str(aid)]:
            f_reps.append(audit_field(fld, t0_gbdt, t1_gbdt, p2_models))
        all_p = [p for f in f_reps for p in f.get("plates", [])]
        mean_area = float(np.mean([p["eligible_area_frac"] for p in all_p])) if all_p else 0.0
        mean_contam = float(np.mean([p["est_flaw_contamination"] for p in all_p])) if all_p else 1.0
        tot_flaws = sum(p["n_flaw_iso"] for p in all_p)
        tot_stars = sum(p["n_star_iso"] for p in all_p)
        passed = bool(len(all_p) >= 2 and mean_area >= 0.70 and mean_contam < 0.10 and tot_flaws >= 200 and tot_stars >= 500)
        results["archives"][str(aid)] = {
            "name": name, "n_plates_audited": len(all_p),
            "mean_eligible_area_frac": round(mean_area, 3),
            "mean_est_contamination": round(mean_contam, 4),
            "total_iso_stars": tot_stars, "total_iso_flaws": tot_flaws,
            "gate_passed": passed, "fields": f_reps,
        }

    # Remove single scratch scan file so disk stays clean
    if TMP_FITS.exists():
        TMP_FITS.write_bytes(b"")

    n_pass = sum(1 for v in results["archives"].values() if v["gate_passed"])
    deep_pass = any(results["archives"][str(a)]["gate_passed"] for a in (103, 102))
    results["summary"] = {
        "archives_passed": n_pass, "archives_total": len(AUDIT_ARCHIVES),
        "deep_archive_passed": deep_pass,
        "stage0b_gate_passed": bool(n_pass >= 4 and deep_pass),
    }
    results["elapsed_seconds"] = round(time.time() - t0, 1)
    out_path = RESULTS / "cycle2_stage0b_cross_archive_audit.json"
    out_path.write_text(json.dumps(results, indent=1) + "\n")
    print("\n=== STAGE 0B SUMMARY ===")
    print(json.dumps(results["summary"], indent=2))
    print(f"Saved -> {out_path} ({results['elapsed_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()

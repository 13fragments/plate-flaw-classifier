"""Single-use sealed confirmation of frozen T2_multi on 301 (Tartu) and 401 (Tautenburg 2m Schmidt).

Zero FITS downloads, zero retraining, zero threshold changes.
Handles 401's 5-strip physical glass plates cleanly:
  - Fetches all solved strips of a physical plate_id with 1 metadata SQL JOIN + polite 2.5-3.5s spacing.
  - Computes T2/T0/T1 features per strip in each strip's own SExtractor frame.
  - Deduplicates strip-overlap detections within each physical plate_id via a 2.0" sky KD-tree
    keeping the detection with larger dist_edge (strictly inference-available).
  - Deduplicates each reference physical plate's strips identically so each independent glass plate
    contributes at most +1 to coverage/repeat counts, never self-matching across strips.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import astropy.units as u
import joblib
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
from scipy.spatial import cKDTree

from build_cycle2_track1_data import _gaia_to_plate_cells, fetch_plate_catalog
from build_phase1_data import OPEN
from cycle2_confirm_401_io import (
    DET_CONF_DIR,
    FIELD_CONF_DIR,
    deduplicate_plate_strips,
    fetch_401_physical_plate,
    inside_boxes,
)
from cycle2_cross_archive_io import (
    INPUTS,
    RESULTS,
    chord,
    fetch_gaia_cone_pm,
    propagate_gaia,
    unit_vecs,
)
from data_set import FLAW, STAR
from eval_cycle2_track1 import (
    MODEL_OUT,
    apply_upper_mode_adaptation,
    eval_operating_masks,
    paired_field_bootstrap_ratio,
    score_field,
)
from features_t2 import compute_t2_features
from preprocessing import compute_local_psf_features

EXPECTED_SHA256 = "7c226b29c149957aaca59959a8e77c139cd975c42a66c941a13e6f36419993c1"
FROZEN_TAU_GLOBAL = 0.1959
FROZEN_MU_GLOBAL = 5.1125
FROZEN_SLOPE = 0.50


def build_confirm_field(fld: dict) -> dict:
    """Build catalog-only labeled + unsupervised-anchor dataset for one sealed 301 or 401 field."""
    aid = int(fld["archive"])
    fid = fld["field_id"]
    out_dir = FIELD_CONF_DIR / f"arch_{aid}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_npz = out_dir / f"{fid}.npz"
    out_meta = out_dir / f"{fid}.json"
    if out_npz.exists() and out_meta.exists():
        return json.loads(out_meta.read_text())

    print(f"\n=== Sealed Confirm {fid} (arch {aid}, dens={fld['med_density']}, flim={fld['med_faint_limit']}) ===", flush=True)
    is_401 = aid == 401
    img_dets = []
    for pinfo in fld["images"]:
        d = fetch_401_physical_plate(pinfo, full_t2=True) if is_401 else fetch_plate_catalog(pinfo["plate"], pinfo["scan_id"], full_t2=True)
        if d is not None:
            img_dets.append((pinfo, d))
    if not img_dets:
        return {"field_id": fid, "archive": aid, "status": "no_img_plates"}

    ref_dets = []
    for rinfo in fld["refs"]:
        d = fetch_401_physical_plate(rinfo, full_t2=False) if is_401 else fetch_plate_catalog(rinfo["plate"], rinfo["scan_id"], full_t2=False)
        if d is not None:
            ref_dets.append((rinfo, d))
        if len(ref_dets) >= 12:
            break
    if len(ref_dets) < 8:
        return {"field_id": fid, "archive": aid, "status": f"few_refs_{len(ref_dets)}"}

    prim_refs, audit_refs = ref_dets[:-2], ref_dets[-2:]

    all_ra = np.concatenate([d["ra"] for _, d in img_dets])
    all_dec = np.concatenate([d["dec"] for _, d in img_dets])
    c_ctr = SkyCoord(ra=fld["ra"] * u.deg, dec=fld["dec"] * u.deg)
    c_pts = SkyCoord(ra=all_ra[:: max(1, len(all_ra) // 2000)] * u.deg, dec=all_dec[:: max(1, len(all_dec) // 2000)] * u.deg)
    rad_deg = min(float(c_ctr.separation(c_pts).deg.max()) + 0.3, 18.0)
    max_flim = max(p["faint_limit"] for p, _ in img_dets)
    g_max = min(19.5 if fld["med_density"] > 3000 else 20.5, max(16.0, max_flim + 1.0))
    if rad_deg > 12.0:
        g_max = min(g_max, 15.8)
    box_ra = (float(np.min(all_ra)) - 0.25, float(np.max(all_ra)) + 0.25)
    box_dec = (float(np.min(all_dec)) - 0.25, float(np.max(all_dec)) + 0.25)
    gaia_raw = fetch_gaia_cone_pm(fid, fld["ra"], fld["dec"], rad_deg, g_max, box_ra=box_ra, box_dec=box_dec)

    def _make_ref_entry(rinfo, rd):
        boxes = rd["strip_boxes"] if is_401 else [[
            float(np.percentile(rd["ra"], 0.5)), float(np.percentile(rd["ra"], 99.5)),
            float(np.percentile(rd["dec"], 0.5)), float(np.percentile(rd["dec"], 99.5)),
        ]]
        return (rinfo["plate"], cKDTree(unit_vecs(rd["ra"], rd["dec"])), boxes)

    prim_trees = [_make_ref_entry(r, rd) for r, rd in prim_refs]
    audit_trees = [_make_ref_entry(r, rd) for r, rd in audit_refs]

    rng = np.random.default_rng(20261223 + aid * 100 + len(fid))
    chunks = {k: [] for k in ("X_t2", "X_t0", "applause", "label", "iso_psf", "mag_auto", "mag_rank", "plate_idx", "sample_weight")}
    anc_chunks = {k: [] for k in ("X_t2", "X_t0", "mag_rank", "plate_idx")}
    plate_ids, plate_reports = [], []

    for pinfo, d in img_dets:
        pid = int(pinfo["plate"])
        pscale = float(pinfo["pixel_scale"])
        sigma = float(pinfo["sigma"]) if math.isfinite(float(pinfo["sigma"])) else pscale
        r_assoc = float(np.clip(max(5.0 * sigma, 2.5 * pscale), 2.5, 30.0))
        r_veto = float(min(40.0, max(r_assoc * 1.5, 4.0 * pscale)))
        c_assoc, c_veto = chord(r_assoc), chord(r_veto)

        gra, gdec = propagate_gaia(gaia_raw, pinfo["year_mid"])
        g_tree = cKDTree(unit_vecs(gra, gdec))
        here = unit_vecs(d["ra"], d["dec"])
        n_det = len(here)

        if is_401:
            X_t2_all, X_t0_all, anc_mask, mag_rank_all = d["X_t2"], d["X_t0"], d["anc_mask"].astype(bool), d["mag_rank"]
            med_fr, edge_px = float(d["med_fr"]), float(d["edge_px"])
            applause_all = d["applause"]
        else:
            X_t2_all, anc_mask, mag_rank_all, t2_st = compute_t2_features(d, float(pinfo["width"]), float(pinfo["height"]))
            _, X_t0_all = compute_local_psf_features(d, np.arange(n_det, dtype=int))
            med_fr, edge_px = float(t2_st["med_fr"]), float(t2_st["edge_px"])
            applause_all = np.nan_to_num(d["model_prediction"], nan=-1.0).astype("float32")
        iso_arcsec = float(np.clip(4.0 * med_fr * pscale, 5.0, 25.0))

        cover = np.zeros(n_det, dtype=np.int16)
        match = np.zeros(n_det, dtype=np.int16)
        near = np.zeros(n_det, dtype=np.int16)
        for _, rtree, boxes in prim_trees:
            inside = inside_boxes(d["ra"], d["dec"], boxes)
            dist = rtree.query(here, distance_upper_bound=c_veto)[0]
            cover += inside
            match += inside & (dist < c_assoc)
            near += inside & (dist < c_veto)

        audit_cover = np.zeros(n_det, dtype=np.int16)
        audit_hit = np.zeros(n_det, dtype=np.int16)
        for _, atree, boxes in audit_trees:
            inside = inside_boxes(d["ra"], d["dec"], boxes)
            dist = atree.query(here, distance_upper_bound=c_assoc)[0]
            audit_cover += inside
            audit_hit += inside & (dist < c_assoc)

        min_cov = min(8, len(prim_refs))
        if is_401:
            # Per-strip Gaia->plate 6x6 cell screening unioned across the 5 strips!
            in_good = np.zeros(n_det, dtype=bool)
            areas = []
            for sid_s, hdr in d["strip_wcs"].items():
                sm = d["scan_id"] == int(sid_s)
                if sm.sum() < 50:
                    continue
                sub_d = {"x_source": d["x_source"][sm], "y_source": d["y_source"][sm], "ra": d["ra"][sm], "dec": d["dec"][sm]}
                wcs_s = WCS(fits.Header.fromstring(hdr.replace("\\n", "\n"), sep="\n"))
                g_sub, a_sub = _gaia_to_plate_cells(
                    sub_d, gra, gdec, gaia_raw["g"], wcs_s, cover[sm], min_cov, c_assoc, pinfo["faint_limit"],
                    float(np.nanmin(sub_d["x_source"])), float(np.nanmax(sub_d["x_source"])),
                    float(np.nanmin(sub_d["y_source"])), float(np.nanmax(sub_d["y_source"])),
                )
                in_good[sm] = g_sub
                areas.append(a_sub)
            true_area = float(np.mean(areas)) if areas else 0.0
        else:
            wcs = WCS(fits.Header.fromstring(d["header_wcs"].replace("\\n", "\n"), sep="\n"))
            in_good, true_area = _gaia_to_plate_cells(
                d, gra, gdec, gaia_raw["g"], wcs, cover, min_cov, c_assoc, pinfo["faint_limit"],
                float(np.nanmin(d["x_source"])), float(np.nanmax(d["x_source"])),
                float(np.nanmin(d["y_source"])), float(np.nanmax(d["y_source"])),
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

        u_idx = np.flatnonzero(usable & iso_psf)
        samp = rng.choice(u_idx, min(len(u_idx), 600), replace=False) if len(u_idx) else np.array([], int)
        ch_aud = []
        if len(samp):
            s_ra, s_dec = d["ra"][samp], d["dec"][samp]
            cos_d = np.clip(np.cos(np.radians(s_dec)), 0.1, 1.0)
            for ang in np.linspace(0, 2 * math.pi, 8, endpoint=False):
                sv = unit_vecs((s_ra + (45.0 / 3600.0) * math.cos(ang) / cos_d) % 360.0, np.clip(s_dec + (45.0 / 3600.0) * math.sin(ang), -89.9, 89.9))
                ah = np.zeros(len(sv), dtype=bool)
                for _, atree, _ in audit_trees:
                    ah |= atree.query(sv, distance_upper_bound=c_assoc)[0] < c_assoc
                ch_aud.append(float(ah.mean()))
        p_ch_aud = float(np.mean(ch_aud)) if ch_aud else 0.0
        fl_aud = (label == FLAW) & iso_psf & (audit_cover >= 1)
        st_aud = (label == STAR) & iso_psf & (audit_cover >= 1)
        raw_fl_rep = float((audit_hit[fl_aud] >= 1).mean()) if fl_aud.any() else 0.0
        st_rep_eff = float((audit_hit[st_aud] >= 1).mean()) if st_aud.any() else 0.85
        est_contam = max(0.0, raw_fl_rep - p_ch_aud) / max(st_rep_eff, 0.2)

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
            chunks["applause"].append(applause_all[take])
            chunks["label"].append(label[take])
            chunks["iso_psf"].append(iso_psf[take])
            chunks["mag_auto"].append(d["mag_auto"][take].astype("float32"))
            chunks["mag_rank"].append(mag_rank_all[take])
            chunks["plate_idx"].append(np.full(len(take), p_slot, dtype="int16"))
            chunks["sample_weight"].append(wts)

        anc_idx = np.flatnonzero(anc_mask)
        if len(anc_idx):
            anc_take = rng.choice(anc_idx, min(len(anc_idx), 2500), replace=False)
            anc_chunks["X_t2"].append(X_t2_all[anc_take])
            anc_chunks["X_t0"].append(X_t0_all[anc_take])
            anc_chunks["mag_rank"].append(mag_rank_all[anc_take])
            anc_chunks["plate_idx"].append(np.full(len(anc_take), p_slot, dtype="int16"))

        rep = {
            "plate": pid, "faint_limit": round(pinfo["faint_limit"], 2),
            "true_area": round(true_area, 3), "est_contam": round(est_contam, 4),
            "n_det": n_det, "n_anchors": int(anc_mask.sum()),
            "n_star_iso": int(len(st_iso)), "n_flaw_iso": int(len(fl_iso)), "n_open_usable": int(len(op_use)),
        }
        if is_401:
            rep["n_strips_loaded"] = int(d["n_strips_loaded"])
            rep["dedup_removed"] = int(d["n_pre_dedup"] - d["n_post_dedup"])
        plate_reports.append(rep)
        print(
            f"  p{pid}: area={true_area:.2f}, contam={est_contam*100:.2f}%, "
            f"stars={len(st_iso):,}, flaws={len(fl_iso):,}, open={len(op_use):,}"
            + (f", strips={rep['n_strips_loaded']} (-{rep['dedup_removed']:,} ovl)" if is_401 else ""),
            flush=True,
        )
        del g_tree, det_tree
        gc.collect()

    meta = {"field_id": fid, "archive": aid, "native_refs": fld["native_refs"], "plates": plate_reports}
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


def evaluate_sealed_archive(aid: int, fields_meta: list[dict], models: dict) -> dict:
    """Run frozen single-use confirmation metrics on one sealed archive."""
    out_dir = FIELD_CONF_DIR / f"arch_{aid}"
    loaded = []
    for m in fields_meta:
        p = out_dir / f"{m['field_id']}.npz"
        if not p.exists():
            continue
        z = np.load(p, allow_pickle=False)
        d = {k: z[k] for k in z.files if k != "meta_json"}
        d["field_id"] = m["field_id"]
        d["meta"] = json.loads(str(z["meta_json"].item()))
        d["X_t1"] = np.clip(np.nan_to_num(d["X_t0"][:, 13:22], nan=0.0), -15.0, 15.0).astype("float32") / 5.0
        d["anchor_X_t1"] = np.clip(np.nan_to_num(d["anchor_X_t0"][:, 13:22], nan=0.0), -15.0, 15.0).astype("float32") / 5.0
        st = (d["iso_psf"] & (d["label"] == STAR)).sum()
        fl = (d["iso_psf"] & (d["label"] == FLAW)).sum()
        if st >= 50 and fl >= 50:
            loaded.append(d)

    all_plates = [p for f in loaded for p in f["meta"]["plates"]]
    mean_contam = float(np.mean([p["est_contam"] for p in all_plates])) if all_plates else 1.0
    mean_area = float(np.mean([p["true_area"] for p in all_plates])) if all_plates else 0.0

    def _run_subset(sub_fields: list[dict]) -> dict:
        if not sub_fields:
            return {"n_fields": 0}
        app_sc = [score_field(None, f, "applause")[0] for f in sub_fields]
        res = {"n_fields": len(sub_fields), "matched90_vs_applause": {}, "fixed_cutoff": {}, "unsupervised_upper_mode": {}}
        res["fixed_cutoff"]["applause_0.9"] = eval_operating_masks(sub_fields, [s >= 0.90 for s in app_sc])
        res["matched90_vs_applause"]["applause"] = paired_field_bootstrap_ratio(sub_fields, app_sc, app_sc)

        for name, (clf, fkey, tau_g, mu_g) in models.items():
            scored = [score_field(clf, f, fkey) for f in sub_fields]
            sm = [x[0] for x in scored]
            sa = [x[1] for x in scored]
            res["matched90_vs_applause"][name] = paired_field_bootstrap_ratio(sub_fields, sm, app_sc)
            res["fixed_cutoff"][name] = eval_operating_masks(sub_fields, [s >= tau_g for s in sm])
            um = [apply_upper_mode_adaptation(f, s, a, tau_g, mu_g, slope=FROZEN_SLOPE) for f, s, a in zip(sub_fields, sm, sa)]
            res["unsupervised_upper_mode"][name] = eval_operating_masks(sub_fields, um)
        # Per-field wins for T2_multi
        clf_t2 = models["t2_multi"][0]
        wins = 0
        for f, sa_app in zip(sub_fields, app_sc):
            iso, lbl, w = f["iso_psf"], f["label"], f["sample_weight"]
            st, fl = iso & (lbl == STAR), iso & (lbl == FLAW)
            st2 = clf_t2.decision_function(f["X_t2"])
            def _f90(sc):
                o = np.argsort(sc[st])
                cdf = np.cumsum(w[st][o]) / w[st].sum()
                thr = sc[st][o[np.searchsorted(cdf, 0.10)]]
                return float(w[fl][sc[fl] >= thr].sum() / w[fl].sum())
            if _f90(st2) < _f90(sa_app):
                wins += 1
        res["t2_multi_field_wins"] = f"{wins}/{len(sub_fields)}"
        return res

    full_res = _run_subset(loaded)
    native_only = _run_subset([f for f in loaded if f["meta"].get("native_refs", True)]) if aid == 301 else None

    # Independent archive pass gate check
    m90 = full_res.get("matched90_vs_applause", {}).get("t2_multi", {})
    um = full_res.get("unsupervised_upper_mode", {}).get("t2_multi", {})
    app09 = full_res.get("fixed_cutoff", {}).get("applause_0.9", {})
    g_label = bool(mean_contam < 0.10 and len(loaded) >= 8)
    g_rank = bool(m90.get("reduction_pct", 0.0) >= 30.0 and m90.get("ci95_ratio", [9, 9])[1] < 1.0)
    g_adapt = bool(
        um.get("star_keep", 0.0) >= 0.85
        and um.get("faint_star_keep", 0.0) >= app09.get("faint_star_keep", 1.0) - 0.03
        and um.get("flaw_fpr", 1.0) < app09.get("flaw_fpr", 0.0)
    )
    return {
        "archive": aid,
        "n_usable_fields": len(loaded),
        "n_plates": len(all_plates),
        "mean_area": round(mean_area, 3),
        "mean_est_contam": round(mean_contam, 4),
        "total_iso_stars": sum(p["n_star_iso"] for p in all_plates),
        "total_iso_flaws": sum(p["n_flaw_iso"] for p in all_plates),
        "all_fields": full_res,
        "native_fields_only": native_only,
        "gates": {"label_integrity": g_label, "rank_ge30pct": g_rank, "deployed_adapt": g_adapt, "archive_passed": bool(g_label and g_rank and g_adapt)},
    }


def main() -> None:
    t0 = time.time()
    # Verify exact frozen model SHA-256 before unsealing
    m_path = MODEL_OUT / "t2_multi.joblib"
    sha = hashlib.sha256(m_path.read_bytes()).hexdigest()
    assert sha == EXPECTED_SHA256, f"Frozen t2_multi SHA-256 mismatch: {sha}"
    print(f"Verified frozen t2_multi.joblib SHA-256: {sha}", flush=True)

    manifest = json.loads((INPUTS / "cycle2_confirm_301_401_manifest.json").read_text())
    only = sys.argv[1] if len(sys.argv) > 1 else "all"

    built = {}
    for aid_s in ("301", "401"):
        if only != "all" and only != aid_s:
            continue
        built[aid_s] = [build_confirm_field(fld) for fld in manifest["archives"][aid_s]["fields"]]

    if only != "all":
        print(f"Partial build for archive {only} complete ({round(time.time() - t0, 1)}s).", flush=True)
        return

    models = {
        "t2_multi": (joblib.load(MODEL_OUT / "t2_multi.joblib"), "X_t2", FROZEN_TAU_GLOBAL, FROZEN_MU_GLOBAL),
        "t0_bamberg": (joblib.load(MODEL_OUT / "t0_bamberg.joblib"), "X_t0", 0.3578, 5.1125),
        "t1_multi": (joblib.load(MODEL_OUT / "t1_multi.joblib"), "X_t1", -0.0725, 2.3942),
    }

    r301 = evaluate_sealed_archive(301, built["301"], models)
    r401 = evaluate_sealed_archive(401, built["401"], models)

    # Single-core end-to-end speed benchmark (feature computation + scoring) on a cached 401 physical plate
    speed_401 = {}
    p401_files = sorted(DET_CONF_DIR.glob("p*_full.npz"), key=lambda p: p.stat().st_size, reverse=True)
    if p401_files:
        os.environ["OMP_NUM_THREADS"] = "1"
        z = np.load(p401_files[0], allow_pickle=False)
        X_s = z["X_t2"]
        f_sec = float(z["t2_feat_sec"].item()) if "t2_feat_sec" in z.files else 0.0
        ts0 = time.perf_counter()
        _ = models["t2_multi"][0].decision_function(X_s)
        ts1 = time.perf_counter()
        tot_s = f_sec + (ts1 - ts0)
        speed_401 = {
            "file": p401_files[0].name, "n_det": int(len(X_s)),
            "feat_sec": round(f_sec, 3), "score_sec_1core": round(ts1 - ts0, 3),
            "end_to_end_candidates_per_sec": round(len(X_s) / max(tot_s, 1e-6), 1),
        }

    p301, p401 = r301["gates"]["archive_passed"], r401["gates"]["archive_passed"]
    mean_star = 0.5 * (
        r301["all_fields"]["unsupervised_upper_mode"]["t2_multi"]["star_keep"]
        + r401["all_fields"]["unsupervised_upper_mode"]["t2_multi"]["star_keep"]
    )
    verdict = "PASS_PORTABLE_APPLAUSE" if (p301 and p401 and mean_star >= 0.90) else ("PARTIAL_SCOPE" if (p301 or p401) else "FAIL")

    report = {
        "frozen_model_sha256": sha,
        "frozen_params": {"tau_global": FROZEN_TAU_GLOBAL, "mu_global": FROZEN_MU_GLOBAL, "slope": FROZEN_SLOPE},
        "301_tartu": r301,
        "401_tautenburg": r401,
        "speed_401_score_1core": speed_401,
        "overall": {"pass_301": p301, "pass_401": p401, "equal_archive_mean_star_keep": round(mean_star, 4), "verdict": verdict},
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    out_path = RESULTS / "cycle2_confirm_301_401_eval.json"
    out_path.write_text(json.dumps(report, indent=1) + "\n")
    print("\n=== SEALED CONFIRMATION 301 & 401 SUMMARY ===")
    print(json.dumps(report["overall"], indent=2))
    print(f"Saved -> {out_path} ({report['elapsed_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()

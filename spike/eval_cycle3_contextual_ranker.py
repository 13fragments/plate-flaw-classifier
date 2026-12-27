"""Cycle 3 Phase 2B: Reconciled low-RAM (<500 MB) zero-pixel two-queue contextual ranker evaluation.

Imports canonical routing and ranking primitives directly from rank_applause_candidates.py and
verifies exact CLI parity via spike/verify_ranker_cli_parity.py. Strictly authorized dev sets
only (102, 106, Bamberg dev_expanded); zero FITS downloads, zero retraining, zero sealed sets.
"""
from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from astropy.io import fits
from astropy.wcs import WCS
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from build_cycle2_track1_data import T1_DIR, _gaia_to_plate_cells
from build_phase1_data import OPEN, fetch_gaia_field
from cycle2_cross_archive_io import GAIA_DIR, INPUTS, RESULTS
from data_set import FLAW, STAR
from features_t2 import compute_t2_features
from rank_applause_candidates import FieldAccum, _box_from_coords, _inside_box, chord, load_gaia, propagate_gaia, route_plate_detections, unit_vecs
from verify_ranker_cli_parity import compute_tau_rs, resolve_ref_paths, run_parity_checks

VSX_CACHE = T1_DIR / "cycle3_vsx_cache.json"
TOP_KS = (10, 50, 100, 500)


def _summarize_field_acc(
    acc: FieldAccum, gaia_g: np.ndarray, vsx_by_gid: dict[int, list[dict]], all_vsx_meta: dict[str, dict],
) -> tuple[dict, list[dict], dict]:
    fr = acc.compute_field_ranks()
    n_stars = fr["n_stars"]
    if n_stars == 0:
        return {"n_stars": 0, "n_vsx_total": len(all_vsx_meta), "n_vsx_in_qA": 0}, [], {}

    seen, k, multi = fr["seen"], fr["k"], fr["multi"]
    swings, mz, sc_multi = fr["swings"], fr["mz"], fr["sc_multi"]
    r_multi, r_single, r_score, n_flg = fr["r_multi"], fr["r_single"], fr["r_score"], fr["n_flagged"]

    ord_m = np.argsort(r_multi)
    audit = {}
    for topk in (10, 50):
        sl = ord_m[: min(topk, n_stars)]
        g_sl = gaia_g[seen[sl]]
        audit[f"top_{topk}"] = {
            "n": len(sl), "n_any_flagged": int((n_flg[sl] > 0).sum()),
            "n_multi_epoch": int(multi[sl].sum()),
            "n_bright_g_lt_11": int((np.isfinite(g_sl) & (g_sl < 11.0)).sum()),
            "median_swing_mag": round(float(np.median(swings[sl])), 2) if len(sl) else None,
        }

    rows, seen_names = [], set()
    for gid, infos in vsx_by_gid.items():
        pos_idx = int(np.searchsorted(seen, gid))
        hit = pos_idx < n_stars and int(seen[pos_idx]) == gid
        for info in infos:
            nm = info["name"]
            if nm in seen_names:
                continue
            seen_names.add(nm)
            if hit:
                rows.append({
                    "name": nm, "type": info["type"], "field": info["field"], "archive": info["archive"],
                    "in_qA": True, "n_field_stars": n_stars, "k_epochs": int(k[pos_idx]),
                    "n_flagged_epochs": int(n_flg[pos_idx]), "swing_mag": round(float(swings[pos_idx]), 2),
                    "sigma_pair": round(float(fr["sigma_pair"]), 3), "z_swing": round(float(sc_multi[pos_idx]), 2),
                    "max_z_gaia": round(float(mz[pos_idx]), 2), "rank_a_multi": int(r_multi[pos_idx]),
                    "rank_a_single": int(r_single[pos_idx]), "rank_score_only": int(r_score[pos_idx]),
                })

    for nm, info in all_vsx_meta.items():
        if nm not in seen_names:
            rows.append({
                "name": nm, "type": info["type"], "field": info["field"], "archive": info["archive"],
                "in_qA": False, "n_field_stars": n_stars, "k_epochs": 0, "n_flagged_epochs": 0,
                "swing_mag": None, "sigma_pair": round(float(fr["sigma_pair"]), 3),
                "z_swing": None, "max_z_gaia": None, "rank_a_multi": None, "rank_a_single": None, "rank_score_only": None,
            })
    return {
        "n_stars": n_stars, "n_multi_epoch_stars": int(multi.sum()),
        "sigma_pair": round(float(fr["sigma_pair"]), 3),
        "n_vsx_total": len(all_vsx_meta), "n_vsx_in_qA": sum(r["in_qA"] for r in rows),
    }, rows, audit


def _record_vsx_plate(
    aid: int, fid: str, pid: int, targets: list[dict], t_ra: np.ndarray, t_dec: np.ndarray, t_vecs: np.ndarray,
    wcs: WCS, edge_px: float, w_px: float, h_px: float, here: np.ndarray, c_vsx: float,
    interior: np.ndarray, keep_t2: np.ndarray, keep_app: np.ndarray, g_idx: np.ndarray,
    rt_t2: dict, rt_app: dict, v_gid_t2: dict, v_gid_app: dict, v_meta: dict, epoch_records: list[dict],
) -> None:
    if not targets:
        return
    tx, ty = wcs.all_world2pix(t_ra, t_dec, 1)
    elig = np.flatnonzero(np.isfinite(tx) & np.isfinite(ty) & (tx >= edge_px) & (tx <= w_px - edge_px) & (ty >= edge_px) & (ty <= h_px - edge_px))
    if not len(elig):
        return
    dists, inds = cKDTree(here).query(t_vecs[elig], k=1, distance_upper_bound=c_vsx)
    for kl, ti in enumerate(elig):
        if not math.isfinite(float(dists[kl])) or float(dists[kl]) >= c_vsx:
            continue
        di = int(inds[kl])
        if not interior[di]:
            continue
        t = targets[int(ti)]
        v_meta[t["name"]] = {"name": t["name"], "type": t["type"], "field": fid, "archive": aid}
        if not keep_t2[di]:
            ql = "rejected_t2"
        elif rt_t2["qA_mask"][di]:
            ql = "A"
        elif rt_t2["qB1_mask"][di]:
            ql = "B1"
        elif rt_t2["qB2_mask"][di]:
            ql = "B2"
        elif rt_t2["qB_unverified_mask"][di]:
            ql = "B_unv"
        else:
            ql = "C"
        pt, pa = int(rt_t2["pos_in_qA"][di]), int(rt_app["pos_in_qA"][di])
        if pt >= 0:
            v_gid_t2.setdefault(int(g_idx[di]), []).append(v_meta[t["name"]])
        if pa >= 0:
            v_gid_app.setdefault(int(g_idx[di]), []).append(v_meta[t["name"]])
        epoch_records.append({
            "archive": aid, "field": fid, "plate": pid, "name": t["name"], "type": t["type"],
            "keep_t2": bool(keep_t2[di]), "keep_app": bool(keep_app[di]), "queue": ql,
            "n_qA_t2": len(rt_t2["qA_idx"]), "n_qA_app": len(rt_app["qA_idx"]),
            "z_gaia_t2": None if pt < 0 else round(float(rt_t2["z_gaia"][pt]), 2),
            "rank_plate_t2_z": None if pt < 0 else int(rt_t2["rank_a_single"][pt]),
            "rank_plate_t2_logit": None if pt < 0 else int(rt_t2["rank_score"][pt]),
            "rank_plate_app_z": None if pa < 0 else int(rt_app["rank_a_single"][pa]),
        })


def _eval_cross_archive(aid: str, manifest: dict, vsx_by_field: dict, sess_t2: ort.InferenceSession) -> dict:
    c_vsx = chord(3.5 if aid == "102" else 5.0)
    wk_rows, excl_plates, epoch_records = [], [], []
    fv_t2, fv_app, fm_t2, fm_app, top_audits = [], [], [], [], []

    for fld in manifest["archives"][aid]["fields"]:
        fid = fld["field_id"]
        g_files = sorted(GAIA_DIR.glob(f"{fid}_g*_crop.npz"))
        if not g_files:
            continue
        gaia_raw = load_gaia(g_files[0])

        ref_paths = resolve_ref_paths(fld)
        has_full_refs = len(ref_paths) >= 8
        prim_paths = ref_paths[:-2] if has_full_refs else ref_paths
        min_cov = min(8, len(prim_paths)) if has_full_refs else 0

        plate_objs = []
        for pinfo in fld["images"]:
            pid, sid = int(pinfo["plate"]), int(pinfo["scan_id"])
            dpath = T1_DIR / "det_t2" / f"p{pid}_s{sid}.npz"
            if not dpath.exists():
                continue
            with np.load(dpath, allow_pickle=False) as zd:
                ra_d, dec_d = zd["ra"].astype(np.float32), zd["dec"].astype(np.float32)
            pscale = float(pinfo["pixel_scale"])
            sigma = float(pinfo["sigma"]) if math.isfinite(float(pinfo["sigma"])) else pscale
            r_assoc = float(np.clip(max(5.0 * sigma, 2.5 * pscale), 3.0, 30.0))
            r_veto = float(min(40.0, max(r_assoc * 1.5, 4.0 * pscale)))
            plate_objs.append({
                "pinfo": pinfo, "dpath": dpath, "ra": ra_d, "dec": dec_d,
                "here": unit_vecs(ra_d, dec_d).astype(np.float32),
                "c_assoc": chord(r_assoc), "c_veto": chord(r_veto), "c_halo": chord(max(25.0, 20.0 * pscale)),
                "cover": np.zeros(len(ra_d), np.int16), "match": np.zeros(len(ra_d), np.int16), "near": np.zeros(len(ra_d), np.int16),
            })

        for rp in prim_paths:
            with np.load(rp, allow_pickle=False) as zr:
                ra_r, dec_r = zr["ra"], zr["dec"]
            rbox = _box_from_coords(ra_r, dec_r)
            rtree = cKDTree(unit_vecs(ra_r, dec_r))
            for po in plate_objs:
                ins = _inside_box(po["ra"], po["dec"], rbox)
                dist = rtree.query(po["here"], distance_upper_bound=po["c_veto"])[0]
                po["cover"] += ins; po["match"] += ins & (dist < po["c_assoc"]); po["near"] += ins & (dist < po["c_veto"])
            del ra_r, dec_r, rtree
        for po in plate_objs:
            del po["ra"], po["dec"], po["here"]
        gc.collect()

        targets = vsx_by_field.get(fid, [])
        t_ra = np.array([t["ra"] for t in targets], float) if targets else np.zeros(0)
        t_dec = np.array([t["dec"] for t in targets], float) if targets else np.zeros(0)
        t_vecs = unit_vecs(t_ra, t_dec) if targets else np.zeros((0, 3))

        acc_t2, acc_app = FieldAccum(len(gaia_raw["g"])), FieldAccum(len(gaia_raw["g"]))
        v_gid_t2, v_gid_app, v_meta = {}, {}, {}
        bm = np.isfinite(gaia_raw["g"]) & (gaia_raw["g"] < 11.0)

        for po in plate_objs:
            pinfo = po["pinfo"]
            pid = int(pinfo["plate"])
            w_px, h_px = float(pinfo["width"]), float(pinfo["height"])
            with np.load(po["dpath"], allow_pickle=False) as zd:
                det = {k: zd[k] for k in zd.files}
            here = unit_vecs(det["ra"], det["dec"])
            c_assoc, c_veto, c_halo = po["c_assoc"], po["c_veto"], po["c_halo"]
            cover, match, near = po["cover"], po["match"], po["near"]
            n_det = len(here)

            gra, gdec, _ = propagate_gaia(gaia_raw, pinfo["year_mid"])
            g_vecs = unit_vecs(gra, gdec)
            g_dist, g_idx = cKDTree(g_vecs).query(here, distance_upper_bound=c_veto)
            in_halo = (cKDTree(g_vecs[bm]).query(here, distance_upper_bound=c_halo)[0] < c_halo) if bm.any() else np.zeros(n_det, bool)
            del g_vecs

            X_t2, anc, mr, t2_st = compute_t2_features(det, w_px, h_px)
            edge_px = float(t2_st["edge_px"])
            sc = sess_t2.run(["logit"], {"features": X_t2})[0].ravel()
            del X_t2
            tau_rs = compute_tau_rs(sc, anc, mr)
            del anc, mr
            app_sc = np.nan_to_num(det["model_prediction"], nan=-1.0)
            keep_t2, keep_app = sc >= tau_rs, app_sc >= 0.90
            wcs = WCS(fits.Header.fromstring(str(det["header_wcs"].item()).replace("\\n", "\n"), sep="\n"))
            interior = (det["dist_edge"] >= edge_px) & np.isfinite(det["mag_auto"])

            # 1) Interior canonical routing + VSX recording, then immediately free rt_t2_int/rt_app_int!
            rt_t2_int = route_plate_detections(det["mag_auto"], sc, interior & keep_t2, det["sextractor_flags"], g_dist, g_idx, gaia_raw["g"], in_halo, c_assoc, c_veto, match, near, cover)
            acc_t2.add(g_idx[rt_t2_int["qA_idx"]], rt_t2_int["g_dist_qA"], rt_t2_int["resid"], rt_t2_int["z_gaia"], sc[rt_t2_int["qA_idx"]], rt_t2_int["sf_qA"], plate_key=str(pid))
            rt_app_int = route_plate_detections(det["mag_auto"], app_sc, interior & keep_app, det["sextractor_flags"], g_dist, g_idx, gaia_raw["g"], in_halo, c_assoc, c_veto, match, near, cover)
            acc_app.add(g_idx[rt_app_int["qA_idx"]], rt_app_int["g_dist_qA"], rt_app_int["resid"], rt_app_int["z_gaia"], app_sc[rt_app_int["qA_idx"]], rt_app_int["sf_qA"], plate_key=str(pid))
            _record_vsx_plate(int(aid), fid, pid, targets, t_ra, t_dec, t_vecs, wcs, edge_px, w_px, h_px, here, c_vsx, interior, keep_t2, keep_app, g_idx, rt_t2_int, rt_app_int, v_gid_t2, v_gid_app, v_meta, epoch_records)
            del rt_t2_int, rt_app_int, here

            # 2) Usable-cell workload reconciliation (sequential T2 then APPLAUSE to keep RAM < 400 MB)
            if has_full_refs:
                in_good, true_area = _gaia_to_plate_cells(det, gra, gdec, gaia_raw["g"], wcs, cover, min_cov, c_assoc, pinfo["faint_limit"], float(np.nanmin(det["x_source"])), float(np.nanmax(det["x_source"])), float(np.nanmin(det["y_source"])), float(np.nanmax(det["y_source"])))
                usable_w = interior & in_good & (cover >= min_cov)
                if not usable_w.any():
                    excl_plates.append({"field": fid, "plate": pid, "reason": "zero_usable_astrometric_cells", "true_area": round(true_area, 3)})
                else:
                    in_g_w = (g_dist < c_assoc) & (g_idx < len(gaia_raw["g"])) & np.isfinite(gaia_raw["g"][np.minimum(g_idx, len(gaia_raw["g"]) - 1)])
                    mag_comp_lbl = float(np.nanpercentile(det["mag_auto"][usable_w & in_g_w], 95)) if (usable_w & in_g_w).any() else 99.0
                    lbl = np.full(n_det, OPEN, dtype=np.int8)
                    lbl[usable_w & in_g_w & (match >= 0.30 * cover)] = STAR
                    lbl[usable_w & (g_dist >= c_veto) & (near == 0) & (det["mag_auto"] <= mag_comp_lbl)] = FLAW

                    rt_w = route_plate_detections(det["mag_auto"], sc, usable_w & keep_t2, det["sextractor_flags"], g_dist, g_idx, gaia_raw["g"], in_halo, c_assoc, c_veto, match, near, cover)
                    t2_c = (len(rt_w["qA_idx"]), len(rt_w["qB1_idx"]), len(rt_w["qB2_idx"]), len(rt_w["qC_idx"]))
                    del rt_w
                    rt_aw = route_plate_detections(det["mag_auto"], app_sc, usable_w & keep_app, det["sextractor_flags"], g_dist, g_idx, gaia_raw["g"], in_halo, c_assoc, c_veto, match, near, cover)
                    app_c = (len(rt_aw["qA_idx"]), len(rt_aw["qB1_idx"]), len(rt_aw["qB2_idx"]), len(rt_aw["qC_idx"]))
                    del rt_aw
                    st2, sapp = usable_w & keep_t2, usable_w & keep_app
                    wk_rows.append({
                        "field": fid, "plate": pid, "n_refs": len(prim_paths),
                        "raw_t2_flaw_plus_open": int((st2 & (lbl != STAR)).sum()),
                        "raw_t2_open": int((st2 & (lbl == OPEN)).sum()), "raw_t2_flaw": int((st2 & (lbl == FLAW)).sum()),
                        "raw_t2_open_gaia": int((st2 & (lbl == OPEN) & in_g_w).sum()), "raw_t2_non_gaia": int((st2 & (~in_g_w)).sum()),
                        "t2_queue_A": t2_c[0], "t2_queue_B1": t2_c[1], "t2_queue_B2": t2_c[2], "t2_queue_B": t2_c[1] + t2_c[2], "t2_queue_C": t2_c[3],
                        "raw_app_flaw_plus_open": int((sapp & (lbl != STAR)).sum()), "raw_app_non_gaia": int((sapp & (~in_g_w)).sum()),
                        "app_queue_A": app_c[0], "app_queue_B1": app_c[1], "app_queue_B2": app_c[2], "app_queue_B": app_c[1] + app_c[2], "app_queue_C": app_c[3],
                    })
            else:
                excl_plates.append({"field": fid, "plate": pid, "reason": f"few_refs_{len(ref_paths)}"})
            del det, sc, app_sc, gra, gdec, g_dist, g_idx, in_halo
            po.clear()
            gc.collect()

        m2, r2, aud2 = _summarize_field_acc(acc_t2, gaia_raw["g"], v_gid_t2, v_meta)
        ma, ra, _ = _summarize_field_acc(acc_app, gaia_raw["g"], v_gid_app, v_meta)
        if aud2:
            top_audits.append({"archive": int(aid), "field": fid, **aud2})
        if v_meta:
            fm_t2.append({"field": fid, **m2}); fm_app.append({"field": fid, **ma}); fv_t2.extend(r2); fv_app.extend(ra)
        del gaia_raw, plate_objs, acc_t2, acc_app
        gc.collect()
        print(f"  arch {aid} done {fid} (wk_plates={len(wk_rows)}, vsx_ep={len(epoch_records)})", flush=True)

    return {
        "workload_plates": wk_rows, "excluded_plates": excl_plates, "epoch_records": epoch_records,
        "field_vsx_t2": fv_t2, "field_vsx_app": fv_app, "field_meta_t2": fm_t2, "field_meta_app": fm_app, "top_qA_audits": top_audits,
    }


def _eval_bamberg_dev(r0: dict, vsx_by_field: dict, sess_t2: ort.InferenceSession) -> dict:
    c_assoc, c_veto, c_halo = chord(10.0), chord(15.0), chord(60.0)
    wk_rows, epoch_records, fv_t2, fv_app, fm_t2, fm_app, top_audits = [], [], [], [], [], [], []

    for fld in r0["dev_expanded"]:
        rh, dc = fld["center"]
        fid = f"f_{rh:02d}_{'m' if dc < 0 else 'p'}{abs(dc):02d}"
        p_t2 = T1_DIR / "fields" / "bamberg_dev_expanded" / f"{fid}.npz"
        if not p_t2.exists():
            continue
        with np.load(p_t2, allow_pickle=False) as zt:
            pids = [int(x) for x in zt["plate_ids"]]

        g_dict = fetch_gaia_field(rh, dc)
        g_mag = g_dict["g"]
        g_vecs = unit_vecs(g_dict["ra"], g_dict["dec"])
        g_tree = cKDTree(g_vecs)
        bm = np.isfinite(g_mag) & (g_mag < 11.0)
        bright_tree = cKDTree(g_vecs[bm]) if bm.any() else None
        del g_vecs

        targets = vsx_by_field.get(fid, [])
        t_ra = np.array([t["ra"] for t in targets], float) if targets else np.zeros(0)
        t_dec = np.array([t["dec"] for t in targets], float) if targets else np.zeros(0)
        t_vecs = unit_vecs(t_ra, t_dec) if targets else np.zeros((0, 3))
        acc_t2, acc_app = FieldAccum(len(g_mag)), FieldAccum(len(g_mag))
        v_gid_t2, v_gid_app, v_meta = {}, {}, {}

        for pid in pids:
            dfiles = sorted((T1_DIR / "det_t2").glob(f"p{pid}_*.npz"))
            if not dfiles:
                continue
            with np.load(dfiles[0], allow_pickle=False) as zd:
                det = {k: zd[k] for k in zd.files}
            if "header_wcs" not in det or "mag_auto" not in det:
                continue
            w_px, h_px = float(np.nanmax(det["x_source"]) + 32.0), float(np.nanmax(det["y_source"]) + 32.0)
            X_t2, anc, mr, t2_st = compute_t2_features(det, w_px, h_px)
            edge_px = float(t2_st["edge_px"])
            sc = sess_t2.run(["logit"], {"features": X_t2})[0].ravel()
            del X_t2
            tau_rs = compute_tau_rs(sc, anc, mr)
            del anc, mr
            app_sc = np.nan_to_num(det["model_prediction"], nan=-1.0)
            keep_t2, keep_app = sc >= tau_rs, app_sc >= 0.90

            here = unit_vecs(det["ra"], det["dec"])
            n_det = len(here)
            g_dist, g_idx = g_tree.query(here, distance_upper_bound=c_veto)
            in_halo = (bright_tree.query(here, distance_upper_bound=c_halo)[0] < c_halo) if bright_tree is not None else np.zeros(n_det, bool)
            interior = (det["dist_edge"] >= edge_px) & np.isfinite(det["mag_auto"])
            zeros = np.zeros(n_det, np.int16)

            rt_t2 = route_plate_detections(det["mag_auto"], sc, interior & keep_t2, det["sextractor_flags"], g_dist, g_idx, g_mag, in_halo, c_assoc, c_veto, zeros, zeros, 0)
            rt_app = route_plate_detections(det["mag_auto"], app_sc, interior & keep_app, det["sextractor_flags"], g_dist, g_idx, g_mag, in_halo, c_assoc, c_veto, zeros, zeros, 0)
            acc_t2.add(g_idx[rt_t2["qA_idx"]], rt_t2["g_dist_qA"], rt_t2["resid"], rt_t2["z_gaia"], sc[rt_t2["qA_idx"]], rt_t2["sf_qA"], plate_key=str(pid))
            acc_app.add(g_idx[rt_app["qA_idx"]], rt_app["g_dist_qA"], rt_app["resid"], rt_app["z_gaia"], app_sc[rt_app["qA_idx"]], rt_app["sf_qA"], plate_key=str(pid))

            in_g = (g_dist < c_assoc) & (g_idx < len(g_mag)) & np.isfinite(g_mag[np.minimum(g_idx, len(g_mag) - 1)])
            wk_rows.append({
                "field": fid, "plate": pid, "raw_t2_non_gaia": int((interior & keep_t2 & (~in_g)).sum()),
                "t2_queue_A": len(rt_t2["qA_idx"]), "t2_queue_B_unverified": len(rt_t2["qB_unverified_idx"]), "t2_queue_C": len(rt_t2["qC_idx"]),
                "raw_app_non_gaia": int((interior & keep_app & (~in_g)).sum()), "app_queue_B_unverified": len(rt_app["qB_unverified_idx"]),
            })
            if targets:
                wcs = WCS(fits.Header.fromstring(str(det["header_wcs"].item()).replace("\\n", "\n"), sep="\n"))
                _record_vsx_plate(203, fid, pid, targets, t_ra, t_dec, t_vecs, wcs, edge_px, w_px, h_px, here, c_assoc, interior, keep_t2, keep_app, g_idx, rt_t2, rt_app, v_gid_t2, v_gid_app, v_meta, epoch_records)
            del det, here, sc, app_sc, rt_t2, rt_app
            gc.collect()

        m2, r2, aud2 = _summarize_field_acc(acc_t2, g_mag, v_gid_t2, v_meta)
        ma, ra, _ = _summarize_field_acc(acc_app, g_mag, v_gid_app, v_meta)
        if aud2:
            top_audits.append({"archive": 203, "field": fid, **aud2})
        if v_meta:
            fm_t2.append({"field": fid, **m2}); fm_app.append({"field": fid, **ma}); fv_t2.extend(r2); fv_app.extend(ra)
        del g_dict, g_tree, bright_tree, acc_t2, acc_app
        gc.collect()
    print(f"  bamberg dev_expanded done (wk_plates={len(wk_rows)}, vsx_ep={len(epoch_records)})", flush=True)
    return {
        "workload_plates": wk_rows, "excluded_plates": [], "epoch_records": epoch_records,
        "field_vsx_t2": fv_t2, "field_vsx_app": fv_app, "field_meta_t2": fm_t2, "field_meta_app": fm_app, "top_qA_audits": top_audits,
    }


def _workload_summary(rows: list[dict], has_full_refs: bool, excl: list[dict]) -> dict:
    if not rows:
        return {}
    if not has_full_refs:
        rt2, qb_t2 = np.array([r["raw_t2_non_gaia"] for r in rows], float), np.array([r["t2_queue_B_unverified"] for r in rows], float)
        rapp, qb_app = np.array([r["raw_app_non_gaia"] for r in rows], float), np.array([r["app_queue_B_unverified"] for r in rows], float)
        return {
            "n_plates": len(rows), "raw_t2_non_gaia_mean": round(float(rt2.mean()), 1),
            "t2_queue_B_unverified_mean": round(float(qb_t2.mean()), 1), "t2_queue_B_unverified_p95": round(float(np.percentile(qb_t2, 95)), 1),
            "t2_non_gaia_reduction_pct": round(100.0 * (1.0 - qb_t2.mean() / max(rt2.mean(), 1.0)), 2),
            "raw_app_non_gaia_mean": round(float(rapp.mean()), 1), "app_queue_B_unverified_mean": round(float(qb_app.mean()), 1),
            "app_non_gaia_reduction_pct": round(100.0 * (1.0 - qb_app.mean() / max(rapp.mean(), 1.0)), 2),
        }
    rt2, ng_t2, qb_t2 = np.array([r["raw_t2_flaw_plus_open"] for r in rows], float), np.array([r["raw_t2_non_gaia"] for r in rows], float), np.array([r["t2_queue_B"] for r in rows], float)
    rapp, ng_app, qb_app = np.array([r["raw_app_flaw_plus_open"] for r in rows], float), np.array([r["raw_app_non_gaia"] for r in rows], float), np.array([r["app_queue_B"] for r in rows], float)
    return {
        "n_plates_usable": len(rows), "n_plates_excluded": len(excl),
        "included_plate_ids": [r["plate"] for r in rows], "excluded_plates": excl,
        "raw_t2_flaw_plus_open_mean": round(float(rt2.mean()), 1), "raw_t2_flaw_plus_open_p95": round(float(np.percentile(rt2, 95)), 1),
        "raw_t2_open_gaia_mean": round(float(np.mean([r["raw_t2_open_gaia"] for r in rows])), 1),
        "raw_t2_non_gaia_mean": round(float(ng_t2.mean()), 1), "t2_queue_A_mean": round(float(np.mean([r["t2_queue_A"] for r in rows])), 1),
        "t2_queue_B1_mean": round(float(np.mean([r["t2_queue_B1"] for r in rows])), 1), "t2_queue_B2_mean": round(float(np.mean([r["t2_queue_B2"] for r in rows])), 1),
        "t2_queue_B_mean": round(float(qb_t2.mean()), 1), "t2_queue_B_p95": round(float(np.percentile(qb_t2, 95)), 1),
        "t2_queue_C_mean": round(float(np.mean([r["t2_queue_C"] for r in rows])), 1),
        "t2_total_flaw_open_to_B_drop_pct": round(100.0 * (1.0 - qb_t2.mean() / max(rt2.mean(), 1.0)), 2),
        "t2_total_flaw_open_to_B_p95_drop_pct": round(100.0 * (1.0 - float(np.percentile(qb_t2, 95)) / max(float(np.percentile(rt2, 95)), 1.0)), 2),
        "t2_non_gaia_to_B_drop_pct": round(100.0 * (1.0 - qb_t2.mean() / max(ng_t2.mean(), 1.0)), 2),
        "raw_app_flaw_plus_open_mean": round(float(rapp.mean()), 1), "raw_app_non_gaia_mean": round(float(ng_app.mean()), 1),
        "app_queue_A_mean": round(float(np.mean([r["app_queue_A"] for r in rows])), 1), "app_queue_B_mean": round(float(qb_app.mean()), 1),
        "app_queue_B_p95": round(float(np.percentile(qb_app, 95)), 1), "app_queue_C_mean": round(float(np.mean([r["app_queue_C"] for r in rows])), 1),
        "app_total_flaw_open_to_B_drop_pct": round(100.0 * (1.0 - qb_app.mean() / max(rapp.mean(), 1.0)), 2),
        "app_non_gaia_to_B_drop_pct": round(100.0 * (1.0 - qb_app.mean() / max(ng_app.mean(), 1.0)), 2),
        "t2_queue_B_vs_app_queue_B_drop_pct": round(100.0 * (1.0 - qb_t2.mean() / max(qb_app.mean(), 1.0)), 2),
    }


def _recall_at_k_epochs(records: list[dict]) -> dict:
    n = len(records)
    if not n:
        return {}
    out = {"n_epochs": n}
    for k in TOP_KS:
        out[f"t2_A_single_r@{k}"] = round(100.0 * sum((r["rank_plate_t2_z"] or 10**9) <= k for r in records) / n, 2)
        out[f"app_A_single_r@{k}"] = round(100.0 * sum((r["rank_plate_app_z"] or 10**9) <= k for r in records) / n, 2)
        out[f"t2_logit_only_r@{k}"] = round(100.0 * sum((r["rank_plate_t2_logit"] or 10**9) <= k for r in records) / n, 2)
        out[f"random_r@{k}"] = round(100.0 * sum(min(1.0, k / max(r["n_qA_t2"], 1)) for r in records) / n, 3)
    return out


def _recall_at_k_fields(vsx_t2: list[dict], vsx_app: list[dict], meta_t2: list[dict]) -> dict:
    tot = sum(m["n_vsx_total"] for m in meta_t2)
    if not tot:
        return {}
    in_t2, in_app = [r for r in vsx_t2 if r["in_qA"]], [r for r in vsx_app if r["in_qA"]]
    out: dict = {
        "n_objects_total": tot, "n_objects_in_t2_qA": len(in_t2), "n_objects_in_app_qA": len(in_app),
        "random_baseline_formula": "mean_i(min(1, K / N_field_stars_i)) over all tot external VSX targets",
        "field_denominators": [{"field": m["field"], "n_stars": m["n_stars"], "n_vsx_total": m["n_vsx_total"]} for m in meta_t2],
    }
    raw_t2_50, raw_rnd_50 = 0.0, 0.0
    for k in TOP_KS:
        r_t2_m = sum(r["rank_a_multi"] <= k for r in in_t2) / tot
        r_t2_s = sum(r["rank_a_single"] <= k for r in in_t2) / tot
        r_ap_m = sum(r["rank_a_multi"] <= k for r in in_app) / tot
        r_lg = sum(r["rank_score_only"] <= k for r in in_t2) / tot
        r_rnd = sum(m["n_vsx_total"] * min(1.0, k / max(m["n_stars"], 1)) for m in meta_t2) / tot
        if k == 50:
            raw_t2_50, raw_rnd_50 = r_t2_m, r_rnd
        out[f"t2_A_multi_hits@{k}"] = sum(r["rank_a_multi"] <= k for r in in_t2)
        out[f"app_A_multi_hits@{k}"] = sum(r["rank_a_multi"] <= k for r in in_app)
        out[f"t2_A_multi_r@{k}"], out[f"t2_A_single_r@{k}"] = round(100.0 * r_t2_m, 2), round(100.0 * r_t2_s, 2)
        out[f"app_A_multi_r@{k}"], out[f"t2_logit_only_r@{k}"] = round(100.0 * r_ap_m, 2), round(100.0 * r_lg, 2)
        out[f"random_r@{k}"] = round(100.0 * r_rnd, 3)
    out["enrichment_A_multi_at_50_unrounded_ratio"] = round(raw_t2_50 / max(raw_rnd_50, 1e-9), 2)
    return out


def _paired_vsx_uncertainty(records: list[dict]) -> dict:
    by_obj, by_fld = {}, {}
    for r in records:
        by_obj.setdefault((r["archive"], r["field"], r["name"]), []).append(r)
        by_fld.setdefault((r["archive"], r["field"]), []).append(r)
    t2_wins, app_wins, ties = [], [], []
    for (aid, fid, nm), rows in sorted(by_obj.items()):
        kt, ka = sum(x["keep_t2"] for x in rows), sum(x["keep_app"] for x in rows)
        item = {"name": nm, "archive": aid, "field": fid, "t2_kept": kt, "app_kept": ka, "n_epochs": len(rows)}
        (t2_wins if kt > ka else (app_wins if ka > kt else ties)).append(item)
    rng = np.random.default_rng(20261227)

    def _boot_ci(groups: list[list[dict]]) -> list[float]:
        arr = np.array([(sum(x["keep_t2"] for x in g) - sum(x["keep_app"] for x in g), len(g)) for g in groups], float)
        vals = [100.0 * arr[idx, 0].sum() / arr[idx, 1].sum() for idx in rng.integers(0, len(arr), size=(10000, len(arr)))]
        return [round(float(x), 2) for x in np.percentile(vals, [2.5, 97.5])]

    no_nsv = [r for r in records if r["name"] != "NSV 6878"]
    return {
        "n_objects": len(by_obj), "n_fields": len(by_fld),
        "objects_t2_gt_app": len(t2_wins), "objects_app_gt_t2": len(app_wins), "objects_tied": len(ties),
        "t2_win_objects": t2_wins, "app_win_objects": app_wins,
        "epoch_2x2": {
            "both_kept": sum(r["keep_t2"] and r["keep_app"] for r in records),
            "t2_only": sum(r["keep_t2"] and not r["keep_app"] for r in records),
            "app_only": sum(r["keep_app"] and not r["keep_t2"] for r in records),
            "neither_kept": sum((not r["keep_t2"]) and (not r["keep_app"]) for r in records),
        },
        "object_clustered_delta_ci95_pp": _boot_ci(list(by_obj.values())),
        "field_clustered_delta_ci95_pp": _boot_ci(list(by_fld.values())),
        "overlap_disclosure": {
            "ref_plate_94239": "appears in reference pools of train t1_a208_f06 and dev t1_a106_f04/f07 (never an image plate)",
            "nsv_6878_train_208_overlap": "NSV 6878 (sole archive 106 target, 3/158 epochs) lies within 0.47-1.59 arcsec of detections on archive 208 training images p90873/p94719/p94767; 0/44 other VSX targets overlap any training archive",
            "sensitivity_excluding_nsv_6878": {
                "n_epochs": len(no_nsv), "t2_kept": sum(r["keep_t2"] for r in no_nsv),
                "t2_pct": round(100.0 * sum(r["keep_t2"] for r in no_nsv) / len(no_nsv), 2),
                "app_kept": sum(r["keep_app"] for r in no_nsv),
                "app_pct": round(100.0 * sum(r["keep_app"] for r in no_nsv) / len(no_nsv), 2),
            },
        },
    }


def main() -> None:
    t0 = time.time()
    manifest = json.loads((INPUTS / "cycle2_track1_manifest.json").read_text())
    r0 = json.loads((INPUTS / "round0_partitions.json").read_text())
    vsx_by_field = json.loads(VSX_CACHE.read_text())
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
    sess_t2 = ort.InferenceSession(str(ROOT / "plate_flaw_applause_tabular_v1.onnx"), sess_options=so, providers=["CPUExecutionProvider"])

    print("=== 1. RUNNING AUTOMATED EVALUATOR-TO-CLI PARITY CHECK ===", flush=True)
    parity = run_parity_checks(manifest, sess_t2)
    print("CLI parity:", json.dumps(parity), flush=True)
    assert parity["all_passed"], f"Parity check failed: {parity}"
    gc.collect()

    print("=== 2. RUNNING RECONCILED SHARED-ROUTER EVALUATION ===", flush=True)
    res106 = _eval_cross_archive("106", manifest, vsx_by_field, sess_t2)
    res102 = _eval_cross_archive("102", manifest, vsx_by_field, sess_t2)
    resbam = _eval_bamberg_dev(r0, vsx_by_field, sess_t2)

    all_ep = res102["epoch_records"] + res106["epoch_records"] + resbam["epoch_records"]
    all_fv_t2 = res102["field_vsx_t2"] + res106["field_vsx_t2"] + resbam["field_vsx_t2"]
    all_fv_app = res102["field_vsx_app"] + res106["field_vsx_app"] + resbam["field_vsx_app"]
    all_fm_t2 = res102["field_meta_t2"] + res106["field_meta_t2"] + resbam["field_meta_t2"]
    all_audits = res102["top_qA_audits"] + res106["top_qA_audits"] + resbam["top_qA_audits"]

    q_counts = {q: sum(r["queue"] == q for r in all_ep) for q in ("A", "B1", "B2", "B_unv", "C", "rejected_t2")}
    kept_ab = q_counts["A"] + q_counts["B1"] + q_counts["B2"] + q_counts["B_unv"]
    kept_t2 = sum(r["keep_t2"] for r in all_ep)
    loss_pp = round(100.0 * (kept_t2 - kept_ab) / max(len(all_ep), 1), 2)

    wk102_all = _workload_summary(res102["workload_plates"], True, res102["excluded_plates"])
    wk102_f01_07 = _workload_summary([r for r in res102["workload_plates"] if r["field"] != "t1_a102_f00"], True, [])
    wk106 = _workload_summary(res106["workload_plates"], True, res106["excluded_plates"])
    wkbam = _workload_summary(resbam["workload_plates"], False, [])
    fld_pooled, ep_pooled = _recall_at_k_fields(all_fv_t2, all_fv_app, all_fm_t2), _recall_at_k_epochs(all_ep)
    vsx_unc = _paired_vsx_uncertainty(all_ep)

    agg_audit = {}
    for topk in ("top_10", "top_50"):
        n_tot = sum(a[topk]["n"] for a in all_audits)
        n_flg = sum(a[topk]["n_any_flagged"] for a in all_audits)
        n_br = sum(a[topk]["n_bright_g_lt_11"] for a in all_audits)
        n_mul = sum(a[topk]["n_multi_epoch"] for a in all_audits)
        agg_audit[topk] = {
            "n_fields": len(all_audits), "n_slots": n_tot,
            "any_flagged_count": n_flg, "any_flagged_pct": round(100.0 * n_flg / max(n_tot, 1), 1),
            "bright_g_lt_11_count": n_br, "bright_g_lt_11_pct": round(100.0 * n_br / max(n_tot, 1), 1),
            "multi_epoch_count": n_mul, "multi_epoch_pct": round(100.0 * n_mul / max(n_tot, 1), 1),
        }

    g_par = parity["all_passed"]
    g1 = wk102_all["t2_total_flaw_open_to_B_drop_pct"] >= 80.0 and wk102_all["t2_total_flaw_open_to_B_p95_drop_pct"] >= 75.0 and wk102_all["t2_queue_B_mean"] < wk102_all["app_queue_B_mean"]
    g2 = loss_pp <= 3.0 and (100.0 * kept_ab / max(len(all_ep), 1)) >= 92.5
    g3 = fld_pooled["enrichment_A_multi_at_50_unrounded_ratio"] >= 5.0 and fld_pooled["t2_A_multi_r@50"] >= fld_pooled["app_A_multi_r@50"]
    verdict = "PASS_RECONCILED_SHIP" if (g_par and g1 and g2 and g3) else "HOLD_REVIEW"

    all_sorted = sorted(all_fv_t2, key=lambda x: (x["rank_a_multi"] if x["rank_a_multi"] is not None else 10**9, -(x["z_swing"] or -1.0)))
    report = {
        "verdict": verdict,
        "gates": {"cli_parity": g_par, "workload_102_and_beats_applause_router": g1, "vsx_queue_c_loss": g2, "field_enrichment_vs_applause": g3},
        "cli_parity": parity,
        "workload": {"arch_102_all32": wk102_all, "arch_102_f01_07_28pl": wk102_f01_07, "arch_106_usable": wk106, "bamberg_dev_expanded": wkbam},
        "vsx_routing": {
            "total_epochs": len(all_ep), "kept_t2_rs": kept_t2, "kept_queue_AB": kept_ab,
            "kept_queue_AB_pct": round(100.0 * kept_ab / max(len(all_ep), 1), 2), "queue_c_loss_pp": loss_pp, "queue_counts": q_counts,
        },
        "vsx_uncertainty_and_overlap": vsx_unc,
        "queue_A_top_slot_audit": {"aggregate_all_fields": agg_audit, "by_field": all_audits},
        "plate_recall_pooled": ep_pooled, "field_recall_pooled": fld_pooled,
        "field_recall_by_archive": {
            "arch_102": _recall_at_k_fields(res102["field_vsx_t2"], res102["field_vsx_app"], res102["field_meta_t2"]),
            "arch_106": _recall_at_k_fields(res106["field_vsx_t2"], res106["field_vsx_app"], res106["field_meta_t2"]),
            "bamberg_dev_expanded": _recall_at_k_fields(resbam["field_vsx_t2"], resbam["field_vsx_app"], resbam["field_meta_t2"]),
        },
        "all_45_vsx_objects": all_sorted, "elapsed_seconds": round(time.time() - t0, 1),
    }
    out_p = RESULTS / "cycle3_contextual_ranker.json"
    out_p.write_text(json.dumps(report, indent=1) + "\n")
    print(f"\n=== CYCLE 3 PHASE 2B VERDICT: {verdict} ({report['elapsed_seconds']}s) -> {out_p} ===", flush=True)
    print(json.dumps({
        "verdict": verdict, "gates": report["gates"], "cli_parity": parity,
        "workload_102_32": {k: wk102_all[k] for k in wk102_all if k not in ("included_plate_ids", "excluded_plates")},
        "workload_106_usable": {k: wk106[k] for k in wk106 if k not in ("included_plate_ids", "excluded_plates")},
        "vsx_routing": report["vsx_routing"], "queue_A_top_slot_audit": agg_audit,
        "field_recall_pooled": {k: fld_pooled[k] for k in fld_pooled if k != "field_denominators"},
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()

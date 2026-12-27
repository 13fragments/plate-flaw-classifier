"""Cycle 3 Phase 2: Zero-pixel two-queue contextual candidate ranker evaluation.

Routes surviving frozen plate_flaw_applause_tabular_v1.onnx (recall-safe) detections into:
  - Queue A (Known-Source Variability): epoch-propagated Gaia DR3 matches ranked by
    zero-tuning plate-calibrated Gaia residual (A_single) and cross-epoch swing (A_multi).
  - Queue B (Uncatalogued Candidates): non-Gaia detections outside bright halos, brighter
    than plate completeness mag_comp, unflagged, split into B1 (sub-Gaia repeaters) and
    B2 (isolated single-epoch candidates, including surviving flaws at inference time).
  - Queue C (Suppressed): faint noise past mag_comp, Gaia blends/halos, ambiguous near-ref,
    and flagged non-Gaia detections.

Strictly authorized dev sets only (102, 106, Bamberg dev_expanded); zero FITS downloads,
zero retraining, zero VSX fitting, zero retired/sealed fields touched. Low-RAM (<1 GB) vectorized.
"""
from __future__ import annotations

import gc, json, math, time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from astropy.io import fits
from astropy.wcs import WCS
from scipy.spatial import cKDTree

from build_cycle2_track1_data import T1_DIR, _gaia_to_plate_cells
from build_phase1_data import OPEN, fetch_gaia_field
from cycle2_cross_archive_io import GAIA_DIR, INPUTS, RESULTS, chord, propagate_gaia, unit_vecs
from data_set import FLAW, STAR
from features_t2 import compute_t2_features

ROOT = Path(__file__).resolve().parent.parent
VSX_CACHE = T1_DIR / "cycle3_vsx_cache.json"
TAU_GLOBAL, MU_GLOBAL, ADAPT_SLOPE, ADAPT_N0 = 0.1959, 5.1125, 0.50, 100.0
TOP_KS = (10, 50, 100, 500)


class FieldAccum:
    """Compact flat-array accumulator across overlapping plates (~20 MB per million Gaia stars)."""

    def __init__(self, n_gaia: int) -> None:
        self.min_r = np.full(n_gaia, np.inf, dtype=np.float32)
        self.max_r = np.full(n_gaia, -np.inf, dtype=np.float32)
        self.max_z = np.zeros(n_gaia, dtype=np.float32)
        self.max_sc = np.full(n_gaia, -99.0, dtype=np.float32)
        self.k_ep = np.zeros(n_gaia, dtype=np.int16)

    def add(self, gids: np.ndarray, resid: np.ndarray, z_gaia: np.ndarray, logit: np.ndarray) -> None:
        if not len(gids):
            return
        r32, z32, s32 = resid.astype(np.float32, copy=False), z_gaia.astype(np.float32, copy=False), logit.astype(np.float32, copy=False)
        order = np.argsort(-z32)
        g_u, first = np.unique(gids[order], return_index=True)
        idx = order[first]
        np.minimum.at(self.min_r, g_u, r32[idx])
        np.maximum.at(self.max_r, g_u, r32[idx])
        np.maximum.at(self.max_z, g_u, z32[idx])
        np.maximum.at(self.max_sc, g_u, s32[idx])
        np.add.at(self.k_ep, g_u, 1)

    def summarize(self, vsx_by_gid: dict[int, list[dict]], all_vsx_names: set[str]) -> tuple[dict, list[dict]]:
        seen = np.flatnonzero(self.k_ep > 0)
        n_stars = len(seen)
        if n_stars == 0:
            return {"n_stars": 0, "n_vsx_total": len(all_vsx_names), "n_vsx_in_qA": 0}, []
        k = self.k_ep[seen]
        multi = k >= 2
        swings = np.where(multi, self.max_r[seen] - self.min_r[seen], 0.0).astype(np.float64)
        mz, msc = self.max_z[seen].astype(np.float64), self.max_sc[seen].astype(np.float64)
        sigma_pair = max(float(np.median(swings[multi])), 0.25) if multi.any() else 0.50
        sc_multi = np.where(multi, swings / sigma_pair, 0.5 * mz)
        r_multi, r_single, r_logit = _ranks_desc(sc_multi), _ranks_desc(mz), _ranks_desc(msc)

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
                        "n_field_stars": n_stars, "k_epochs": int(k[pos_idx]),
                        "swing_mag": round(float(swings[pos_idx]), 2), "sigma_pair": round(sigma_pair, 3),
                        "z_swing": round(float(sc_multi[pos_idx]), 2), "max_z_gaia": round(float(mz[pos_idx]), 2),
                        "rank_a_multi": int(r_multi[pos_idx]), "rank_a_single": int(r_single[pos_idx]),
                        "rank_t2_logit": int(r_logit[pos_idx]),
                    })
        return {
            "n_stars": n_stars, "n_multi_epoch_stars": int(multi.sum()),
            "sigma_pair": round(sigma_pair, 3), "n_vsx_total": len(all_vsx_names), "n_vsx_in_qA": len(rows),
        }, rows


def compute_tau_rs(scores: np.ndarray, anchors: np.ndarray, mag_rank: np.ndarray) -> float:
    br = anchors & (mag_rank <= 0.40)
    sa = scores[br] if br.sum() >= 25 else scores[anchors]
    mu_p = MU_GLOBAL if len(sa) < 15 else (len(sa) / (len(sa) + ADAPT_N0)) * float(np.quantile(sa, 0.75)) + (ADAPT_N0 / (len(sa) + ADAPT_N0)) * MU_GLOBAL
    return float(TAU_GLOBAL + ADAPT_SLOPE * (mu_p - MU_GLOBAL))


def fit_gaia_phot_curve(g_vals: np.ndarray, m_vals: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ok = np.isfinite(g_vals) & np.isfinite(m_vals)
    g, m = g_vals[ok], m_vals[ok]
    if len(g) < 40:
        off = float(np.median(m - g)) if len(g) else 0.0
        return np.array([5.0, 20.0]), np.array([5.0 + off, 20.0 + off]), np.array([0.35, 0.35])
    n_bins = int(np.clip(len(g) // 200, 4, 12))
    edges = np.quantile(g, np.linspace(0.0, 1.0, n_bins + 1))
    gm, mm, sm = [], [], []
    for b in range(n_bins):
        sel = (g >= edges[b]) & (g <= edges[b + 1] if b == n_bins - 1 else g < edges[b + 1])
        if sel.sum() < 10:
            continue
        gv, mv = g[sel], m[sel]
        mg, mmed = float(np.median(gv)), float(np.median(mv))
        mad = 1.4826 * float(np.median(np.abs(mv - mmed)))
        if not gm or mg > gm[-1] + 1e-3:
            gm.append(mg); mm.append(mmed); sm.append(max(mad, 0.15))
    if len(gm) < 2:
        off = float(np.median(m - g))
        return np.array([5.0, 20.0]), np.array([5.0 + off, 20.0 + off]), np.array([0.35, 0.35])
    return np.asarray(gm, float), np.asarray(mm, float), np.asarray(sm, float)


def eval_gaia_phot_curve(g_q: np.ndarray, gm: np.ndarray, mm: np.ndarray, sm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pred, sig = np.interp(g_q, gm, mm), np.interp(g_q, gm, sm)
    sl_lo = float(np.clip((mm[1] - mm[0]) / max(gm[1] - gm[0], 1e-3), 0.3, 1.5))
    sl_hi = float(np.clip((mm[-1] - mm[-2]) / max(gm[-1] - gm[-2], 1e-3), 0.3, 1.5))
    lo_m, hi_m = g_q < gm[0], g_q > gm[-1]
    pred[lo_m] = mm[0] + sl_lo * (g_q[lo_m] - gm[0])
    pred[hi_m] = mm[-1] + sl_hi * (g_q[hi_m] - gm[-1])
    return pred, sig


def _ranks_desc(scores: np.ndarray) -> np.ndarray:
    order = np.argsort(-scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.int32)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.int32)
    return ranks


def _score_plate_qA(
    idxs: np.ndarray, det_mag: np.ndarray, sc: np.ndarray, g_idx: np.ndarray, g_mag: np.ndarray,
    gm: np.ndarray, mm: np.ndarray, sm: np.ndarray, n_det: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pos = np.full(n_det, -1, dtype=np.int32)
    if not len(idxs):
        z0 = np.zeros(0, float)
        return z0, z0, np.zeros(0, np.int32), np.zeros(0, np.int32), pos
    pos[idxs] = np.arange(len(idxs), dtype=np.int32)
    mp, sp = eval_gaia_phot_curve(g_mag[g_idx[idxs]], gm, mm, sm)
    resid = det_mag[idxs] - mp
    zg = np.abs(resid) / sp
    return resid, zg, _ranks_desc(zg), _ranks_desc(sc[idxs]), pos


def _eval_cross_archive(aid: str, manifest: dict, vsx_by_field: dict, sess_t2: ort.InferenceSession) -> dict:
    c_vsx = chord(3.5 if aid == "102" else 5.0)
    wk_rows, epoch_records = [], []
    fv_t2, fv_app, fm_t2, fm_app = [], [], [], []

    for fld in manifest["archives"][aid]["fields"]:
        fid = fld["field_id"]
        g_files = sorted(GAIA_DIR.glob(f"{fid}_g*_crop.npz"))
        if not g_files:
            continue
        zg = np.load(g_files[0], allow_pickle=False)
        gaia_raw = {k: zg[k] for k in zg.files}
        zg.close()

        ref_paths = [T1_DIR / "det_pos" / f"p{int(r['plate'])}_s{int(r['scan_id'])}.npz" for r in fld["refs"]]
        ref_paths = [p for p in ref_paths if p.exists()][:12]
        has_full_refs = len(ref_paths) >= 8
        prim_paths = ref_paths[:-2] if has_full_refs else ref_paths
        min_cov = min(8, len(prim_paths)) if has_full_refs else 0

        # Precompute ref matches across all 4 image plates in one streaming pass over prim_paths (4x faster, low RAM)
        plate_objs = []
        for pinfo in fld["images"]:
            pid, sid = int(pinfo["plate"]), int(pinfo["scan_id"])
            dpath = T1_DIR / "det_t2" / f"p{pid}_s{sid}.npz"
            if not dpath.exists():
                continue
            zd = np.load(dpath, allow_pickle=False)
            ra_d, dec_d = zd["ra"].copy(), zd["dec"].copy()
            zd.close()
            pscale = float(pinfo["pixel_scale"])
            sigma = float(pinfo["sigma"]) if math.isfinite(float(pinfo["sigma"])) else pscale
            r_assoc = float(np.clip(max(5.0 * sigma, 2.5 * pscale), 2.5, 30.0))
            r_veto = float(min(40.0, max(r_assoc * 1.5, 4.0 * pscale)))
            plate_objs.append({
                "pinfo": pinfo, "dpath": dpath, "ra": ra_d, "dec": dec_d,
                "here": unit_vecs(ra_d, dec_d), "c_assoc": chord(r_assoc), "c_veto": chord(r_veto),
                "c_halo": chord(max(25.0, 20.0 * pscale)),
                "cover": np.zeros(len(ra_d), dtype=np.int16),
                "match": np.zeros(len(ra_d), dtype=np.int16),
                "near": np.zeros(len(ra_d), dtype=np.int16),
            })

        for rp in prim_paths:
            zr = np.load(rp, allow_pickle=False)
            ra_r, dec_r = zr["ra"], zr["dec"]
            zr.close()
            r0_b, r1_b = float(np.percentile(ra_r, 0.5)), float(np.percentile(ra_r, 99.5))
            d0_b, d1_b = float(np.percentile(dec_r, 0.5)), float(np.percentile(dec_r, 99.5))
            rtree = cKDTree(unit_vecs(ra_r, dec_r))
            for po in plate_objs:
                ins = (po["dec"] >= d0_b) & (po["dec"] <= d1_b) if (r1_b - r0_b > 180.0) else (
                    (po["ra"] >= r0_b) & (po["ra"] <= r1_b) & (po["dec"] >= d0_b) & (po["dec"] <= d1_b)
                )
                dist = rtree.query(po["here"], distance_upper_bound=po["c_veto"])[0]
                po["cover"] += ins
                po["match"] += ins & (dist < po["c_assoc"])
                po["near"] += ins & (dist < po["c_veto"])
            del ra_r, dec_r, rtree

        targets = vsx_by_field.get(fid, [])
        t_ra = np.array([t["ra"] for t in targets], float) if targets else np.zeros(0)
        t_dec = np.array([t["dec"] for t in targets], float) if targets else np.zeros(0)
        t_vecs = unit_vecs(t_ra, t_dec) if targets else np.zeros((0, 3))

        acc_t2, acc_app = FieldAccum(len(gaia_raw["g"])), FieldAccum(len(gaia_raw["g"]))
        v_gid_t2: dict[int, list[dict]] = {}
        v_gid_app: dict[int, list[dict]] = {}
        v_names: set[str] = set()

        for po in plate_objs:
            pinfo = po["pinfo"]
            pid = int(pinfo["plate"])
            w_px, h_px = float(pinfo["width"]), float(pinfo["height"])
            zd = np.load(po["dpath"], allow_pickle=False)
            det = {k: zd[k] for k in zd.files}
            zd.close()
            here, c_assoc, c_veto, c_halo = po["here"], po["c_assoc"], po["c_veto"], po["c_halo"]
            cover, match, near = po["cover"], po["match"], po["near"]
            n_det = len(here)

            gra, gdec = propagate_gaia(gaia_raw, pinfo["year_mid"])
            g_vecs = unit_vecs(gra, gdec)
            g_dist, g_idx = cKDTree(g_vecs).query(here, distance_upper_bound=c_veto)
            bm = gaia_raw["g"] < 11.0
            in_halo = (cKDTree(g_vecs[bm]).query(here, distance_upper_bound=c_halo)[0] < c_halo) if bm.any() else np.zeros(n_det, bool)
            del g_vecs

            X_t2, anc, mr, t2_st = compute_t2_features(det, w_px, h_px)
            edge_px = float(t2_st["edge_px"])
            sc = sess_t2.run(["logit"], {"features": X_t2})[0].ravel()
            del X_t2
            tau_rs = compute_tau_rs(sc, anc, mr)
            keep_t2 = sc >= tau_rs
            keep_app = np.nan_to_num(det["model_prediction"], nan=-1.0) >= 0.90
            sf = np.nan_to_num(det["sextractor_flags"], nan=0.0).astype(int)
            in_gaia = g_dist < c_assoc

            wcs = WCS(fits.Header.fromstring(str(det["header_wcs"].item()).replace("\\n", "\n"), sep="\n"))
            interior = (det["dist_edge"] >= edge_px) & np.isfinite(det["mag_auto"])

            if has_full_refs:
                in_good, _ = _gaia_to_plate_cells(
                    det, gra, gdec, gaia_raw["g"], wcs, cover, min_cov, c_assoc, pinfo["faint_limit"],
                    float(np.nanmin(det["x_source"])), float(np.nanmax(det["x_source"])),
                    float(np.nanmin(det["y_source"])), float(np.nanmax(det["y_source"])),
                )
                usable_w = interior & in_good & (cover >= min_cov)
                mag_comp = float(np.nanpercentile(det["mag_auto"][usable_w & in_gaia], 95)) if (usable_w & in_gaia).any() else 99.0
                lbl = np.full(n_det, OPEN, dtype=np.int8)
                lbl[usable_w & in_gaia & (match >= 0.30 * cover)] = STAR
                lbl[usable_w & (g_dist >= c_veto) & (near == 0) & (det["mag_auto"] <= mag_comp)] = FLAW
                st2, sapp = usable_w & keep_t2, usable_w & keep_app
                qA_w = st2 & in_gaia
                qBb = st2 & (g_dist >= c_veto) & (~in_halo) & (det["mag_auto"] <= mag_comp) & (sf == 0)
                qB1_w, qB2_w = qBb & (match >= 2), qBb & (near == 0)
                wk_rows.append({
                    "field": fid, "plate": pid,
                    "raw_t2_flaw_plus_open": int((st2 & (lbl != STAR)).sum()),
                    "raw_t2_open": int((st2 & (lbl == OPEN)).sum()),
                    "raw_t2_flaw": int((st2 & (lbl == FLAW)).sum()),
                    "raw_app_flaw_plus_open": int((sapp & (lbl != STAR)).sum()),
                    "queue_A": int(qA_w.sum()), "queue_B1_sub_gaia": int(qB1_w.sum()),
                    "queue_B2_single_epoch": int(qB2_w.sum()), "queue_B_total": int((qB1_w | qB2_w).sum()),
                    "queue_C_suppressed": int((st2 & (~qA_w) & (~qB1_w) & (~qB2_w)).sum()),
                })
            else:
                mag_comp = float(np.nanpercentile(det["mag_auto"][interior & in_gaia], 95)) if (interior & in_gaia).any() else 99.0
            del gra, gdec

            clean_g = interior & keep_t2 & in_gaia & (sf == 0)
            gm, mm, sm = fit_gaia_phot_curve(gaia_raw["g"][g_idx[clean_g]], det["mag_auto"][clean_g])
            qA_t2, qA_app = np.flatnonzero(interior & keep_t2 & in_gaia), np.flatnonzero(interior & keep_app & in_gaia)
            r_t2, z_t2, rk_z_t2, rk_sc_t2, pos_t2 = _score_plate_qA(qA_t2, det["mag_auto"], sc, g_idx, gaia_raw["g"], gm, mm, sm, n_det)
            r_app, z_app, rk_z_app, _, pos_app = _score_plate_qA(qA_app, det["mag_auto"], sc, g_idx, gaia_raw["g"], gm, mm, sm, n_det)
            acc_t2.add(g_idx[qA_t2], r_t2, z_t2, sc[qA_t2])
            acc_app.add(g_idx[qA_app], r_app, z_app, sc[qA_app])

            if targets:
                tx, ty = wcs.all_world2pix(t_ra, t_dec, 1)
                elig = np.flatnonzero(np.isfinite(tx) & np.isfinite(ty) & (tx >= edge_px) & (tx <= w_px - edge_px) & (ty >= edge_px) & (ty <= h_px - edge_px))
                if len(elig):
                    dists, inds = cKDTree(here).query(t_vecs[elig], k=1, distance_upper_bound=c_vsx)
                    for kl, ti in enumerate(elig):
                        if not math.isfinite(float(dists[kl])) or float(dists[kl]) >= c_vsx:
                            continue
                        di = int(inds[kl])
                        if not interior[di]:
                            continue
                        t = targets[int(ti)]
                        v_names.add(t["name"])
                        if not keep_t2[di]:
                            ql = "rejected_t2"
                        elif in_gaia[di]:
                            ql = "A"
                        elif (g_dist[di] >= c_veto) and (not in_halo[di]) and (det["mag_auto"][di] <= mag_comp) and (sf[di] == 0):
                            ql = "B1" if match[di] >= 2 else ("B2" if near[di] == 0 else "C")
                        else:
                            ql = "C"
                        pt, pa = int(pos_t2[di]), int(pos_app[di])
                        if pt >= 0:
                            v_gid_t2.setdefault(int(g_idx[di]), []).append({"name": t["name"], "type": t["type"], "field": fid, "archive": int(aid)})
                        if pa >= 0:
                            v_gid_app.setdefault(int(g_idx[di]), []).append({"name": t["name"], "type": t["type"], "field": fid, "archive": int(aid)})
                        epoch_records.append({
                            "archive": int(aid), "field": fid, "plate": pid, "name": t["name"], "type": t["type"],
                            "keep_t2": bool(keep_t2[di]), "keep_app": bool(keep_app[di]), "queue": ql,
                            "n_qA_t2": len(qA_t2), "n_qA_app": len(qA_app),
                            "z_gaia_t2": None if pt < 0 else round(float(z_t2[pt]), 2),
                            "rank_plate_t2_z": None if pt < 0 else int(rk_z_t2[pt]),
                            "rank_plate_t2_logit": None if pt < 0 else int(rk_sc_t2[pt]),
                            "rank_plate_app_z": None if pa < 0 else int(rk_z_app[pa]),
                        })
            del det, sc, anc, mr, g_dist, g_idx, pos_t2, pos_app
            gc.collect()

        if v_names:
            m2, r2 = acc_t2.summarize(v_gid_t2, v_names)
            ma, ra = acc_app.summarize(v_gid_app, v_names)
            fm_t2.append({"field": fid, **m2}); fm_app.append({"field": fid, **ma})
            fv_t2.extend(r2); fv_app.extend(ra)
        del gaia_raw, plate_objs, acc_t2, acc_app
        gc.collect()
        print(f"  arch {aid} done {fid} (vsx epochs={len(epoch_records)})", flush=True)

    return {"workload_plates": wk_rows, "epoch_records": epoch_records, "field_vsx_t2": fv_t2, "field_vsx_app": fv_app, "field_meta_t2": fm_t2, "field_meta_app": fm_app}


def _eval_bamberg_dev(r0: dict, vsx_by_field: dict, sess_t2: ort.InferenceSession) -> dict:
    c_assoc, c_veto, c_halo = chord(10.0), chord(15.0), chord(60.0)
    wk_rows, epoch_records = [], []
    fv_t2, fv_app, fm_t2, fm_app = [], [], [], []

    for fld in r0["dev_expanded"]:
        rh, dc = fld["center"]
        fid = f"f_{rh:02d}_{'m' if dc < 0 else 'p'}{abs(dc):02d}"
        p_t2 = T1_DIR / "fields" / "bamberg_dev_expanded" / f"{fid}.npz"
        if not p_t2.exists():
            continue
        zt = np.load(p_t2, allow_pickle=False)
        pids = [int(x) for x in zt["plate_ids"]]
        zt.close()

        g_dict = fetch_gaia_field(rh, dc)
        g_mag = g_dict["g"]
        g_vecs = unit_vecs(g_dict["ra"], g_dict["dec"])
        g_tree = cKDTree(g_vecs)
        bm = g_mag < 11.0
        bright_tree = cKDTree(g_vecs[bm]) if bm.any() else None
        del g_vecs

        targets = vsx_by_field.get(fid, [])
        t_ra = np.array([t["ra"] for t in targets], float) if targets else np.zeros(0)
        t_dec = np.array([t["dec"] for t in targets], float) if targets else np.zeros(0)
        t_vecs = unit_vecs(t_ra, t_dec) if targets else np.zeros((0, 3))

        acc_t2, acc_app = FieldAccum(len(g_mag)), FieldAccum(len(g_mag))
        v_gid_t2: dict[int, list[dict]] = {}
        v_gid_app: dict[int, list[dict]] = {}
        v_names: set[str] = set()

        for pid in pids:
            dfiles = sorted((T1_DIR / "det_t2").glob(f"p{pid}_*.npz"))
            if not dfiles:
                continue
            zd = np.load(dfiles[0], allow_pickle=False)
            det = {k: zd[k] for k in zd.files}
            zd.close()
            if "header_wcs" not in det or "mag_auto" not in det:
                continue

            w_px, h_px = float(np.nanmax(det["x_source"]) + 32.0), float(np.nanmax(det["y_source"]) + 32.0)
            X_t2, anc, mr, t2_st = compute_t2_features(det, w_px, h_px)
            edge_px = float(t2_st["edge_px"])
            sc = sess_t2.run(["logit"], {"features": X_t2})[0].ravel()
            del X_t2
            tau_rs = compute_tau_rs(sc, anc, mr)
            keep_t2, keep_app = sc >= tau_rs, np.nan_to_num(det["model_prediction"], nan=-1.0) >= 0.90
            sf = np.nan_to_num(det["sextractor_flags"], nan=0.0).astype(int)

            here = unit_vecs(det["ra"], det["dec"])
            n_det = len(here)
            g_dist, g_idx = g_tree.query(here, distance_upper_bound=c_veto)
            in_gaia = g_dist < c_assoc
            in_halo = (bright_tree.query(here, distance_upper_bound=c_halo)[0] < c_halo) if bright_tree is not None else np.zeros(n_det, bool)
            interior = (det["dist_edge"] >= edge_px) & np.isfinite(det["mag_auto"])
            mag_comp = float(np.nanpercentile(det["mag_auto"][interior & in_gaia], 95)) if (interior & in_gaia).any() else 99.0

            clean_g = interior & keep_t2 & in_gaia & (sf == 0)
            gm, mm, sm = fit_gaia_phot_curve(g_mag[g_idx[clean_g]], det["mag_auto"][clean_g])
            qA_t2, qA_app = np.flatnonzero(interior & keep_t2 & in_gaia), np.flatnonzero(interior & keep_app & in_gaia)
            r_t2, z_t2, rk_z_t2, rk_sc_t2, pos_t2 = _score_plate_qA(qA_t2, det["mag_auto"], sc, g_idx, g_mag, gm, mm, sm, n_det)
            r_app, z_app, rk_z_app, _, pos_app = _score_plate_qA(qA_app, det["mag_auto"], sc, g_idx, g_mag, gm, mm, sm, n_det)
            acc_t2.add(g_idx[qA_t2], r_t2, z_t2, sc[qA_t2])
            acc_app.add(g_idx[qA_app], r_app, z_app, sc[qA_app])

            qB_m = interior & keep_t2 & (g_dist >= c_veto) & (~in_halo) & (det["mag_auto"] <= mag_comp) & (sf == 0)
            wk_rows.append({
                "field": fid, "plate": pid, "raw_t2_non_gaia": int((interior & keep_t2 & (~in_gaia)).sum()),
                "queue_A": len(qA_t2), "queue_B_total": int(qB_m.sum()),
                "queue_C_suppressed": int((interior & keep_t2 & (~in_gaia) & (~qB_m)).sum()),
            })

            if targets:
                wcs = WCS(fits.Header.fromstring(str(det["header_wcs"].item()).replace("\\n", "\n"), sep="\n"))
                tx, ty = wcs.all_world2pix(t_ra, t_dec, 1)
                elig = np.flatnonzero(np.isfinite(tx) & np.isfinite(ty) & (tx >= edge_px) & (tx <= w_px - edge_px) & (ty >= edge_px) & (ty <= h_px - edge_px))
                if len(elig):
                    dists, inds = cKDTree(here).query(t_vecs[elig], k=1, distance_upper_bound=c_assoc)
                    for kl, ti in enumerate(elig):
                        if not math.isfinite(float(dists[kl])) or float(dists[kl]) >= c_assoc:
                            continue
                        di = int(inds[kl])
                        if not interior[di]:
                            continue
                        t = targets[int(ti)]
                        v_names.add(t["name"])
                        ql = "rejected_t2" if not keep_t2[di] else ("A" if in_gaia[di] else ("B2" if qB_m[di] else "C"))
                        pt, pa = int(pos_t2[di]), int(pos_app[di])
                        if pt >= 0:
                            v_gid_t2.setdefault(int(g_idx[di]), []).append({"name": t["name"], "type": t["type"], "field": fid, "archive": 203})
                        if pa >= 0:
                            v_gid_app.setdefault(int(g_idx[di]), []).append({"name": t["name"], "type": t["type"], "field": fid, "archive": 203})
                        epoch_records.append({
                            "archive": 203, "field": fid, "plate": pid, "name": t["name"], "type": t["type"],
                            "keep_t2": bool(keep_t2[di]), "keep_app": bool(keep_app[di]), "queue": ql,
                            "n_qA_t2": len(qA_t2), "n_qA_app": len(qA_app),
                            "z_gaia_t2": None if pt < 0 else round(float(z_t2[pt]), 2),
                            "rank_plate_t2_z": None if pt < 0 else int(rk_z_t2[pt]),
                            "rank_plate_t2_logit": None if pt < 0 else int(rk_sc_t2[pt]),
                            "rank_plate_app_z": None if pa < 0 else int(rk_z_app[pa]),
                        })
            del det, here, sc, anc, mr, pos_t2, pos_app
            gc.collect()

        if v_names:
            m2, r2 = acc_t2.summarize(v_gid_t2, v_names)
            ma, ra = acc_app.summarize(v_gid_app, v_names)
            fm_t2.append({"field": fid, **m2}); fm_app.append({"field": fid, **ma})
            fv_t2.extend(r2); fv_app.extend(ra)
        del g_dict, g_tree, bright_tree, acc_t2, acc_app
        gc.collect()
    print(f"  bamberg dev_expanded done (vsx epochs={len(epoch_records)})", flush=True)
    return {"workload_plates": wk_rows, "epoch_records": epoch_records, "field_vsx_t2": fv_t2, "field_vsx_app": fv_app, "field_meta_t2": fm_t2, "field_meta_app": fm_app}


def _workload_summary(rows: list[dict], has_full_refs: bool) -> dict:
    if not rows:
        return {}
    if not has_full_refs:
        raw, qb = np.array([r["raw_t2_non_gaia"] for r in rows], float), np.array([r["queue_B_total"] for r in rows], float)
        return {
            "n_plates": len(rows), "raw_t2_non_gaia_mean": round(float(raw.mean()), 1),
            "queue_B_mean": round(float(qb.mean()), 1), "queue_B_p95": round(float(np.percentile(qb, 95)), 1),
            "mean_reduction_pct": round(100.0 * (1.0 - qb.mean() / max(raw.mean(), 1.0)), 2),
        }
    rt2 = np.array([r["raw_t2_flaw_plus_open"] for r in rows], float)
    rapp = np.array([r["raw_app_flaw_plus_open"] for r in rows], float)
    qb = np.array([r["queue_B_total"] for r in rows], float)
    return {
        "n_plates": len(rows), "raw_t2_flaw_plus_open_mean": round(float(rt2.mean()), 1),
        "raw_t2_flaw_plus_open_p95": round(float(np.percentile(rt2, 95)), 1),
        "raw_app_flaw_plus_open_mean": round(float(rapp.mean()), 1),
        "queue_A_mean": round(float(np.mean([r["queue_A"] for r in rows])), 1),
        "queue_B1_sub_gaia_mean": round(float(np.mean([r["queue_B1_sub_gaia"] for r in rows])), 1),
        "queue_B2_single_epoch_mean": round(float(np.mean([r["queue_B2_single_epoch"] for r in rows])), 1),
        "queue_B_total_mean": round(float(qb.mean()), 1), "queue_B_total_p95": round(float(np.percentile(qb, 95)), 1),
        "queue_C_suppressed_mean": round(float(np.mean([r["queue_C_suppressed"] for r in rows])), 1),
        "queue_B_vs_raw_t2_mean_drop_pct": round(100.0 * (1.0 - qb.mean() / max(rt2.mean(), 1.0)), 2),
        "queue_B_vs_raw_t2_p95_drop_pct": round(100.0 * (1.0 - float(np.percentile(qb, 95)) / max(float(np.percentile(rt2, 95)), 1.0)), 2),
        "queue_B_vs_raw_app_mean_drop_pct": round(100.0 * (1.0 - qb.mean() / max(rapp.mean(), 1.0)), 2),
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
    out = {"n_objects_total": tot, "n_objects_in_t2_qA": len(vsx_t2), "n_objects_in_app_qA": len(vsx_app)}
    for k in TOP_KS:
        out[f"t2_A_multi_r@{k}"] = round(100.0 * sum(r["rank_a_multi"] <= k for r in vsx_t2) / tot, 2)
        out[f"t2_A_single_r@{k}"] = round(100.0 * sum(r["rank_a_single"] <= k for r in vsx_t2) / tot, 2)
        out[f"app_A_multi_r@{k}"] = round(100.0 * sum(r["rank_a_multi"] <= k for r in vsx_app) / tot, 2)
        out[f"t2_logit_only_r@{k}"] = round(100.0 * sum(r["rank_t2_logit"] <= k for r in vsx_t2) / tot, 2)
        out[f"random_r@{k}"] = round(100.0 * sum(m["n_vsx_total"] * min(1.0, k / max(m["n_stars"], 1)) for m in meta_t2) / tot, 3)
    out["enrichment_A_multi_at_50"] = round(out["t2_A_multi_r@50"] / max(out["random_r@50"], 1e-4), 1)
    return out


def main() -> None:
    t0 = time.time()
    manifest = json.loads((INPUTS / "cycle2_track1_manifest.json").read_text())
    r0 = json.loads((INPUTS / "round0_partitions.json").read_text())
    vsx_by_field = json.loads(VSX_CACHE.read_text())
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
    sess_t2 = ort.InferenceSession(str(ROOT / "plate_flaw_applause_tabular_v1.onnx"), sess_options=so, providers=["CPUExecutionProvider"])

    print("=== EVALUATING ZERO-PIXEL TWO-QUEUE RANKER (FAST LOW-RAM) ===", flush=True)
    res106 = _eval_cross_archive("106", manifest, vsx_by_field, sess_t2)
    res102 = _eval_cross_archive("102", manifest, vsx_by_field, sess_t2)
    resbam = _eval_bamberg_dev(r0, vsx_by_field, sess_t2)

    all_ep = res102["epoch_records"] + res106["epoch_records"] + resbam["epoch_records"]
    all_fv_t2 = res102["field_vsx_t2"] + res106["field_vsx_t2"] + resbam["field_vsx_t2"]
    all_fv_app = res102["field_vsx_app"] + res106["field_vsx_app"] + resbam["field_vsx_app"]
    all_fm_t2 = res102["field_meta_t2"] + res106["field_meta_t2"] + resbam["field_meta_t2"]

    q_counts = {q: sum(r["queue"] == q for r in all_ep) for q in ("A", "B1", "B2", "C", "rejected_t2")}
    kept_ab = q_counts["A"] + q_counts["B1"] + q_counts["B2"]
    kept_t2 = sum(r["keep_t2"] for r in all_ep)
    loss_pp = round(100.0 * (kept_t2 - kept_ab) / max(len(all_ep), 1), 2)

    wk102, wk106, wkbam = _workload_summary(res102["workload_plates"], True), _workload_summary(res106["workload_plates"], True), _workload_summary(resbam["workload_plates"], False)
    fld_pooled, ep_pooled = _recall_at_k_fields(all_fv_t2, all_fv_app, all_fm_t2), _recall_at_k_epochs(all_ep)
    g1 = wk102["queue_B_vs_raw_t2_mean_drop_pct"] >= 80.0 and wk102["queue_B_vs_raw_t2_p95_drop_pct"] >= 75.0
    g2 = loss_pp <= 3.0 and (100.0 * kept_ab / max(len(all_ep), 1)) >= 92.5
    g3 = (fld_pooled["enrichment_A_multi_at_50"] >= 5.0) and (fld_pooled["t2_A_multi_r@50"] >= fld_pooled["app_A_multi_r@50"])
    verdict = "PASS_SHIP_RANKER" if (g1 and g2 and g3) else "HOLD_REVIEW"

    top_ranked = sorted(all_fv_t2, key=lambda x: (x["rank_a_multi"], -x["z_swing"]))
    report = {
        "verdict": verdict, "gates": {"workload_102": g1, "vsx_queue_c_loss": g2, "field_enrichment_vs_applause": g3},
        "workload": {"arch_102": wk102, "arch_106": wk106, "bamberg_dev_expanded": wkbam},
        "vsx_routing": {
            "total_epochs": len(all_ep), "kept_t2_rs": kept_t2, "kept_queue_AB": kept_ab,
            "kept_queue_AB_pct": round(100.0 * kept_ab / max(len(all_ep), 1), 2),
            "queue_c_loss_pp": loss_pp, "queue_counts": q_counts,
        },
        "plate_recall_pooled": ep_pooled, "field_recall_pooled": fld_pooled,
        "field_recall_by_archive": {
            "arch_102": _recall_at_k_fields(res102["field_vsx_t2"], res102["field_vsx_app"], res102["field_meta_t2"]),
            "arch_106": _recall_at_k_fields(res106["field_vsx_t2"], res106["field_vsx_app"], res106["field_meta_t2"]),
            "bamberg_dev_expanded": _recall_at_k_fields(resbam["field_vsx_t2"], resbam["field_vsx_app"], resbam["field_meta_t2"]),
        },
        "top_ranked_vsx_objects": top_ranked[:30], "all_ranked_vsx_objects": top_ranked,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    out_p = RESULTS / "cycle3_contextual_ranker.json"
    out_p.write_text(json.dumps(report, indent=1) + "\n")
    print(f"\n=== CYCLE 3 PHASE 2 VERDICT: {verdict} ({report['elapsed_seconds']}s) -> {out_p} ===", flush=True)
    print(json.dumps({k: report[k] for k in ("verdict", "gates", "workload", "vsx_routing", "plate_recall_pooled", "field_recall_pooled")}, indent=2), flush=True)


if __name__ == "__main__":
    main()

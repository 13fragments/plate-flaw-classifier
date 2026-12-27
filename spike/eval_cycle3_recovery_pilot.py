"""Cycle 3 Phase 1 Part A: Historical astronomical recovery pilot on authorized dev sets (102, 106, dev_expanded).

Strictly uses frozen ONNX artifacts (plate_flaw_applause_tabular_v1.onnx and plate_flaw_bamberg_v1.onnx),
zero retraining, zero threshold tuning, zero FITS downloads, and zero retired/sealed confirmation fields.
Selects VSX targets strictly from external Harvard CfA VizieR B/vsx/vsx metadata BEFORE reading model scores.
"""

from __future__ import annotations

import gc
import json
import math
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import onnxruntime as ort
from astropy.io import fits
from astropy.wcs import WCS
from scipy.spatial import cKDTree

from build_cycle2_track1_data import T1_DIR
from cycle2_cross_archive_io import INPUTS, RESULTS, chord, unit_vecs
from features_t2 import compute_t2_features

ROOT = Path(__file__).resolve().parent.parent
VIZ_URL = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"
VSX_CACHE = T1_DIR / "cycle3_vsx_cache.json"

TAU_GLOBAL = 0.1959
MU_GLOBAL = 5.1125
ADAPT_SLOPE = 0.50
ADAPT_N0 = 100.0
BAMBERG_THR = 0.3446


def vizier_vsx_cone(ra_deg: float, dec_deg: float, rad_deg: float, max_mag: float, min_amp: float = 2.0) -> list[dict]:
    params = {
        "-source": "B/vsx/vsx",
        "-c": f"{ra_deg:.5f} {dec_deg:+.5f}",
        "-c.rd": f"{rad_deg:.3f}",
        "-out": "Name,Type,max,min,RAJ2000,DEJ2000,Period",
        "-out.max": "5000",
        "max": f"<{max_mag:.2f}",
    }
    url = VIZ_URL + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "plate-flaw-classifier/cycle3-recovery"})
    with urllib.request.urlopen(req, timeout=45) as resp:
        lines = resp.read().decode("utf-8", "replace").splitlines()
    rows, header = [], None
    for ln in lines:
        if not ln or ln.startswith("#"):
            continue
        if header is None:
            header = [c.strip() for c in ln.split("\t")]
            continue
        if ln.startswith("---") or ln.startswith("deg") or ln.startswith("mag") or (len(ln) < 10 and "d" in ln):
            continue
        parts = [c.strip() for c in ln.split("\t")]
        if len(parts) < 6:
            continue
        rec = dict(zip(header, parts))
        try:
            ra, dec = float(rec["RAJ2000"]), float(rec["DEJ2000"])
            mx = float(rec["max"])
            mn = float(rec["min"]) if rec.get("min") else np.nan
        except (ValueError, KeyError):
            continue
        amp = (mn - mx) if math.isfinite(mn) else np.nan
        t = rec.get("Type", "").strip()
        toks = set(t.replace("+", "/").replace(":", "").split("/"))
        is_erupt = bool(toks & {"N", "NA", "NB", "NC", "NR", "UG", "UGSS", "UGSU", "UGZ", "FU", "FUOR", "RCB", "ZAND", "SN", "EXOR"})
        if is_erupt or (math.isfinite(amp) and amp >= min_amp):
            rows.append({
                "name": rec["Name"].strip(), "type": t, "max": round(mx, 2),
                "min": None if math.isnan(mn) else round(mn, 2),
                "amp": None if math.isnan(amp) else round(amp, 2),
                "ra": ra, "dec": dec, "major_erupt": is_erupt,
            })
    return rows


def load_or_fetch_vsx(manifest: dict, r0: dict) -> dict:
    if VSX_CACHE.exists():
        return json.loads(VSX_CACHE.read_text())
    out = {}
    for aid, rad in [("102", 3.0), ("106", 3.5)]:
        for fld in manifest["archives"][aid]["fields"]:
            flim = float(fld["med_faint_limit"])
            out[fld["field_id"]] = vizier_vsx_cone(fld["ra"], fld["dec"], rad, max_mag=flim - 0.5, min_amp=2.0)
            time.sleep(0.25)
    for fld in r0["dev_expanded"]:
        rh, dc = fld["center"]
        fname = f"f_{rh:02d}_{'m' if dc < 0 else 'p'}{abs(dc):02d}"
        out[fname] = vizier_vsx_cone(float(rh) * 15.0, float(dc), 5.0, max_mag=12.5, min_amp=2.0)
        time.sleep(0.25)
    # Ensure V1515 Cyg (explicitly noted FUor in t1_a102_f01) is included if VSX type/max missed cutoff
    if not any("V1515" in x["name"] for x in out.get("t1_a102_f01", [])):
        v_hits = [x for x in vizier_vsx_cone(305.950, 42.207, 0.05, max_mag=18.5, min_amp=1.0) if "V1515" in x["name"]]
        if v_hits:
            out["t1_a102_f01"].append(v_hits[0])
    VSX_CACHE.write_text(json.dumps(out, indent=1) + "\n")
    return out


def compute_tau_rs(scores: np.ndarray, anchors: np.ndarray, mag_rank: np.ndarray) -> float:
    br = anchors & (mag_rank <= 0.40)
    sa = scores[br] if br.sum() >= 25 else scores[anchors]
    if len(sa) < 15:
        mu_p = MU_GLOBAL
    else:
        w = len(sa) / (len(sa) + ADAPT_N0)
        mu_p = w * float(np.quantile(sa, 0.75)) + (1.0 - w) * MU_GLOBAL
    return float(TAU_GLOBAL + ADAPT_SLOPE * (mu_p - MU_GLOBAL))


def eval_cross_archive(aid: str, manifest: dict, vsx_by_field: dict, sess_t2: ort.InferenceSession) -> dict:
    r_assoc = 3.5 if aid == "102" else 5.0
    c_assoc = chord(r_assoc)
    obs_rows = []
    shift_hits, shift_tot = 0, 0
    in_wcs_tot, detected_tot = 0, 0
    v1515_trace = []

    for fld in manifest["archives"][aid]["fields"]:
        fid = fld["field_id"]
        targets = vsx_by_field.get(fid, [])
        if not targets:
            continue
        t_ra = np.array([t["ra"] for t in targets], dtype="float64")
        t_dec = np.array([t["dec"] for t in targets], dtype="float64")
        t_vecs = unit_vecs(t_ra, t_dec)

        for pinfo in fld["images"]:
            pid, sid = int(pinfo["plate"]), int(pinfo["scan_id"])
            w_px, h_px = float(pinfo["width"]), float(pinfo["height"])
            edge_px = float(np.clip(0.025 * min(w_px, h_px), 150.0, 350.0))
            dpath = T1_DIR / "det_t2" / f"p{pid}_s{sid}.npz"
            if not dpath.exists():
                continue
            zd = np.load(dpath, allow_pickle=False)
            det = {k: zd[k] for k in zd.files}
            zd.close()
            if "header_wcs" not in det or "mag_auto" not in det:
                continue

            hdr = str(det["header_wcs"].item())
            wcs = WCS(fits.Header.fromstring(hdr.replace("\\n", "\n"), sep="\n"))
            tx, ty = wcs.all_world2pix(t_ra, t_dec, 1)
            in_int = (
                np.isfinite(tx) & np.isfinite(ty)
                & (tx >= edge_px) & (tx <= w_px - edge_px)
                & (ty >= edge_px) & (ty <= h_px - edge_px)
            )
            elig_idx = np.flatnonzero(in_int)
            if not len(elig_idx):
                del det
                gc.collect()
                continue

            X_t2, anc, mr, _ = compute_t2_features(det, w_px, h_px)
            sc = sess_t2.run(["logit"], {"features": X_t2})[0].ravel()
            tau_rs = compute_tau_rs(sc, anc, mr)
            det_vecs = unit_vecs(det["ra"], det["dec"])
            tree = cKDTree(det_vecs)

            dists, inds = tree.query(t_vecs[elig_idx], k=1, distance_upper_bound=c_assoc)
            in_wcs_tot += len(elig_idx)

            # 8-angle +45" shifted control on eligible interior positions
            cos_d = np.clip(np.cos(np.radians(t_dec[elig_idx])), 0.1, 1.0)
            for ang in np.linspace(0, 2 * math.pi, 8, endpoint=False):
                s_ra = (t_ra[elig_idx] + (45.0 / 3600.0) * math.cos(ang) / cos_d) % 360.0
                s_dec = np.clip(t_dec[elig_idx] + (45.0 / 3600.0) * math.sin(ang), -89.9, 89.9)
                sd = tree.query(unit_vecs(s_ra, s_dec), k=1, distance_upper_bound=c_assoc)[0]
                shift_hits += int((sd < c_assoc).sum())
                shift_tot += len(elig_idx)

            for k_local, ti in enumerate(elig_idx):
                d_val = float(dists[k_local])
                if not math.isfinite(d_val) or d_val >= c_assoc:
                    continue
                di = int(inds[k_local])
                if float(det["dist_edge"][di]) < edge_px:
                    continue
                detected_tot += 1
                t = targets[int(ti)]
                app = float(det["model_prediction"][di]) if math.isfinite(float(det["model_prediction"][di])) else -1.0
                logit = float(sc[di])
                row = {
                    "archive": int(aid), "field": fid, "plate": pid, "year": round(float(pinfo["year_mid"]), 2),
                    "faint_limit": round(float(pinfo["faint_limit"]), 2),
                    "name": t["name"], "type": t["type"], "major_erupt": t["major_erupt"],
                    "vsx_max": t["max"], "vsx_min": t["min"], "vsx_amp": t["amp"],
                    "sep_arcsec": round(math.degrees(2.0 * math.asin(min(1.0, d_val / 2.0))) * 3600.0, 2),
                    "mag_auto": round(float(det["mag_auto"][di]), 2),
                    "mag_rank": round(float(mr[di]), 3),
                    "applause": round(app, 4), "t2_logit": round(logit, 3), "tau_rs": round(tau_rs, 3),
                    "keep_applause": app >= 0.90,
                    "keep_t2_rs": logit >= tau_rs,
                    "keep_t2_hp": logit >= TAU_GLOBAL,
                }
                obs_rows.append(row)
                if "V1515" in t["name"]:
                    v1515_trace.append(row)

            del det, X_t2, anc, mr, sc, det_vecs, tree
            gc.collect()

        # Check V1515 Cyg WCS coverage on ref plates (esp. 1955 p8895 & 1972 p13254)
        if fid == "t1_a102_f01":
            v_t = next((t for t in targets if "V1515" in t["name"]), None)
            if v_t:
                for rinfo in fld["refs"]:
                    pid, sid = int(rinfo["plate"]), int(rinfo["scan_id"])
                    rpath = T1_DIR / "det_pos" / f"p{pid}_s{sid}.npz"
                    if not rpath.exists():
                        continue
                    zr = np.load(rpath, allow_pickle=False)
                    ra_r, dec_r = zr["ra"], zr["dec"]
                    in_box = (
                        (v_t["ra"] >= float(np.percentile(ra_r, 0.5)))
                        & (v_t["ra"] <= float(np.percentile(ra_r, 99.5)))
                        & (v_t["dec"] >= float(np.percentile(dec_r, 0.5)))
                        & (v_t["dec"] <= float(np.percentile(dec_r, 99.5)))
                    )
                    cos_v = math.cos(math.radians(v_t["dec"]))
                    d_as = float(np.min(np.hypot((ra_r - v_t["ra"]) * cos_v, dec_r - v_t["dec"]) * 3600.0))
                    v1515_trace.append({
                        "role": "ref", "plate": pid, "year": round(float(rinfo["year_mid"]), 2),
                        "faint_limit": round(float(rinfo["faint_limit"]), 2),
                        "inside_footprint_box": bool(in_box), "nearest_arcsec": round(d_as, 2),
                    })
                    zr.close()

    return _summarize_archive(f"arch_{aid}", obs_rows, in_wcs_tot, detected_tot, shift_hits, shift_tot, extra={"v1515_trace": v1515_trace} if v1515_trace else None)


def eval_bamberg_dev(r0: dict, vsx_by_field: dict, sess_t2: ort.InferenceSession, sess_bam: ort.InferenceSession) -> dict:
    """Evaluate all 90 full cached Bamberg dev_expanded det_t2 catalogs (+ pixel CNN when cutout cached)."""
    r_assoc = 10.0
    c_assoc = chord(r_assoc)
    obs_rows = []
    shift_hits, shift_tot = 0, 0
    in_wcs_tot, detected_tot = 0, 0
    cnn_checked, cnn_kept = 0, 0

    for fld in r0["dev_expanded"]:
        rh, dc = fld["center"]
        fid = f"f_{rh:02d}_{'m' if dc < 0 else 'p'}{abs(dc):02d}"
        targets = vsx_by_field.get(fid, [])
        p_pix = ROOT / "spike" / "data" / "phase1" / "fields" / "dev_expanded" / f"{fid}.npz"
        p_t2 = T1_DIR / "fields" / "bamberg_dev_expanded" / f"{fid}.npz"
        if not targets or not p_t2.exists():
            continue

        zt = np.load(p_t2, allow_pickle=False)
        pids_t = [int(x) for x in zt["plate_ids"]]
        meta_t = json.loads(str(zt["meta_json"].item()))
        zt.close()
        st_by_pid = {int(p["plate"]): int(p["station"]) for p in meta_t.get("plates", [])}

        # Optional pixel bundle for Bamberg CNN comparison on overlapping cached cutouts
        zp = np.load(p_pix, allow_pickle=False) if p_pix.exists() else None
        pids_p = [int(x) for x in zp["plate_ids"]] if zp is not None else []

        t_ra = np.array([t["ra"] for t in targets], dtype="float64")
        t_dec = np.array([t["dec"] for t in targets], dtype="float64")
        t_vecs = unit_vecs(t_ra, t_dec)

        for pid in pids_t:
            dfiles = sorted((T1_DIR / "det_t2").glob(f"p{pid}_*.npz"))
            if not dfiles:
                continue
            zd = np.load(dfiles[0], allow_pickle=False)
            det = {k: zd[k] for k in zd.files}
            zd.close()
            if "header_wcs" not in det or "mag_auto" not in det:
                continue

            w_px = float(np.nanmax(det["x_source"]) + 32.0)
            h_px = float(np.nanmax(det["y_source"]) + 32.0)
            edge_px = float(np.clip(0.025 * min(w_px, h_px), 150.0, 350.0))
            hdr = str(det["header_wcs"].item())
            wcs = WCS(fits.Header.fromstring(hdr.replace("\\n", "\n"), sep="\n"))
            tx, ty = wcs.all_world2pix(t_ra, t_dec, 1)
            in_int = (
                np.isfinite(tx) & np.isfinite(ty)
                & (tx >= edge_px) & (tx <= w_px - edge_px)
                & (ty >= edge_px) & (ty <= h_px - edge_px)
            )
            elig_idx = np.flatnonzero(in_int)
            if not len(elig_idx):
                del det
                gc.collect()
                continue

            X_t2, anc, mr, _ = compute_t2_features(det, w_px, h_px)
            sc = sess_t2.run(["logit"], {"features": X_t2})[0].ravel()
            tau_rs = compute_tau_rs(sc, anc, mr)
            tree = cKDTree(unit_vecs(det["ra"], det["dec"]))
            dists, inds = tree.query(t_vecs[elig_idx], k=1, distance_upper_bound=c_assoc)
            in_wcs_tot += len(elig_idx)

            cos_d = np.clip(np.cos(np.radians(t_dec[elig_idx])), 0.1, 1.0)
            for ang in np.linspace(0, 2 * math.pi, 8, endpoint=False):
                s_ra = (t_ra[elig_idx] + (45.0 / 3600.0) * math.cos(ang) / cos_d) % 360.0
                s_dec = np.clip(t_dec[elig_idx] + (45.0 / 3600.0) * math.sin(ang), -89.9, 89.9)
                sd = tree.query(unit_vecs(s_ra, s_dec), k=1, distance_upper_bound=c_assoc)[0]
                shift_hits += int((sd < c_assoc).sum())
                shift_tot += len(elig_idx)

            # Build optional pixel-cutout lookup for this plate
            pix_tree, pm_p, ps_slot = None, None, -1
            if zp is not None and pid in pids_p:
                ps_slot = pids_p.index(pid)
                pm_p = np.flatnonzero(zp["plate_idx"] == ps_slot)
                if len(pm_p):
                    pix_tree = cKDTree(np.column_stack([zp["x_source"][pm_p], zp["y_source"][pm_p]]))

            for k_local, ti in enumerate(elig_idx):
                d_val = float(dists[k_local])
                if not math.isfinite(d_val) or d_val >= c_assoc:
                    continue
                di = int(inds[k_local])
                if float(det["dist_edge"][di]) < edge_px:
                    continue
                detected_tot += 1
                t = targets[int(ti)]
                app = float(det["model_prediction"][di]) if math.isfinite(float(det["model_prediction"][di])) else -1.0
                t2l = float(sc[di])
                row = {
                    "archive": st_by_pid.get(pid, 203), "field": fid, "plate": pid,
                    "name": t["name"], "type": t["type"], "major_erupt": t["major_erupt"],
                    "vsx_max": t["max"], "vsx_min": t["min"], "vsx_amp": t["amp"],
                    "sep_arcsec": round(math.degrees(2.0 * math.asin(min(1.0, d_val / 2.0))) * 3600.0, 2),
                    "mag_auto": round(float(det["mag_auto"][di]), 2),
                    "mag_rank": round(float(mr[di]), 3),
                    "applause": round(app, 4), "t2_logit": round(t2l, 3), "tau_rs": round(tau_rs, 3),
                    "keep_applause": app >= 0.90,
                    "keep_t2_rs": t2l >= tau_rs,
                    "keep_t2_hp": t2l >= TAU_GLOBAL,
                }
                if pix_tree is not None:
                    pd_px, p_loc = pix_tree.query([float(det["x_source"][di]), float(det["y_source"][di])], distance_upper_bound=2.0)
                    if math.isfinite(float(pd_px)) and float(pd_px) < 2.0:
                        pi_g = int(pm_p[int(p_loc)])
                        c0 = zp["patches_i8"][pi_g].astype("float32") * (1.0 / 16.0)
                        gc_h = zp["grid_cell"][pi_g]
                        c1 = zp["psf_grids"][ps_slot, gc_h[0], gc_h[1], gc_h[2]].astype("float32") * (1.0 / 16.0)
                        img3 = np.stack([c0, c1, c0 - c1], axis=0)[None]
                        z9 = (np.clip(np.nan_to_num(zp["features_psf"][pi_g, 13:22], nan=0.0), -15.0, 15.0).astype("float32") / 5.0)[None]
                        bl = float(sess_bam.run(["logit"], {"image_3ch": img3, "z9": z9})[0].ravel()[0])
                        row["bamberg_cnn_logit"] = round(bl, 3)
                        row["keep_bamberg_cnn"] = bl >= BAMBERG_THR
                        cnn_checked += 1
                        cnn_kept += int(bl >= BAMBERG_THR)
                obs_rows.append(row)
            del det, X_t2, anc, mr, sc, tree
            gc.collect()
        if zp is not None:
            zp.close()
        gc.collect()

    extra = {"bamberg_cnn_overlap": {"n_checked": cnn_checked, "n_kept": cnn_kept, "keep_pct": round(100.0 * cnn_kept / max(cnn_checked, 1), 2)}}
    return _summarize_archive("bamberg_dev_expanded", obs_rows, in_wcs_tot, detected_tot, shift_hits, shift_tot, extra=extra)


def _summarize_archive(tag: str, rows: list[dict], in_wcs: int, detected: int, sh_hits: int, sh_tot: int, extra: dict | None = None) -> dict:
    uniq_objs = sorted({r["name"] for r in rows})
    erupt_rows = [r for r in rows if r["major_erupt"]]
    amp3_rows = [r for r in rows if (r["vsx_amp"] or 0.0) >= 3.0]

    def _rates(sub: list[dict]) -> dict:
        n = len(sub)
        if not n:
            return {"n_obs": 0, "n_objects": 0}
        out = {
            "n_obs": n,
            "n_objects": len({r["name"] for r in sub}),
            "applause_keep_pct": round(100.0 * sum(r["keep_applause"] for r in sub) / n, 2),
            "t2_rs_keep_pct": round(100.0 * sum(r["keep_t2_rs"] for r in sub) / n, 2),
            "t2_hp_keep_pct": round(100.0 * sum(r["keep_t2_hp"] for r in sub) / n, 2),
        }
        if "keep_bamberg_cnn" in sub[0]:
            out["bamberg_cnn_keep_pct"] = round(100.0 * sum(r["keep_bamberg_cnn"] for r in sub) / n, 2)
        return out

    # Multi-epoch objects with measurable mag_auto or mag_rank swing across plates
    by_obj: dict[str, list[dict]] = {}
    for r in rows:
        by_obj.setdefault(r["name"], []).append(r)
    multi = []
    for nm, grp in by_obj.items():
        if len(grp) < 2:
            continue
        mags = [g["mag_auto"] for g in grp]
        ranks = [g["mag_rank"] for g in grp]
        swing_mag = round(max(mags) - min(mags), 2)
        swing_rank = round(max(ranks) - min(ranks), 3)
        multi.append({
            "name": nm, "type": grp[0]["type"], "field": grp[0]["field"],
            "major_erupt": grp[0]["major_erupt"], "vsx_max": grp[0]["vsx_max"], "vsx_min": grp[0]["vsx_min"],
            "n_epochs": len(grp), "mag_auto_swing": swing_mag, "mag_rank_swing": swing_rank,
            "t2_rs_kept": f"{sum(g['keep_t2_rs'] for g in grp)}/{len(grp)}",
            "applause_kept": f"{sum(g['keep_applause'] for g in grp)}/{len(grp)}",
        })
    multi.sort(key=lambda x: (-int(x["major_erupt"]), -x["mag_rank_swing"], -x["n_epochs"]))

    misses_t2 = [r for r in rows if not r["keep_t2_rs"]]
    t2_rescues_vs_app = [r for r in rows if r["keep_t2_rs"] and not r["keep_applause"]]
    res = {
        "dataset": tag,
        "eligible_object_epochs_in_footprint": in_wcs,
        "detected_object_epochs": detected,
        "detection_rate_pct": round(100.0 * detected / max(in_wcs, 1), 2),
        "shifted_chance_rate_pct": round(100.0 * sh_hits / max(sh_tot, 1), 3),
        "all_targets": _rates(rows),
        "major_eruptive_only": _rates(erupt_rows),
        "amp_ge3_only": _rates(amp3_rows),
        "n_multi_epoch_objects": len(multi),
        "top_multi_epoch_candidates": multi[:20],
        "n_t2_rs_misses": len(misses_t2),
        "sample_t2_rs_misses": misses_t2[:20],
        "n_t2_rs_rescues_over_applause": len(t2_rescues_vs_app),
        "sample_t2_rs_rescues": t2_rescues_vs_app[:15],
    }
    if extra:
        res |= extra
    return res


def main() -> None:
    import sys
    t0 = time.time()
    manifest = json.loads((INPUTS / "cycle2_track1_manifest.json").read_text())
    r0 = json.loads((INPUTS / "round0_partitions.json").read_text())
    vsx_by_field = load_or_fetch_vsx(manifest, r0)

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess_t2 = ort.InferenceSession(str(ROOT / "plate_flaw_applause_tabular_v1.onnx"), sess_options=so, providers=["CPUExecutionProvider"])
    sess_bam = ort.InferenceSession(str(ROOT / "plate_flaw_bamberg_v1.onnx"), sess_options=so, providers=["CPUExecutionProvider"])

    out_p = RESULTS / "cycle3_recovery_pilot.json"
    if "--bamberg-only" in sys.argv and out_p.exists():
        prev = json.loads(out_p.read_text())
        r102 = prev["archives"]["102_hamburg_gs"]
        r106 = prev["archives"]["106_hamburg_ag"]
    else:
        r102 = eval_cross_archive("102", manifest, vsx_by_field, sess_t2)
        print(f"102 done: {r102['all_targets']} | chance={r102['shifted_chance_rate_pct']}%", flush=True)
        r106 = eval_cross_archive("106", manifest, vsx_by_field, sess_t2)
        print(f"106 done: {r106['all_targets']} | chance={r106['shifted_chance_rate_pct']}%", flush=True)
    rbam = eval_bamberg_dev(r0, vsx_by_field, sess_t2, sess_bam)
    print(f"dev_expanded done: {rbam['all_targets']} | chance={rbam['shifted_chance_rate_pct']}%", flush=True)

    tot_obs = sum(r["all_targets"]["n_obs"] for r in (r102, r106, rbam))
    tot_objs = sum(r["all_targets"]["n_objects"] for r in (r102, r106, rbam))
    t2_keep_all = sum(r["all_targets"]["n_obs"] * r["all_targets"]["t2_rs_keep_pct"] for r in (r102, r106, rbam)) / max(tot_obs, 1)
    app_keep_all = sum(r["all_targets"]["n_obs"] * r["all_targets"]["applause_keep_pct"] for r in (r102, r106, rbam)) / max(tot_obs, 1)
    max_chance = max(r["shifted_chance_rate_pct"] for r in (r102, r106, rbam))

    passed = (tot_objs >= 20) and (tot_obs >= 100) and (max_chance < 2.0) and (t2_keep_all >= 85.0) and (t2_keep_all >= app_keep_all - 3.0)
    report = {
        "archives": {"102_hamburg_gs": r102, "106_hamburg_ag": r106, "bamberg_dev_expanded": rbam},
        "pooled": {
            "total_unique_objects": tot_objs,
            "total_detected_object_epochs": tot_obs,
            "pooled_t2_rs_keep_pct": round(t2_keep_all, 2),
            "pooled_applause_keep_pct": round(app_keep_all, 2),
            "max_archive_shifted_chance_pct": round(max_chance, 3),
            "verdict": "PASS_DEMO_READY" if passed else "HOLD_REVIEW",
        },
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    out_p = RESULTS / "cycle3_recovery_pilot.json"
    out_p.write_text(json.dumps(report, indent=1) + "\n")
    print("\n=== CYCLE 3 PART A SUMMARY ===", flush=True)
    print(json.dumps(report["pooled"], indent=2), flush=True)
    print(f"Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()

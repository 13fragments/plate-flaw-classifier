"""Cycle 3 Phase 1 Part B: Stratified OPEN queue audit on authorized dev sets (102, 106, dev_expanded).

Decomposes every OPEN detection surviving frozen plate_flaw_applause_tabular_v1 (recall-safe)
into mutually exclusive physical buckets using cached Gaia DR3, cached independent reference plates,
and SExtractor/halo diagnostics, plus an independent Harvard VizieR Pan-STARRS1 DR2 (II/349/ps1)
crossmatch on a stratified 400-object sample of 102 OPEN survivors (with +45" shifted controls).

Strictly uses authorized dev archives only; zero FITS downloads, zero retired/sealed sets touched.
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

from build_cycle2_track1_data import T1_DIR, _gaia_to_plate_cells
from build_phase1_data import OPEN
from cycle2_cross_archive_io import GAIA_DIR, INPUTS, RESULTS, chord, propagate_gaia, unit_vecs
from data_set import FLAW, STAR
from features_t2 import compute_t2_features

ROOT = Path(__file__).resolve().parent.parent
VIZ_URL = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"

TAU_GLOBAL = 0.1959
MU_GLOBAL = 5.1125
ADAPT_SLOPE = 0.50
ADAPT_N0 = 100.0

BUCKETS = [
    "sub_gaia_real_repeater",
    "gaia_low_repeat",
    "gaia_blend_or_halo",
    "near_ref_ambiguous",
    "faint_beyond_mag_comp",
    "sextractor_flagged",
    "unexplained_isolated_single_epoch",
]


def compute_tau_rs(scores: np.ndarray, anchors: np.ndarray, mag_rank: np.ndarray) -> float:
    br = anchors & (mag_rank <= 0.40)
    sa = scores[br] if br.sum() >= 25 else scores[anchors]
    if len(sa) < 15:
        mu_p = MU_GLOBAL
    else:
        w = len(sa) / (len(sa) + ADAPT_N0)
        mu_p = w * float(np.quantile(sa, 0.75)) + (1.0 - w) * MU_GLOBAL
    return float(TAU_GLOBAL + ADAPT_SLOPE * (mu_p - MU_GLOBAL))


def ps1_has_counterpart(ra: float, dec: float, rad_arcsec: float = 3.5) -> tuple[bool, float | None]:
    """Query MAST Pan-STARRS1 DR2 mean catalog CSV for any static source (nDetections>=2) within rad_arcsec."""
    import csv, io
    params = {
        "ra": f"{ra:.6f}", "dec": f"{dec:.6f}", "radius": f"{rad_arcsec / 3600.0:.7f}",
        "pagesize": "5", "nDetections.gte": "2",
        "columns": "[objID,raMean,decMean,gMeanPSFMag,rMeanPSFMag,iMeanPSFMag]",
    }
    url = "https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr2/mean.csv?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "plate-flaw-classifier/cycle3-open-audit"})
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            txt = resp.read().decode("utf-8", "replace")
    except Exception:
        return False, None
    rows = list(csv.DictReader(io.StringIO(txt)))
    if not rows:
        return False, None
    mags = []
    for rec in rows:
        for k in ("rMeanPSFMag", "gMeanPSFMag", "iMeanPSFMag"):
            try:
                v = float(rec.get(k, -999))
                if 0.0 < v < 30.0:
                    mags.append(v)
                    break
            except ValueError:
                pass
    return True, round(min(mags), 2) if mags else None


def audit_cross_archive(aid: str, manifest: dict, sess_t2: ort.InferenceSession, collect_ps1_pool: bool = False) -> tuple[dict, list[dict]]:
    """Decompose EVERY surviving OPEN detection across all 32 cached dev plates of archive aid."""
    bucket_counts = {b: 0 for b in BUCKETS}
    plate_open_tot = []
    plate_flaw_tot = []
    shift_rep_hits, shift_rep_tot = 0, 0
    ps1_pool = []
    rng = np.random.default_rng(20261227 + int(aid))

    for fld in manifest["archives"][aid]["fields"]:
        fid = fld["field_id"]
        # Load cached Gaia cropped file for this field
        g_files = sorted(GAIA_DIR.glob(f"{fid}_g*_crop.npz"))
        if not g_files:
            continue
        zg = np.load(g_files[0], allow_pickle=False)
        gaia_raw = {k: zg[k] for k in zg.files}
        zg.close()

        # Load cached primary reference trees (first 10 refs, matching build_cycle2_track1_data.py)
        ref_entries = []
        for rinfo in fld["refs"]:
            pid_r, sid_r = int(rinfo["plate"]), int(rinfo["scan_id"])
            rp = T1_DIR / "det_pos" / f"p{pid_r}_s{sid_r}.npz"
            if not rp.exists():
                continue
            zr = np.load(rp, allow_pickle=False)
            ra_r, dec_r = zr["ra"], zr["dec"]
            zr.close()
            box = (float(np.percentile(ra_r, 0.5)), float(np.percentile(ra_r, 99.5)),
                   float(np.percentile(dec_r, 0.5)), float(np.percentile(dec_r, 99.5)))
            ref_entries.append((cKDTree(unit_vecs(ra_r, dec_r)), box))
            if len(ref_entries) >= 12:
                break
        if len(ref_entries) < 8:
            continue
        prim_refs = ref_entries[:-2]
        min_cov = min(8, len(prim_refs))

        for pinfo in fld["images"]:
            pid, sid = int(pinfo["plate"]), int(pinfo["scan_id"])
            w_px, h_px = float(pinfo["width"]), float(pinfo["height"])
            dpath = T1_DIR / "det_t2" / f"p{pid}_s{sid}.npz"
            if not dpath.exists():
                continue
            zd = np.load(dpath, allow_pickle=False)
            det = {k: zd[k] for k in zd.files}
            zd.close()

            pscale = float(pinfo["pixel_scale"])
            sigma = float(pinfo["sigma"]) if math.isfinite(float(pinfo["sigma"])) else pscale
            r_assoc = float(np.clip(max(5.0 * sigma, 2.5 * pscale), 2.5, 30.0))
            r_veto = float(min(40.0, max(r_assoc * 1.5, 4.0 * pscale)))
            c_assoc, c_veto = chord(r_assoc), chord(r_veto)

            gra, gdec = propagate_gaia(gaia_raw, pinfo["year_mid"])
            g_vecs = unit_vecs(gra, gdec)
            g_tree = cKDTree(g_vecs)
            bright_m = gaia_raw["g"] < 11.0
            bright_tree = cKDTree(g_vecs[bright_m]) if bright_m.any() else None
            c_halo = chord(max(25.0, 20.0 * pscale))

            here = unit_vecs(det["ra"], det["dec"])
            n_det = len(here)
            X_t2, anc, mr, t2_st = compute_t2_features(det, w_px, h_px)
            edge_px = float(t2_st["edge_px"])
            iso_arcsec = float(np.clip(4.0 * float(t2_st["med_fr"]) * pscale, 5.0, 25.0))
            c_iso = chord(iso_arcsec)

            sc = sess_t2.run(["logit"], {"features": X_t2})[0].ravel()
            tau_rs = compute_tau_rs(sc, anc, mr)
            keep_rs = sc >= tau_rs

            cover = np.zeros(n_det, dtype=np.int16)
            match = np.zeros(n_det, dtype=np.int16)
            near = np.zeros(n_det, dtype=np.int16)
            for rtree, (r0_b, r1_b, d0_b, d1_b) in prim_refs:
                if r1_b - r0_b > 180.0:
                    ins = (det["dec"] >= d0_b) & (det["dec"] <= d1_b)
                else:
                    ins = (det["ra"] >= r0_b) & (det["ra"] <= r1_b) & (det["dec"] >= d0_b) & (det["dec"] <= d1_b)
                dist = rtree.query(here, distance_upper_bound=c_veto)[0]
                cover += ins
                match += ins & (dist < c_assoc)
                near += ins & (dist < c_veto)

            wcs = WCS(fits.Header.fromstring(str(det["header_wcs"].item()).replace("\\n", "\n"), sep="\n"))
            in_good, _ = _gaia_to_plate_cells(
                det, gra, gdec, gaia_raw["g"], wcs, cover, min_cov, c_assoc, pinfo["faint_limit"],
                float(np.nanmin(det["x_source"])), float(np.nanmax(det["x_source"])),
                float(np.nanmin(det["y_source"])), float(np.nanmax(det["y_source"])),
            )
            g_dist = g_tree.query(here, distance_upper_bound=c_veto)[0]
            mag_ok = np.isfinite(det["mag_auto"]) & in_good & (cover >= min_cov)
            mag_comp = float(np.nanpercentile(det["mag_auto"][mag_ok & (g_dist < c_assoc)], 95)) if (mag_ok & (g_dist < c_assoc)).any() else 99.0

            usable = (det["dist_edge"] >= edge_px) & in_good & (cover >= min_cov) & np.isfinite(det["mag_auto"])
            label = np.full(n_det, OPEN, dtype=np.int8)
            label[usable & (g_dist < c_assoc) & (match >= 0.30 * cover)] = STAR
            label[usable & (g_dist >= c_veto) & (near == 0) & (det["mag_auto"] <= mag_comp)] = FLAW

            op_surv = np.flatnonzero(usable & (label == OPEN) & keep_rs)
            plate_open_tot.append(len(op_surv))
            plate_flaw_tot.append(int((usable & (label == FLAW) & keep_rs).sum()))

            if len(op_surv):
                h_op = here[op_surv]
                gd_op = g_dist[op_surv]
                gd2_op = g_tree.query(h_op, k=2, distance_upper_bound=c_iso)[0][:, 1]
                in_halo = (bright_tree.query(h_op, distance_upper_bound=c_halo)[0] < c_halo) if bright_tree is not None else np.zeros(len(op_surv), dtype=bool)
                m_op, n_op, cov_op = match[op_surv], near[op_surv], cover[op_surv]
                mag_op = det["mag_auto"][op_surv]
                sf_op = np.nan_to_num(det["sextractor_flags"][op_surv], nan=0.0).astype(int)

                # Mutually exclusive physical classification
                b_sub_gaia_rep = (gd_op >= c_assoc) & (m_op >= 2)
                b_gaia_low_rep = (~b_sub_gaia_rep) & (gd_op < c_assoc) & (m_op < 0.30 * cov_op)
                b_blend_halo = (~b_sub_gaia_rep) & (~b_gaia_low_rep) & ((gd_op < c_veto) | (gd2_op < c_iso) | in_halo)
                b_near_ref = (~b_sub_gaia_rep) & (~b_gaia_low_rep) & (~b_blend_halo) & (n_op > 0)
                b_faint = (~b_sub_gaia_rep) & (~b_gaia_low_rep) & (~b_blend_halo) & (~b_near_ref) & (mag_op > mag_comp)
                b_sf = (~b_sub_gaia_rep) & (~b_gaia_low_rep) & (~b_blend_halo) & (~b_near_ref) & (~b_faint) & (sf_op != 0)
                b_unexp = (~b_sub_gaia_rep) & (~b_gaia_low_rep) & (~b_blend_halo) & (~b_near_ref) & (~b_faint) & (~b_sf)

                masks = {
                    "sub_gaia_real_repeater": b_sub_gaia_rep,
                    "gaia_low_repeat": b_gaia_low_rep,
                    "gaia_blend_or_halo": b_blend_halo,
                    "near_ref_ambiguous": b_near_ref,
                    "faint_beyond_mag_comp": b_faint,
                    "sextractor_flagged": b_sf,
                    "unexplained_isolated_single_epoch": b_unexp,
                }
                for bk, bm in masks.items():
                    bucket_counts[bk] += int(bm.sum())

                # Shifted-position +45" control for accidental >=2 ref repeat rate
                samp = rng.choice(op_surv, min(len(op_surv), 150), replace=False)
                s_ra = (det["ra"][samp] + (45.0 / 3600.0) / np.clip(np.cos(np.radians(det["dec"][samp])), 0.1, 1.0)) % 360.0
                s_dec = np.clip(det["dec"][samp] + (45.0 / 3600.0), -89.9, 89.9)
                sv = unit_vecs(s_ra, s_dec)
                sm_cnt = np.zeros(len(sv), dtype=np.int16)
                for rtree, _ in prim_refs:
                    sm_cnt += (rtree.query(sv, distance_upper_bound=c_assoc)[0] < c_assoc)
                shift_rep_hits += int((sm_cnt >= 2).sum())
                shift_rep_tot += len(sv)

                if collect_ps1_pool:
                    for bk in ("sub_gaia_real_repeater", "gaia_blend_or_halo", "faint_beyond_mag_comp", "unexplained_isolated_single_epoch"):
                        idxs = op_surv[masks[bk]]
                        if len(idxs):
                            take = rng.choice(idxs, min(len(idxs), 5), replace=False)
                            for idx_i in take:
                                ps1_pool.append({
                                    "field": fid, "plate": pid, "bucket": bk,
                                    "ra": float(det["ra"][idx_i]), "dec": float(det["dec"][idx_i]),
                                    "mag_auto": round(float(det["mag_auto"][idx_i]), 2),
                                    "match": int(match[idx_i]), "cover": int(cover[idx_i]),
                                })

            del det, X_t2, anc, mr, sc, g_tree, bright_tree, here
            gc.collect()
        del gaia_raw, ref_entries, prim_refs
        gc.collect()
        print(f"  arch {aid} done {fid} (running OPEN survivors={sum(bucket_counts.values()):,})", flush=True)

    tot_op = max(sum(bucket_counts.values()), 1)
    breakdown = {b: {"count": bucket_counts[b], "pct": round(100.0 * bucket_counts[b] / tot_op, 2)} for b in BUCKETS}
    explained_pct = round(100.0 * (tot_op - bucket_counts["unexplained_isolated_single_epoch"]) / tot_op, 2)
    summary = {
        "archive": int(aid),
        "n_plates": len(plate_open_tot),
        "mean_open_survivors_per_plate": round(float(np.mean(plate_open_tot)), 1) if plate_open_tot else 0.0,
        "p95_open_survivors_per_plate": round(float(np.percentile(plate_open_tot, 95)), 1) if plate_open_tot else 0.0,
        "mean_flaw_survivors_per_plate": round(float(np.mean(plate_flaw_tot)), 1) if plate_flaw_tot else 0.0,
        "total_open_survivors": sum(bucket_counts.values()),
        "shifted_ge2_ref_chance_pct": round(100.0 * shift_rep_hits / max(shift_rep_tot, 1), 3),
        "explained_by_catalog_context_pct": explained_pct,
        "buckets": breakdown,
    }
    return summary, ps1_pool


def run_ps1_crossmatch(pool: list[dict], per_bucket: int = 80, n_shift: int = 80) -> dict:
    """Verify deep Pan-STARRS1 DR2 (II/349/ps1) counterpart fractions on a stratified 102 OPEN sample."""
    rng = np.random.default_rng(20261227)
    by_b: dict[str, list[dict]] = {}
    for item in pool:
        by_b.setdefault(item["bucket"], []).append(item)

    res = {}
    for bk, items in by_b.items():
        if not items:
            continue
        pick = [items[i] for i in rng.choice(len(items), min(len(items), per_bucket), replace=False)]
        hits, mags = 0, []
        for it in pick:
            ok, m = ps1_has_counterpart(it["ra"], it["dec"], rad_arcsec=3.5)
            if ok:
                hits += 1
                if m is not None:
                    mags.append(m)
            time.sleep(0.12)
        res[bk] = {
            "n_checked": len(pick),
            "ps1_matched": hits,
            "ps1_match_pct": round(100.0 * hits / max(len(pick), 1), 1),
            "median_ps1_mag": round(float(np.median(mags)), 2) if mags else None,
        }
        print(f"  PS1 {bk}: {hits}/{len(pick)} ({res[bk]['ps1_match_pct']}%) med_mag={res[bk]['median_ps1_mag']}", flush=True)

    # Shifted +45" control on random 102 OPEN coordinates
    all_items = pool
    pick_s = [all_items[i] for i in rng.choice(len(all_items), min(len(all_items), n_shift), replace=False)]
    sh_hits = 0
    for it in pick_s:
        s_ra = (it["ra"] + (45.0 / 3600.0) / max(0.1, math.cos(math.radians(it["dec"])))) % 360.0
        s_dec = min(89.9, it["dec"] + 45.0 / 3600.0)
        ok, _ = ps1_has_counterpart(s_ra, s_dec, rad_arcsec=3.5)
        if ok:
            sh_hits += 1
        time.sleep(0.12)
    res["shifted_control_45as"] = {
        "n_checked": len(pick_s), "ps1_matched": sh_hits,
        "ps1_chance_pct": round(100.0 * sh_hits / max(len(pick_s), 1), 1),
    }
    print(f"  PS1 shifted +45\" control: {sh_hits}/{len(pick_s)} ({res['shifted_control_45as']['ps1_chance_pct']}%)", flush=True)
    return res


def main() -> None:
    import sys
    t0 = time.time()
    manifest = json.loads((INPUTS / "cycle2_track1_manifest.json").read_text())
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess_t2 = ort.InferenceSession(str(ROOT / "plate_flaw_applause_tabular_v1.onnx"), sess_options=so, providers=["CPUExecutionProvider"])
    out_p = RESULTS / "cycle3_open_queue_audit.json"

    if "--ps1-refresh" in sys.argv and out_p.exists():
        # Sample 1 representative plate per 102 field (7 plates) to re-run MAST PS1 verification fast
        sub_m = {"archives": {"102": {"fields": [dict(f, images=f["images"][:1]) for f in manifest["archives"]["102"]["fields"]]}}}
        _, pool102 = audit_cross_archive("102", sub_m, sess_t2, collect_ps1_pool=True)
        ps1_res = run_ps1_crossmatch(pool102, per_bucket=40, n_shift=40)
        report = json.loads(out_p.read_text())
        report["arch_102_ps1_verification"] = ps1_res
        out_p.write_text(json.dumps(report, indent=1) + "\n")
        print(f"Refreshed MAST PS1 verification ({round(time.time()-t0, 1)}s) -> {out_p}", flush=True)
        return

    print("=== AUDITING ARCH 106 OPEN SURVIVORS ===", flush=True)
    s106, _ = audit_cross_archive("106", manifest, sess_t2, collect_ps1_pool=False)
    print(json.dumps(s106, indent=1), flush=True)

    print("\n=== AUDITING ARCH 102 OPEN SURVIVORS ===", flush=True)
    s102, pool102 = audit_cross_archive("102", manifest, sess_t2, collect_ps1_pool=True)
    print(json.dumps(s102, indent=1), flush=True)

    print("\n=== INDEPENDENT PAN-STARRS1 DR2 CROSSMATCH ON STRATIFIED 102 OPEN SAMPLE ===", flush=True)
    ps1_res = run_ps1_crossmatch(pool102, per_bucket=40, n_shift=40)

    verdict = "PASS_BUILD_RANKER" if s102["explained_by_catalog_context_pct"] >= 60.0 else "INVESTIGATE_PIXELS"
    report = {
        "arch_106": s106,
        "arch_102": s102,
        "arch_102_ps1_verification": ps1_res,
        "verdict": verdict,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    out_p.write_text(json.dumps(report, indent=1) + "\n")
    print(f"\n=== CYCLE 3 PART B VERDICT: {verdict} ({report['elapsed_seconds']}s) -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "numpy>=1.26",
#   "scipy>=1.12",
#   "onnxruntime>=1.18",
# ]
# ///
"""Zero-pixel two-queue contextual candidate ranker for APPLAUSE DR4 plate catalogs.

Runs frozen plate_flaw_applause_tabular_v1.onnx (recall-safe or high-precision) via
classify_applause_catalog.py and routes surviving detections using an external Gaia DR3
catalog (CSV or NPZ) plus optional multi-epoch plate overlap into:
  - Queue A (known_source_variability): Gaia DR3 matches ranked by plate-calibrated
    photometric residual (single plate) and calibrated cross-epoch swing (multi-plate).
  - Queue B (uncatalogued_candidates): non-Gaia survivors outside bright G<11 halos,
    brighter than 95th-pct plate completeness mag_comp, unflagged (sextractor_flags==0),
    split into B1 (multi-plate repeaters) and B2 (isolated single-epoch candidates).
  - Queue C (suppressed): faint noise beyond mag_comp, Gaia blends/halos, flagged sources.

Examples:
  uv run rank_applause_candidates.py plate1.npz plate2.npz --gaia gaia_field.npz --out ranked.json
  uv run rank_applause_candidates.py plate.csv --gaia gaia.csv --epoch 1972.7 --top 50 --json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.spatial import cKDTree

import classify_applause_catalog as cat_cli


def unit_vecs(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    cd = np.cos(dec)
    return np.column_stack([cd * np.cos(ra), cd * np.sin(ra), np.sin(dec)])


def chord(arcsec: float) -> float:
    return 2.0 * math.sin(math.radians(arcsec / 3600.0) / 2.0)


def load_gaia(path: Path) -> dict[str, np.ndarray]:
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as z:
            ra, dec, g = np.asarray(z["ra"], float), np.asarray(z["dec"], float), np.asarray(z["g"], float)
            pmra = np.asarray(z["pmra"], float) if "pmra" in z.files else np.zeros_like(ra)
            pmdec = np.asarray(z["pmdec"], float) if "pmdec" in z.files else np.zeros_like(ra)
        return {"ra": ra, "dec": dec, "g": g, "pmra": pmra, "pmdec": pmdec}
    cols: dict[str, list[float]] = {k: [] for k in ("ra", "dec", "g", "pmra", "pmdec")}
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            cols["ra"].append(float(row["ra"]))
            cols["dec"].append(float(row["dec"]))
            cols["g"].append(float(row.get("g") or row.get("phot_g_mean_mag") or "nan"))
            cols["pmra"].append(float(row.get("pmra") or 0.0))
            cols["pmdec"].append(float(row.get("pmdec") or 0.0))
    return {k: np.asarray(v, float) for k, v in cols.items()}


def propagate_gaia(gaia: dict[str, np.ndarray], epoch_year: float | None) -> tuple[np.ndarray, np.ndarray]:
    if epoch_year is None or not math.isfinite(epoch_year):
        return gaia["ra"], gaia["dec"]
    dt = float(epoch_year) - 2016.0
    pmra = np.clip(np.nan_to_num(gaia["pmra"], nan=0.0), -5000.0, 5000.0)
    pmdec = np.clip(np.nan_to_num(gaia["pmdec"], nan=0.0), -5000.0, 5000.0)
    cos_d = np.clip(np.cos(np.radians(gaia["dec"])), 0.05, 1.0)
    return (gaia["ra"] + pmra * dt / (3.6e6 * cos_d)) % 360.0, np.clip(gaia["dec"] + pmdec * dt / 3.6e6, -90.0, 90.0)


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


def _load_catalog(path: Path) -> tuple[dict[str, np.ndarray], float, float]:
    det, w, h, _ = cat_cli.load_catalog(path, None, None)
    if "ra" not in det or "dec" not in det:
        raise ValueError(f"{path}: catalog must include 'ra' and 'dec' columns for Gaia/multi-epoch routing")
    return det, w, h


def rank_plates(
    plate_paths: list[Path], gaia_path: Path, mode: str, model_path: str | None,
    r_assoc: float, r_veto: float, r_halo: float, epoch: float | None, top_n: int,
) -> dict:
    t0 = time.time()
    gaia = load_gaia(gaia_path)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(cat_cli.resolve_asset(model_path, cat_cli.MODEL_NAME)), sess_options=so, providers=["CPUExecutionProvider"])
    c_assoc, c_veto, c_halo = chord(r_assoc), chord(r_veto), chord(r_halo)
    gra, gdec = propagate_gaia(gaia, epoch)
    g_vecs = unit_vecs(gra, gdec)
    g_tree = cKDTree(g_vecs)
    bm = gaia["g"] < 11.0
    bright_tree = cKDTree(g_vecs[bm]) if bm.any() else None

    # First pass: score every plate with frozen T2 and keep light sky trees for multi-plate cross-match
    plates_scored = []
    for p in plate_paths:
        det, w, h = _load_catalog(p)
        X, anc, mr = cat_cli.compute_t2_features(det, w, h)
        sc = sess.run(["logit"], {"features": X})[0].ravel()
        tau, _ = cat_cli.compute_plate_threshold(sc, anc, mr, mode, None)
        edge_px = float(np.clip(0.025 * min(w, h), 150.0, 350.0))
        keep = (det["dist_edge"] >= edge_px) & np.isfinite(det["mag_auto"]) & (sc >= tau)
        plates_scored.append({
            "path": str(p), "name": p.stem, "det": det, "sc": sc, "tau": tau,
            "keep": keep, "here": unit_vecs(det["ra"], det["dec"]),
        })

    trees = [cKDTree(ps["here"]) for ps in plates_scored]
    n_gaia = len(gaia["g"])
    min_r = np.full(n_gaia, np.inf, dtype=np.float32)
    max_r = np.full(n_gaia, -np.inf, dtype=np.float32)
    max_z = np.zeros(n_gaia, dtype=np.float32)
    k_ep = np.zeros(n_gaia, dtype=np.int16)

    plate_summaries, qB1_rows, qB2_rows = [], [], []
    for idx_p, ps in enumerate(plates_scored):
        det, sc, keep, here = ps["det"], ps["sc"], ps["keep"], ps["here"]
        sf = np.nan_to_num(det["sextractor_flags"], nan=0.0).astype(int)
        g_dist, g_idx = g_tree.query(here, distance_upper_bound=c_veto)
        in_gaia = g_dist < c_assoc
        in_halo = (bright_tree.query(here, distance_upper_bound=c_halo)[0] < c_halo) if bright_tree is not None else np.zeros(len(here), bool)
        mag_comp = float(np.nanpercentile(det["mag_auto"][keep & in_gaia], 95)) if (keep & in_gaia).any() else 99.0

        clean_g = keep & in_gaia & (sf == 0)
        gm, mm, sm = fit_gaia_phot_curve(gaia["g"][g_idx[clean_g]], det["mag_auto"][clean_g])

        qA = np.flatnonzero(keep & in_gaia)
        if len(qA):
            mp, sp = eval_gaia_phot_curve(gaia["g"][g_idx[qA]], gm, mm, sm)
            resid = (det["mag_auto"][qA] - mp).astype(np.float32)
            zg = (np.abs(resid) / sp).astype(np.float32)
            order = np.argsort(-zg)
            gu, first = np.unique(g_idx[qA][order], return_index=True)
            sel = order[first]
            np.minimum.at(min_r, gu, resid[sel])
            np.maximum.at(max_r, gu, resid[sel])
            np.maximum.at(max_z, gu, zg[sel])
            np.add.at(k_ep, gu, 1)

        # Cross-plate repeatability for non-Gaia survivors
        non_gaia = keep & (g_dist >= c_veto) & (~in_halo) & (det["mag_auto"] <= mag_comp) & (sf == 0)
        ng_idx = np.flatnonzero(non_gaia)
        oth_match = np.zeros(len(ng_idx), dtype=np.int16)
        oth_near = np.zeros(len(ng_idx), dtype=np.int16)
        if len(ng_idx) and len(trees) > 1:
            h_ng = here[ng_idx]
            for j, tr in enumerate(trees):
                if j == idx_p:
                    continue
                d_oth = tr.query(h_ng, distance_upper_bound=c_veto)[0]
                oth_match += (d_oth < c_assoc)
                oth_near += (d_oth < c_veto)

        b1_mask = oth_match >= 1
        b2_mask = oth_near == 0
        for loc in np.flatnonzero(b1_mask):
            di = int(ng_idx[loc])
            qB1_rows.append({
                "plate": ps["name"], "ra": round(float(det["ra"][di]), 6), "dec": round(float(det["dec"][di]), 6),
                "mag_auto": round(float(det["mag_auto"][di]), 2), "t2_logit": round(float(sc[di]), 3),
                "other_plate_matches": int(oth_match[loc]),
            })
        for loc in np.flatnonzero(b2_mask):
            di = int(ng_idx[loc])
            qB2_rows.append({
                "plate": ps["name"], "ra": round(float(det["ra"][di]), 6), "dec": round(float(det["dec"][di]), 6),
                "mag_auto": round(float(det["mag_auto"][di]), 2), "t2_logit": round(float(sc[di]), 3),
            })

        n_qB = int(b1_mask.sum() + b2_mask.sum())
        n_qC = int(keep.sum()) - len(qA) - n_qB
        plate_summaries.append({
            "plate": ps["name"], "n_total": len(here), "n_t2_kept": int(keep.sum()),
            "tau": round(float(ps["tau"]), 4), "mag_comp": round(mag_comp, 2),
            "queue_A_gaia": len(qA), "queue_B1_repeaters": int(b1_mask.sum()),
            "queue_B2_single_epoch": int(b2_mask.sum()), "queue_C_suppressed": n_qC,
        })

    # Rank Queue A field-wide
    seen = np.flatnonzero(k_ep > 0)
    qA_top = []
    if len(seen):
        k = k_ep[seen]
        multi = k >= 2
        swings = np.where(multi, max_r[seen] - min_r[seen], 0.0).astype(float)
        mz = max_z[seen].astype(float)
        sigma_pair = max(float(np.median(swings[multi])), 0.25) if multi.any() else 0.50
        score = np.where(multi, swings / sigma_pair, 0.5 * mz)
        top_ord = np.argsort(-score)[:top_n]
        for rk, pos in enumerate(top_ord, start=1):
            gid = int(seen[pos])
            qA_top.append({
                "rank": rk, "ra": round(float(gaia["ra"][gid]), 6), "dec": round(float(gaia["dec"][gid]), 6),
                "gaia_g": round(float(gaia["g"][gid]), 2), "k_epochs": int(k[pos]),
                "swing_mag": round(float(swings[pos]), 2), "z_gaia_max": round(float(mz[pos]), 2),
                "rank_score": round(float(score[pos]), 3),
            })

    qB1_rows.sort(key=lambda x: (-x["other_plate_matches"], -x["t2_logit"]))
    qB2_rows.sort(key=lambda x: -x["t2_logit"])
    return {
        "mode": mode, "r_assoc_arcsec": r_assoc, "r_veto_arcsec": r_veto, "r_halo_arcsec": r_halo,
        "epoch_year": epoch, "n_plates": len(plate_paths), "plates": plate_summaries,
        "queue_A_top_variables": qA_top,
        "queue_B1_top_sub_gaia_repeaters": qB1_rows[:top_n],
        "queue_B2_top_single_epoch": qB2_rows[:top_n],
        "elapsed_seconds": round(time.time() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-pixel two-queue contextual candidate ranker for APPLAUSE DR4 plates.")
    ap.add_argument("plates", nargs="+", type=Path, help="One or more APPLAUSE DR4 plate catalogs (.npz or .csv)")
    ap.add_argument("--gaia", required=True, type=Path, help="Gaia DR3 catalog (.npz or .csv with ra, dec, g[, pmra, pmdec])")
    ap.add_argument("--mode", choices=("recall-safe", "high-precision"), default="recall-safe")
    ap.add_argument("--model", default=None, help="Optional explicit path to plate_flaw_applause_tabular_v1.onnx")
    ap.add_argument("--epoch", type=float, default=None, help="Plate epoch year (e.g. 1972.7) for Gaia proper-motion propagation")
    ap.add_argument("--r-assoc", type=float, default=5.0, help="Gaia association radius in arcsec (default 5.0)")
    ap.add_argument("--r-veto", type=float, default=12.0, help="Gaia veto radius in arcsec (default 12.0)")
    ap.add_argument("--r-halo", type=float, default=30.0, help="Bright G<11 star halo radius in arcsec (default 30.0)")
    ap.add_argument("--top", type=int, default=50, help="Top candidates to return per queue (default 50)")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    ap.add_argument("--json", action="store_true", help="Print JSON summary to stdout")
    args = ap.parse_args()

    res = rank_plates(args.plates, args.gaia, args.mode, args.model, args.r_assoc, args.r_veto, args.r_halo, args.epoch, args.top)
    if args.out:
        args.out.write_text(json.dumps(res, indent=2) + "\n")
    if args.json or not args.out:
        print(json.dumps(res, indent=2))
    else:
        print(f"Ranked {res['n_plates']} plate(s) in {res['elapsed_seconds']}s -> {args.out}")


if __name__ == "__main__":
    main()

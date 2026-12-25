"""Tautenburg 401 5-strip physical-plate catalog ingestion and overlap deduplication."""

from __future__ import annotations

import json
import time

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.spatial import cKDTree

from build_cycle2_track1_data import _fetch_cols_paged
from build_phase1_data import tap_query_ok
from cycle2_cross_archive_io import C2_DIR, chord, unit_vecs
from features_t2 import T2_SOURCE_COLS, compute_t2_features
from preprocessing import compute_local_psf_features

CONF_DIR = C2_DIR / "confirm_301_401"
DET_CONF_DIR = CONF_DIR / "det"
FIELD_CONF_DIR = CONF_DIR / "fields"


def deduplicate_plate_strips(
    ra: np.ndarray, dec: np.ndarray, scan_ids: np.ndarray, dist_edge: np.ndarray, radius_arcsec: float = 2.0
) -> np.ndarray:
    """Deduplicate detections in strip-overlap regions of one physical glass plate.

    For any pair of detections from DIFFERENT scan_ids within radius_arcsec, keeps the single
    detection with larger dist_edge (farther from strip seam). Strictly deterministic & label-free.
    """
    n = len(ra)
    if n == 0 or len(np.unique(scan_ids)) <= 1:
        return np.ones(n, dtype=bool)
    vecs = unit_vecs(ra, dec)
    tree = cKDTree(vecs)
    pairs = tree.query_pairs(r=chord(radius_arcsec), output_type="ndarray")
    keep = np.ones(n, dtype=bool)
    if len(pairs) == 0:
        return keep
    diff_strip = scan_ids[pairs[:, 0]] != scan_ids[pairs[:, 1]]
    pairs = pairs[diff_strip]
    if len(pairs) == 0:
        return keep
    a, b = pairs[:, 0], pairs[:, 1]
    drop_a = (dist_edge[a] < dist_edge[b]) | ((dist_edge[a] == dist_edge[b]) & (a > b))
    keep[np.where(drop_a, a, b)] = False
    return keep


def inside_boxes(ra: np.ndarray, dec: np.ndarray, boxes: list[list[float]]) -> np.ndarray:
    inside = np.zeros(len(ra), dtype=bool)
    for r0, r1, d0, d1 in boxes:
        if r1 - r0 > 180.0:
            inside |= (dec >= d0) & (dec <= d1)
        else:
            inside |= (ra >= r0) & (ra <= r1) & (dec >= d0) & (dec <= d1)
    return inside


def fetch_401_physical_plate(pinfo: dict, full_t2: bool) -> dict | None:
    """Fetch and deduplicate all solved strips of a 401 physical glass plate (cached on /mnt/data)."""
    pid = int(pinfo["plate"])
    DET_CONF_DIR.mkdir(parents=True, exist_ok=True)
    tag = "full" if full_t2 else "pos"
    cpath = DET_CONF_DIR / f"p{pid}_{tag}.npz"
    if cpath.exists():
        z = np.load(cpath, allow_pickle=False)
        out = {k: z[k] for k in z.files if k not in ("boxes_json", "wcs_json")}
        out["strip_boxes"] = json.loads(str(z["boxes_json"].item()))
        if "wcs_json" in z.files:
            out["strip_wcs"] = json.loads(str(z["wcs_json"].item()))
        return out

    cols = T2_SOURCE_COLS if full_t2 else ["source_id", "x_source", "y_source", "dist_edge"]
    strip_wh = {int(s["scan_id"]): (float(s["width"]), float(s["height"])) for s in pinfo["strips"]}

    sol = None
    for retry in range(4):
        try:
            sol = tap_query_ok(
                "SELECT s.scan_id, s.header_wcs, s.scamp_sigma_mean, s.pixel_scale, p.process_id "
                "FROM applause_dr4.solution AS s "
                "JOIN applause_dr4.process AS p ON s.plate_id = p.plate_id AND s.scan_id = p.scan_id "
                f"WHERE s.plate_id={pid} AND s.solution_num=1"
            )
            time.sleep(5.0)
            break
        except ConnectionError:
            if retry < 3:
                w_s = (180, 300, 600)[retry]
                print(f"    APPLAUSE slots busy on 401 p{pid}; waiting {w_s}s politely...", flush=True)
                time.sleep(w_s)
                continue
            raise
    if not sol:
        return None
    best_by_scan = {}
    for r in sol:
        if "TPV" not in r[1]:
            continue
        sid, proc = int(r[0]), int(r[4])
        if sid not in best_by_scan or proc > best_by_scan[sid][4]:
            best_by_scan[sid] = (sid, r[1], float(r[2]) if r[2] else np.nan, float(r[3]) if r[3] else 0.514, proc)
    if not best_by_scan:
        return None

    strip_chunks = []
    strip_boxes = []
    strip_wcs = {}
    t2_feat_sec_sum = 0.0
    for sid, (scan_int, header, sigma, pscale, run) in sorted(best_by_scan.items()):
        first = 4 * 10 ** 13 + run * 10 ** 7
        rows = None
        for retry in range(4):
            try:
                rows = _fetch_cols_paged(["plate_id", "scan_id"] + cols, first + 1, first + 9999999)
                time.sleep(5.0)
                break
            except ConnectionError:
                if retry < 3:
                    w_s = (180, 300, 600)[retry]
                    print(f"    APPLAUSE slots busy on 401 p{pid}/s{scan_int}; waiting {w_s}s...", flush=True)
                    time.sleep(w_s)
                    continue
                raise
        if not rows or len(rows) < 200:
            continue
        if int(rows[0][0]) != pid or int(rows[0][1]) != scan_int:
            print(f"    OWNERSHIP MISMATCH 401 p{pid}/s{scan_int}: got {rows[0][:2]}", flush=True)
            continue
        rows = [r[2:] for r in rows]
        table = np.array([[float(v) if v not in ("", None) else np.nan for v in r[1:]] for r in rows], dtype="float64")
        wcs = WCS(fits.Header.fromstring(header.replace("\\n", "\n"), sep="\n"))
        ra, dec = wcs.all_pix2world(table[:, 0], table[:, 1], 1)
        strip_boxes.append([
            float(np.percentile(ra, 0.5)), float(np.percentile(ra, 99.5)),
            float(np.percentile(dec, 0.5)), float(np.percentile(dec, 99.5)),
        ])
        strip_wcs[str(scan_int)] = header
        sc = {"ra": ra, "dec": dec, "scan_id": np.full(len(ra), scan_int, dtype="int64")}
        if full_t2:
            d_s = {name: (table[:, i].astype("float64") if name in ("x_source", "y_source") else table[:, i].astype("float32")) for i, name in enumerate(cols[1:])}
            w_s, h_s = strip_wh.get(scan_int, (float(np.nanmax(d_s["x_source"]) + 32.0), float(np.nanmax(d_s["y_source"]) + 32.0)))
            tf0 = time.perf_counter()
            X_t2, anc, mr, st = compute_t2_features(d_s, w_s, h_s)
            t2_feat_sec_sum += time.perf_counter() - tf0
            _, X_t0 = compute_local_psf_features(d_s, np.arange(len(ra), dtype=int))
            sc |= {
                "x_source": d_s["x_source"], "y_source": d_s["y_source"],
                "dist_edge": d_s["dist_edge"], "mag_auto": d_s["mag_auto"],
                "applause": np.nan_to_num(d_s["model_prediction"], nan=-1.0).astype("float32"),
                "X_t2": X_t2, "X_t0": X_t0, "anc_mask": anc, "mag_rank": mr,
                "med_fr": float(st["med_fr"]), "edge_px": float(st["edge_px"]),
            }
        else:
            sc["dist_edge"] = np.nan_to_num(table[:, 2], nan=0.0).astype("float32")
        strip_chunks.append(sc)

    if not strip_chunks:
        return None

    ra_all = np.concatenate([c["ra"] for c in strip_chunks])
    dec_all = np.concatenate([c["dec"] for c in strip_chunks])
    sid_all = np.concatenate([c["scan_id"] for c in strip_chunks])
    de_all = np.concatenate([c["dist_edge"] for c in strip_chunks])
    keep = deduplicate_plate_strips(ra_all, dec_all, sid_all, de_all, radius_arcsec=2.0)

    out = {"ra": ra_all[keep], "dec": dec_all[keep], "scan_id": sid_all[keep], "dist_edge": de_all[keep], "strip_boxes": strip_boxes}
    if full_t2:
        for k in ("x_source", "y_source", "mag_auto", "applause", "X_t2", "X_t0", "anc_mask", "mag_rank"):
            out[k] = np.concatenate([c[k] for c in strip_chunks])[keep]
        out["med_fr"] = float(np.median([c["med_fr"] for c in strip_chunks]))
        out["edge_px"] = float(np.median([c["edge_px"] for c in strip_chunks]))
        out["n_strips_loaded"] = len(strip_chunks)
        out["n_pre_dedup"] = int(len(ra_all))
        out["n_post_dedup"] = int(keep.sum())
        out["t2_feat_sec"] = round(t2_feat_sec_sum, 3)
        out["strip_wcs"] = strip_wcs

    save_d = {k: (np.array(v) if not isinstance(v, np.ndarray) else v) for k, v in out.items() if k not in ("strip_boxes", "strip_wcs")}
    save_d["boxes_json"] = np.array(json.dumps(strip_boxes))
    if "strip_wcs" in out:
        save_d["wcs_json"] = np.array(json.dumps(strip_wcs))
    np.savez_compressed(cpath, **save_d)
    return out

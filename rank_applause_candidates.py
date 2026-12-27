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

Shared canonical implementation used both by the standalone PEP 723 CLI and by
spike/eval_cycle3_contextual_ranker.py so evaluated routing and shipped CLI match identically.

Routes surviving frozen plate_flaw_applause_tabular_v1.onnx detections using per-plate
epoch-propagated Gaia DR3, plate completeness mag_comp (95th percentile of >=20 matched Gaia
stars), SExtractor flags, and independent physical plates (deduplicated by plate_id) into:
  - Queue A (known_source_variability): Gaia DR3 matches ranked per plate by calibrated
    residual (A_single) and across plates by calibrated peak-to-peak swing / sigma_pair (A_multi),
    where sigma_pair is the median peak-to-peak swing across k>=2 stars (floored at 0.25 mag).
  - Queue B (uncatalogued_candidates): non-Gaia survivors outside bright G<11 halos, brighter
    than valid mag_comp, unflagged (sextractor_flags==0), split into B1 (>=2 independent plate
    matches) and B2 (isolated single-epoch, near==0 on >=1 independent plate). Single-plate
    invocations with zero comparison plates emit B_unverified_single_plate instead of B2.
  - Queue C (suppressed): faint detections beyond mag_comp, Gaia blends/halos, ambiguous
    near-reference detections (ref_match==1 or ref_near>=1 with ref_match<2), flagged non-Gaia.

Examples:
  uv run rank_applause_candidates.py p1.npz p2.npz --gaia gaia.npz --epochs 1971.7,1972.7 --out ranked.json
  uv run rank_applause_candidates.py plate.csv --gaia gaia.csv --epoch 1972.7 --top 50 --json
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import time
import urllib.request
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.spatial import cKDTree

REPO_ID = "13fragments/plate-flaw-applause-tabular"
HF_BASE = f"https://huggingface.co/{REPO_ID}/resolve/main"
CACHE_DIR = Path.home() / ".cache" / "13fragments-plate-flaw-applause-tabular"
MIN_MAG_COMP_STARS = 20
SIGMA_MAG_FLOOR = 0.15
SIGMA_PAIR_FLOOR = 0.25


def _load_cat_cli():
    """Import sibling classify_applause_catalog.py, or cache it from HF for standalone uv runs."""
    target = Path(__file__).resolve().parent / "classify_applause_catalog.py"
    if not target.exists():
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        target = CACHE_DIR / "classify_applause_catalog.py"
        if not target.exists():
            req = urllib.request.Request(f"{HF_BASE}/classify_applause_catalog.py", headers={"User-Agent": "plate-flaw-applause-ranker-cli/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                tmp = target.with_suffix(".py.tmp"); tmp.write_bytes(resp.read()); tmp.replace(target)
    spec = importlib.util.spec_from_file_location("classify_applause_catalog", target)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def unit_vecs(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    cd = np.cos(dec)
    return np.column_stack([cd * np.cos(ra), cd * np.sin(ra), np.sin(dec)])


def chord(arcsec: float) -> float:
    return 2.0 * math.sin(math.radians(arcsec / 3600.0) / 2.0)


def validate_radii(r_assoc: float, r_veto: float, r_halo: float) -> None:
    if not (r_assoc > 0.0 and r_veto > r_assoc and r_halo > 0.0):
        raise ValueError(f"Invalid radii: require 0 < r_assoc < r_veto and r_halo > 0 (got {r_assoc}, {r_veto}, {r_halo})")


def ranks_desc(scores: np.ndarray) -> np.ndarray:
    safe = np.where(np.isfinite(scores), scores, -np.inf)
    order = np.argsort(-safe, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.int32)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.int32)
    return ranks


def load_gaia(path: Path) -> dict[str, np.ndarray]:
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as z:
            ra, dec, g = np.asarray(z["ra"], float), np.asarray(z["dec"], float), np.asarray(z["g"], float)
            pmra = np.asarray(z["pmra"], float) if "pmra" in z.files else np.full_like(ra, np.nan)
            pmdec = np.asarray(z["pmdec"], float) if "pmdec" in z.files else np.full_like(ra, np.nan)
            out: dict[str, np.ndarray] = {"ra": ra, "dec": dec, "g": g, "pmra": pmra, "pmdec": pmdec}
            if "source_id" in z.files:
                out["source_id"] = np.asarray(z["source_id"])
            return out
    cols: dict[str, list] = {k: [] for k in ("ra", "dec", "g", "pmra", "pmdec")}
    sids: list[str] = []
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        has_sid = reader.fieldnames is not None and "source_id" in reader.fieldnames
        for row in reader:
            cols["ra"].append(float(row["ra"])); cols["dec"].append(float(row["dec"]))
            g_raw = row.get("g") or row.get("phot_g_mean_mag") or ""
            cols["g"].append(float(g_raw) if g_raw not in ("", "nan", "NaN") else math.nan)
            for pk in ("pmra", "pmdec"):
                v = row.get(pk) or ""
                cols[pk].append(float(v) if v not in ("", "nan", "NaN") else math.nan)
            if has_sid:
                sids.append(row["source_id"])
    out = {k: np.asarray(v, float) for k, v in cols.items()}
    if has_sid:
        out["source_id"] = np.asarray(sids)
    return out


def propagate_gaia(gaia: dict[str, np.ndarray], epoch_year: float | None) -> tuple[np.ndarray, np.ndarray, int]:
    """Propagate Gaia DR3 (J2016.0) using Gaia's pmra = dRA/dt * cos(dec), clipping |pm|<=5000 mas/yr and cos(dec)>=0.05."""
    miss = int((~np.isfinite(gaia["pmra"]) | ~np.isfinite(gaia["pmdec"])).sum())
    if epoch_year is None or not math.isfinite(epoch_year):
        return gaia["ra"], gaia["dec"], miss
    dt = float(epoch_year) - 2016.0
    pmra = np.clip(np.nan_to_num(gaia["pmra"], nan=0.0), -5000.0, 5000.0)
    pmdec = np.clip(np.nan_to_num(gaia["pmdec"], nan=0.0), -5000.0, 5000.0)
    cos_d = np.clip(np.cos(np.radians(gaia["dec"])), 0.05, 1.0)
    return (gaia["ra"] + pmra * dt / (3.6e6 * cos_d)) % 360.0, np.clip(gaia["dec"] + pmdec * dt / 3.6e6, -90.0, 90.0), miss


def fit_gaia_phot_curve(g_vals: np.ndarray, m_vals: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit adaptive 4-12 quantile-bin piecewise-median mag_pred(G) and MAD sigma_mag(G) >= 0.15."""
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
            gm.append(mg); mm.append(mmed); sm.append(max(mad, SIGMA_MAG_FLOOR))
    if len(gm) < 2:
        off = float(np.median(m - g))
        return np.array([5.0, 20.0]), np.array([5.0 + off, 20.0 + off]), np.array([0.35, 0.35])
    return np.asarray(gm, float), np.asarray(mm, float), np.asarray(sm, float)


def eval_gaia_phot_curve(g_q: np.ndarray, gm: np.ndarray, mm: np.ndarray, sm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    g_arr = np.asarray(g_q, float)
    ok = np.isfinite(g_arr)
    pred, sig = np.full(len(g_arr), np.nan), np.full(len(g_arr), np.nan)
    if not ok.any():
        return pred, sig
    gv = g_arr[ok]
    pv, sv = np.interp(gv, gm, mm), np.interp(gv, gm, sm)
    sl_lo = float(np.clip((mm[1] - mm[0]) / max(gm[1] - gm[0], 1e-3), 0.3, 1.5))
    sl_hi = float(np.clip((mm[-1] - mm[-2]) / max(gm[-1] - gm[-2], 1e-3), 0.3, 1.5))
    lo_m, hi_m = gv < gm[0], gv > gm[-1]
    pv[lo_m], pv[hi_m] = mm[0] + sl_lo * (gv[lo_m] - gm[0]), mm[-1] + sl_hi * (gv[hi_m] - gm[-1])
    pred[ok], sig[ok] = pv, np.maximum(sv, SIGMA_MAG_FLOOR)
    return pred, sig


def route_plate_detections(
    mag_auto: np.ndarray, scores: np.ndarray, keep_mask: np.ndarray,
    sextractor_flags: np.ndarray | None, g_dist: np.ndarray, g_idx: np.ndarray, g_mag: np.ndarray,
    in_halo: np.ndarray, c_assoc: float, c_veto: float,
    ref_match: np.ndarray, ref_near: np.ndarray, ref_cover: np.ndarray | int,
    allow_missing_flags: bool = False,
) -> dict:
    """Canonical deterministic zero-pixel three-way plate router shared by CLI and evaluator."""
    n_det = len(mag_auto)
    if sextractor_flags is None:
        if not allow_missing_flags:
            raise ValueError("sextractor_flags is required for routing (pass --allow-missing-flags to override).")
        flags_avail, sf = False, np.zeros(n_det, dtype=np.int32)
    else:
        flags_avail, sf = True, np.where(np.isfinite(sextractor_flags), sextractor_flags, -1).astype(np.int32)

    n_gaia = len(g_mag)
    safe_gid = np.minimum(g_idx, max(n_gaia - 1, 0))
    has_g = np.isfinite(g_mag[safe_gid]) if n_gaia > 0 else np.zeros(n_det, bool)
    in_gaia = (g_dist < c_assoc) & (g_idx < n_gaia) & has_g
    qA_mask = keep_mask & in_gaia
    n_unique_gaia = int(np.unique(g_idx[qA_mask]).size) if qA_mask.any() else 0
    mag_comp_valid = n_unique_gaia >= MIN_MAG_COMP_STARS
    mag_comp = float(np.nanpercentile(mag_auto[qA_mask], 95)) if mag_comp_valid else None

    clean_g = qA_mask & (sf == 0) if flags_avail else qA_mask
    gm, mm, sm = fit_gaia_phot_curve(g_mag[g_idx[clean_g]], mag_auto[clean_g]) if clean_g.any() else fit_gaia_phot_curve(np.zeros(0), np.zeros(0))

    qA_idx = np.flatnonzero(qA_mask)
    pos_in_qA = np.full(n_det, -1, dtype=np.int32)
    if len(qA_idx):
        pos_in_qA[qA_idx] = np.arange(len(qA_idx), dtype=np.int32)
        mp, sp = eval_gaia_phot_curve(g_mag[g_idx[qA_idx]], gm, mm, sm)
        resid = (mag_auto[qA_idx] - mp).astype(np.float32)
        z_gaia = (np.abs(resid) / sp).astype(np.float32)
        rk_z, rk_sc = ranks_desc(z_gaia), ranks_desc(scores[qA_idx])
    else:
        resid, z_gaia = np.zeros(0, np.float32), np.zeros(0, np.float32)
        rk_z, rk_sc = np.zeros(0, np.int32), np.zeros(0, np.int32)

    cov = np.full(n_det, int(ref_cover), dtype=np.int16) if np.ndim(ref_cover) == 0 else np.asarray(ref_cover, dtype=np.int16)
    ng_clean = (
        keep_mask & (g_dist >= c_veto) & (~in_halo) & (mag_auto <= mag_comp) & (sf == 0)
        if (mag_comp_valid and mag_comp is not None) else np.zeros(n_det, bool)
    )
    qB1_mask = ng_clean & (cov >= 2) & (ref_match >= 2)
    qB2_mask = ng_clean & (cov >= 1) & (ref_near == 0)
    qB_unv_mask = ng_clean & (cov == 0)
    qC_mask = keep_mask & (~qA_mask) & (~qB1_mask) & (~qB2_mask) & (~qB_unv_mask)
    return {
        "qA_mask": qA_mask, "qB1_mask": qB1_mask, "qB2_mask": qB2_mask,
        "qB_unverified_mask": qB_unv_mask, "qC_mask": qC_mask,
        "qA_idx": qA_idx, "qB1_idx": np.flatnonzero(qB1_mask),
        "qB2_idx": np.flatnonzero(qB2_mask), "qB_unverified_idx": np.flatnonzero(qB_unv_mask),
        "qC_idx": np.flatnonzero(qC_mask),
        "mag_comp": mag_comp, "mag_comp_valid": mag_comp_valid, "n_unique_gaia_qA": n_unique_gaia,
        "flags_available": flags_avail,
        "resid": resid, "z_gaia": z_gaia, "rank_a_single": rk_z, "rank_score": rk_sc,
        "pos_in_qA": pos_in_qA, "g_dist_qA": g_dist[qA_idx].astype(np.float32), "sf_qA": sf[qA_idx],
    }


class FieldAccum:
    """Compact flat-array multi-epoch Gaia accumulator; resolves same-plate ties by nearest g_dist."""

    def __init__(self, n_gaia: int) -> None:
        self.min_r = np.full(n_gaia, np.inf, dtype=np.float32)
        self.max_r = np.full(n_gaia, -np.inf, dtype=np.float32)
        self.max_z = np.zeros(n_gaia, dtype=np.float32)
        self.max_sc = np.full(n_gaia, -99.0, dtype=np.float32)
        self.k_ep = np.zeros(n_gaia, dtype=np.int16)
        self.n_flagged_ep = np.zeros(n_gaia, dtype=np.int16)
        self.seen_plates: set[str] = set()

    def add(self, gids: np.ndarray, g_dist: np.ndarray, resid: np.ndarray, z_gaia: np.ndarray, score: np.ndarray, sf: np.ndarray, plate_key: str | None = None):
        if plate_key is not None:
            if plate_key in self.seen_plates:
                return np.zeros(0, np.int64), np.zeros(0, np.float32), np.zeros(0, np.float32), np.zeros(0, np.int32)
            self.seen_plates.add(plate_key)
        ok = np.isfinite(resid) & np.isfinite(z_gaia)
        if not ok.any():
            return np.zeros(0, np.int64), np.zeros(0, np.float32), np.zeros(0, np.float32), np.zeros(0, np.int32)
        gids, g_dist = gids[ok], g_dist[ok]
        r32, z32, s32, sf_ok = resid[ok].astype(np.float32, copy=False), z_gaia[ok].astype(np.float32, copy=False), score[ok].astype(np.float32, copy=False), sf[ok]
        order = np.argsort(g_dist, kind="mergesort")
        g_u, first = np.unique(gids[order], return_index=True)
        idx = order[first]
        np.minimum.at(self.min_r, g_u, r32[idx]); np.maximum.at(self.max_r, g_u, r32[idx])
        np.maximum.at(self.max_z, g_u, z32[idx]); np.maximum.at(self.max_sc, g_u, s32[idx])
        np.add.at(self.k_ep, g_u, 1)
        np.add.at(self.n_flagged_ep, g_u, (sf_ok[idx] != 0).astype(np.int16))
        return g_u, r32[idx], z32[idx], sf_ok[idx]

    def compute_field_ranks(self) -> dict:
        seen = np.flatnonzero(self.k_ep > 0)
        if not len(seen):
            return {"seen": seen, "n_stars": 0, "sigma_pair": 0.50}
        k = self.k_ep[seen]; multi = k >= 2
        swings = np.where(multi, self.max_r[seen] - self.min_r[seen], 0.0).astype(float)
        mz, msc = self.max_z[seen].astype(float), self.max_sc[seen].astype(float)
        valid_sw = swings[multi & np.isfinite(swings)]
        sigma_pair = max(float(np.median(valid_sw)), SIGMA_PAIR_FLOOR) if len(valid_sw) else 0.50
        sc_multi = np.where(multi, swings / sigma_pair, 0.5 * mz)
        return {
            "seen": seen, "n_stars": len(seen), "k": k, "multi": multi, "swings": swings, "mz": mz, "msc": msc,
            "sigma_pair": sigma_pair, "sc_multi": sc_multi, "r_multi": ranks_desc(sc_multi),
            "r_single": ranks_desc(mz), "r_score": ranks_desc(msc), "n_flagged": self.n_flagged_ep[seen],
        }


def _load_cli_catalog(cat_cli, path: Path) -> tuple[dict[str, np.ndarray], float, float, dict]:
    det, w, h, meta = cat_cli.load_catalog(path, None, None)
    if "ra" not in det or "dec" not in det:
        raise ValueError(f"{path}: catalog must include 'ra' and 'dec' columns")
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as z:
            for k in ("year_mid", "epoch", "epoch_year"):
                if k in z.files and z[k].ndim == 0:
                    meta[k] = float(z[k].item())
    return det, w, h, meta


def _load_ref_positions(path: Path) -> list[tuple[np.ndarray, np.ndarray, str]]:
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as z:
            pid = str(int(z["plate_id"].item())) if "plate_id" in z.files else path.stem.split("_")[0]
            return [(np.asarray(z["ra"], float), np.asarray(z["dec"], float), pid)]
    groups: dict[str, tuple[list[float], list[float]]] = {}
    default_pid = path.stem.split("_")[0]
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            pid = str(row.get("plate_id", "")).strip() or default_pid
            ra_l, dec_l = groups.setdefault(pid, ([], []))
            ra_l.append(float(row["ra"])); dec_l.append(float(row["dec"]))
    return [(np.asarray(rl, float), np.asarray(dl, float), pid) for pid, (rl, dl) in groups.items()]


def _box_from_coords(ra: np.ndarray, dec: np.ndarray) -> tuple[float, float, float, float, bool]:
    r0, r1 = float(np.percentile(ra, 0.5)), float(np.percentile(ra, 99.5))
    d0, d1 = float(np.percentile(dec, 0.5)), float(np.percentile(dec, 99.5))
    if r1 - r0 > 180.0:
        rs = (ra + 180.0) % 360.0
        return float(np.percentile(rs, 0.5)), float(np.percentile(rs, 99.5)), d0, d1, True
    return r0, r1, d0, d1, False


def _inside_box(ra: np.ndarray, dec: np.ndarray, box: tuple[float, float, float, float, bool]) -> np.ndarray:
    r0, r1, d0, d1, wrapped = box
    r = ((ra + 180.0) % 360.0) if wrapped else ra
    return (r >= r0) & (r <= r1) & (dec >= d0) & (dec <= d1)


def _resolve_epochs(plate_paths: list[Path], metas: list[dict], epoch_arg: float | None, epochs_arg: str | None) -> tuple[list[float | None], list[str]]:
    warnings: list[str] = []
    if epochs_arg:
        parsed = [float(x.strip()) for x in epochs_arg.split(",") if x.strip()]
        if len(parsed) != len(plate_paths):
            raise ValueError(f"--epochs count ({len(parsed)}) must match number of plates ({len(plate_paths)})")
        return parsed, warnings
    out = [None if (m.get("year_mid") or m.get("epoch") or m.get("epoch_year") or epoch_arg) is None
           else float(m.get("year_mid") or m.get("epoch") or m.get("epoch_year") or epoch_arg) for m in metas]
    if epoch_arg is not None and len(plate_paths) > 1 and all(m.get("year_mid") is None for m in metas):
        warnings.append(f"Shared --epoch {epoch_arg} applied to all {len(plate_paths)} plates; pass --epochs for distinct epochs.")
    if any(ep is None for ep in out):
        warnings.append("Missing plate epoch on one or more plates; Gaia DR3 J2016.0 positions were not proper-motion propagated there.")
    return out, warnings


def rank_plates(
    plate_paths: list[Path], gaia_path: Path, mode: str, model_path: str | None,
    r_assoc: float, r_veto: float, r_halo: float,
    epoch: float | None = None, epochs: str | None = None,
    ref_paths: list[Path] | None = None, top_n: int = 50, allow_missing_flags: bool = False,
    per_plate_radii: list[tuple[float, float, float]] | None = None,
    per_plate_dims: list[tuple[float, float]] | None = None,
) -> dict:
    validate_radii(r_assoc, r_veto, r_halo)
    if per_plate_radii is not None:
        if len(per_plate_radii) != len(plate_paths):
            raise ValueError("per_plate_radii length must match plate_paths")
        for ra_i, rv_i, rh_i in per_plate_radii:
            validate_radii(ra_i, rv_i, rh_i)
    t0 = time.time()
    cat_cli = _load_cat_cli()
    gaia = load_gaia(gaia_path)
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(cat_cli.resolve_asset(model_path, cat_cli.MODEL_NAME)), sess_options=so, providers=["CPUExecutionProvider"])

    plates_scored, metas = [], []
    for idx_p, p in enumerate(plate_paths):
        det, w, h, meta = _load_cli_catalog(cat_cli, p)
        if per_plate_dims is not None:
            w, h = float(per_plate_dims[idx_p][0]), float(per_plate_dims[idx_p][1])
        metas.append(meta)
        X, anc, mr = cat_cli.compute_t2_features(det, w, h)
        sc = sess.run(["logit"], {"features": X})[0].ravel()
        tau, _ = cat_cli.compute_plate_threshold(sc, anc, mr, mode, None)
        edge_px = float(np.clip(0.025 * min(w, h), 150.0, 350.0))
        keep = (det["dist_edge"] >= edge_px) & np.isfinite(det["mag_auto"]) & (sc >= tau)
        pid_key = str(meta["plate_id"]) if "plate_id" in meta else p.stem.split("_")[0]
        ra_i, rv_i, rh_i = per_plate_radii[idx_p] if per_plate_radii is not None else (r_assoc, r_veto, r_halo)
        plates_scored.append({"name": p.stem, "plate_key": pid_key, "det": det, "sc": sc, "tau": tau, "keep": keep, "here": unit_vecs(det["ra"], det["dec"]), "radii": (ra_i, rv_i, rh_i)})

    plate_epochs, warnings = _resolve_epochs(plate_paths, metas, epoch, epochs)
    acc = FieldAccum(len(gaia["g"]))
    bm = np.isfinite(gaia["g"]) & (gaia["g"] < 11.0)

    ext_refs: list[tuple[str, cKDTree, tuple[float, float, float, float, bool]]] = []
    if ref_paths:
        seen_r: set[str] = set()
        for rp in ref_paths:
            for rra, rdec, rkey in _load_ref_positions(rp):
                if rkey in seen_r or not len(rra):
                    continue
                seen_r.add(rkey)
                ext_refs.append((rkey, cKDTree(unit_vecs(rra, rdec)), _box_from_coords(rra, rdec)))
    input_trees: list[tuple[str, cKDTree, tuple[float, float, float, float, bool]]] = []
    seen_i: set[str] = set()
    for ps in plates_scored:
        if ps["plate_key"] not in seen_i:
            seen_i.add(ps["plate_key"])
            input_trees.append((ps["plate_key"], cKDTree(ps["here"]), _box_from_coords(ps["det"]["ra"], ps["det"]["dec"])))

    plate_summaries, qB1_rows, qB2_rows, qB_unv_rows, plate_qA_hist = [], [], [], [], []
    n_missing_pm = 0
    for ps, ep_yr in zip(plates_scored, plate_epochs):
        det, sc, keep, here = ps["det"], ps["sc"], ps["keep"], ps["here"]
        c_assoc, c_veto, c_halo = chord(ps["radii"][0]), chord(ps["radii"][1]), chord(ps["radii"][2])
        gra, gdec, n_missing_pm = propagate_gaia(gaia, ep_yr)
        g_vecs = unit_vecs(gra, gdec)
        g_dist, g_idx = cKDTree(g_vecs).query(here, distance_upper_bound=c_veto)
        in_halo = (cKDTree(g_vecs[bm]).query(here, distance_upper_bound=c_halo)[0] < c_halo) if bm.any() else np.zeros(len(here), bool)

        ref_cover = np.zeros(len(here), np.int16)
        ref_match = np.zeros(len(here), np.int16)
        ref_near = np.zeros(len(here), np.int16)
        ref_pool = ext_refs if ext_refs else input_trees
        n_indep = sum(1 for rk, _, _ in ref_pool if rk != ps["plate_key"])
        for rk, rtr, rbox in ref_pool:
            if rk == ps["plate_key"]:
                continue
            ins = _inside_box(det["ra"], det["dec"], rbox)
            d_o = rtr.query(here, distance_upper_bound=c_veto)[0]
            ref_cover += ins; ref_match += ins & (d_o < c_assoc); ref_near += ins & (d_o < c_veto)

        rt = route_plate_detections(det["mag_auto"], sc, keep, det.get("sextractor_flags"), g_dist, g_idx, gaia["g"], in_halo, c_assoc, c_veto, ref_match, ref_near, ref_cover, allow_missing_flags=allow_missing_flags)
        dup_plate = ps["plate_key"] in acc.seen_plates
        if dup_plate:
            warnings.append(f"Duplicate physical plate_id '{ps['plate_key']}' ({ps['name']}) skipped in multi-epoch accumulation.")
        g_u, r_u, z_u, sf_u = acc.add(g_idx[rt["qA_idx"]], rt["g_dist_qA"], rt["resid"], rt["z_gaia"], sc[rt["qA_idx"]], rt["sf_qA"], plate_key=ps["plate_key"])
        if len(g_u):
            plate_qA_hist.append((ps["name"], ep_yr, {int(g_u[i]): (float(r_u[i]), float(z_u[i]), int(sf_u[i])) for i in range(len(g_u))}))

        qA_s = []
        for loc in np.argsort(rt["rank_a_single"])[:top_n]:
            di = int(rt["qA_idx"][loc]); gid = int(g_idx[di])
            row_s = {"rank": int(rt["rank_a_single"][loc]), "gaia_idx": gid, "ra": round(float(det["ra"][di]), 6), "dec": round(float(det["dec"][di]), 6), "gaia_g": round(float(gaia["g"][gid]), 2), "mag_auto": round(float(det["mag_auto"][di]), 2), "resid_mag": round(float(rt["resid"][loc]), 3), "z_gaia": round(float(rt["z_gaia"][loc]), 2), "sextractor_flags": int(rt["sf_qA"][loc])}
            if "source_id" in gaia:
                row_s["gaia_source_id"] = str(gaia["source_id"][gid])
            qA_s.append(row_s)

        for key_idx, target_list, with_m in (("qB1_idx", qB1_rows, True), ("qB2_idx", qB2_rows, False), ("qB_unverified_idx", qB_unv_rows, False)):
            for di in rt[key_idx]:
                item = {"plate": ps["name"], "ra": round(float(det["ra"][di]), 6), "dec": round(float(det["dec"][di]), 6), "mag_auto": round(float(det["mag_auto"][di]), 2), "t2_logit": round(float(sc[di]), 3)}
                if with_m:
                    item["independent_plate_matches"] = int(ref_match[di])
                target_list.append(item)

        plate_summaries.append({
            "plate": ps["name"], "plate_key": ps["plate_key"], "epoch_year": ep_yr, "n_total": len(here),
            "n_t2_kept": int(keep.sum()), "tau": round(float(ps["tau"]), 6),
            "mag_comp": None if rt["mag_comp"] is None else round(rt["mag_comp"], 4),
            "mag_comp_valid": rt["mag_comp_valid"], "flags_available": rt["flags_available"],
            "n_independent_refs": n_indep, "isolation_verified": bool(n_indep >= 1 and len(rt["qB_unverified_idx"]) == 0),
            "queue_A_gaia": len(rt["qA_idx"]), "queue_B1_repeaters": len(rt["qB1_idx"]),
            "queue_B2_single_epoch": len(rt["qB2_idx"]), "queue_B_unverified_single_plate": len(rt["qB_unverified_idx"]),
            "queue_C_suppressed": len(rt["qC_idx"]), "queue_A_single_plate_top": qA_s,
        })

    fr = acc.compute_field_ranks()
    qA_top = []
    if fr["n_stars"] > 0:
        for pos in np.argsort(fr["r_multi"])[:top_n]:
            gid = int(fr["seen"][pos])
            contrib = [{"plate": pn, "epoch": py, "resid_mag": round(hm[gid][0], 3), "z_gaia": round(hm[gid][1], 2), "flags": hm[gid][2]} for pn, py, hm in plate_qA_hist if gid in hm]
            entry = {"rank": int(fr["r_multi"][pos]), "gaia_idx": gid, "ra": round(float(gaia["ra"][gid]), 6), "dec": round(float(gaia["dec"][gid]), 6), "gaia_g": round(float(gaia["g"][gid]), 2), "k_epochs": int(fr["k"][pos]), "n_flagged_epochs": int(fr["n_flagged"][pos]), "swing_mag": round(float(fr["swings"][pos]), 3), "z_gaia_max": round(float(fr["mz"][pos]), 2), "rank_score": round(float(fr["sc_multi"][pos]), 4), "epochs": contrib}
            if "source_id" in gaia:
                entry["gaia_source_id"] = str(gaia["source_id"][gid])
            qA_top.append(entry)

    qB1_rows.sort(key=lambda x: (-x["independent_plate_matches"], -x["t2_logit"]))
    qB2_rows.sort(key=lambda x: -x["t2_logit"])
    qB_unv_rows.sort(key=lambda x: -x["t2_logit"])
    return {
        "mode": mode, "r_assoc_arcsec": r_assoc, "r_veto_arcsec": r_veto, "r_halo_arcsec": r_halo,
        "gaia_n_rows": len(gaia["g"]), "gaia_missing_pm_rows": n_missing_pm,
        "sigma_pair_definition": "median peak-to-peak calibrated residual swing across k>=2 stars, floored at 0.25 mag",
        "field_sigma_pair": round(float(fr["sigma_pair"]), 4), "field_queue_A_stars": int(fr["n_stars"]),
        "n_plates": len(plate_paths), "warnings": warnings, "plates": plate_summaries,
        "queue_A_multi_epoch_top": qA_top, "queue_B1_top_sub_gaia_repeaters": qB1_rows[:top_n],
        "queue_B2_top_single_epoch": qB2_rows[:top_n], "queue_B_unverified_single_plate_top": qB_unv_rows[:top_n],
        "elapsed_seconds": round(time.time() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-pixel two-queue contextual candidate ranker for APPLAUSE DR4 plates.")
    ap.add_argument("plates", nargs="+", type=Path, help="One or more APPLAUSE DR4 plate catalogs (.npz or .csv)")
    ap.add_argument("--gaia", required=True, type=Path, help="Gaia DR3 catalog (.npz or .csv with ra, dec, g[, pmra, pmdec, source_id])")
    ap.add_argument("--refs", nargs="*", type=Path, default=None, help="Optional external reference plate catalogs for B1/B2 repeatability")
    ap.add_argument("--mode", choices=("recall-safe", "high-precision"), default="recall-safe")
    ap.add_argument("--model", default=None, help="Optional explicit path to plate_flaw_applause_tabular_v1.onnx")
    ap.add_argument("--epoch", type=float, default=None, help="Fallback plate epoch year (e.g. 1972.7)")
    ap.add_argument("--epochs", type=str, default=None, help="Comma-separated per-plate epoch years matching input plates")
    ap.add_argument("--r-assoc", type=float, default=5.0, help="Gaia/ref association radius in arcsec (default 5.0)")
    ap.add_argument("--r-veto", type=float, default=12.0, help="Gaia/ref veto radius in arcsec (default 12.0)")
    ap.add_argument("--r-halo", type=float, default=30.0, help="Bright G<11 star halo radius in arcsec (default 30.0)")
    ap.add_argument("--top", type=int, default=50, help="Top candidates to return per queue (default 50)")
    ap.add_argument("--allow-missing-flags", action="store_true", help="Allow routing when sextractor_flags column is absent")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    ap.add_argument("--json", action="store_true", help="Print JSON summary to stdout")
    args = ap.parse_args()
    res = rank_plates(args.plates, args.gaia, args.mode, args.model, args.r_assoc, args.r_veto, args.r_halo, epoch=args.epoch, epochs=args.epochs, ref_paths=args.refs, top_n=args.top, allow_missing_flags=args.allow_missing_flags)
    if args.out:
        args.out.write_text(json.dumps(res, indent=2) + "\n")
    if args.json or not args.out:
        print(json.dumps(res, indent=2))
    else:
        print(f"Ranked {res['n_plates']} plate(s) in {res['elapsed_seconds']}s -> {args.out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "numpy>=1.26",
#   "scipy>=1.12",
#   "onnxruntime>=1.18",
# ]
# ///
"""Classify star vs plate-flaw detections across APPLAUSE DR4 glass-plate catalogs without FITS images.

Zero-install CPU CLI using plate_flaw_applause_tabular_v1.onnx (481 KiB ONNX TreeEnsembleRegressor,
64 plate-relative features from APPLAUSE DR4 source tables). Fixed pixel cuts limit scale invariance.
The adaptive rule uses all anchors in each file. Supply one detector coordinate system per file.

Examples:
  uv run https://huggingface.co/13fragments/plate-flaw-applause-tabular/resolve/main/classify_applause_catalog.py --example --json
  uv run classify_applause_catalog.py plate_catalog.csv --mode recall-safe --out predictions.json
  uv run classify_applause_catalog.py ./catalogs/ --mode high-precision --json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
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
MODEL_NAME = "plate_flaw_applause_tabular_v1.onnx"
EXAMPLE_REL = "examples/applause_catalog_sample.npz"
CACHE_DIR = Path.home() / ".cache" / "13fragments-plate-flaw-applause-tabular"

TAU_GLOBAL = 0.1959
MU_GLOBAL = 5.1125
ADAPT_SLOPE = 0.50
ADAPT_N0 = 100.0

REQUIRED_COLS = [
    "x_source", "y_source", "a_source", "b_source", "theta_source",
    "erra_source", "errb_source", "elongation",
    "x_peak", "y_peak", "flag_usepsf", "x_image", "y_image",
    "erra_image", "errb_image", "x_psf", "y_psf", "erra_psf", "errb_psf",
    "mag_auto", "magerr_auto", "flux_auto", "fluxerr_auto",
    "mag_iso", "magerr_iso", "flux_iso", "fluxerr_iso",
    "flux_max", "flux_radius", "isoarea", "background",
    "sextractor_flags", "dist_center", "dist_edge", "flag_negradius",
]


def resolve_asset(explicit_path: str | None, rel_path: str) -> Path:
    """Resolve asset from explicit path, sibling of this script, or cached download from HF."""
    if explicit_path:
        p = Path(explicit_path)
        if not p.exists():
            raise FileNotFoundError(f"Asset not found: {p}")
        return p
    local_candidate = Path(__file__).resolve().parent / rel_path
    if local_candidate.exists():
        return local_candidate
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cached = CACHE_DIR / Path(rel_path).name
    if not cached.exists():
        url = f"{HF_BASE}/{rel_path}"
        req = urllib.request.Request(url, headers={"User-Agent": "plate-flaw-applause-tabular-cli/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            tmp = cached.with_suffix(cached.suffix + ".tmp")
            tmp.write_bytes(resp.read())
            tmp.replace(cached)
    return cached


def _safe(det: dict, key: str, fill: float = np.nan) -> np.ndarray:
    arr = np.asarray(det[key], dtype="float64")
    return np.where(np.isfinite(arr), arr, fill) if not math.isnan(fill) else arr


def _robust_z_clip(vals: np.ndarray, mask: np.ndarray, zmax: float = 2.8) -> np.ndarray:
    sub = vals[mask]
    sub = sub[np.isfinite(sub)]
    if len(sub) < 15:
        return np.ones(len(vals), dtype=bool)
    med = float(np.median(sub))
    mad = 1.4826 * float(np.median(np.abs(sub - med)))
    scale = mad if mad > 1e-4 else max(float(np.std(sub)), 1e-3)
    return np.isfinite(vals) & (np.abs(vals - med) <= zmax * scale)


def select_stellar_anchors(det: dict, width: float, height: float) -> tuple[np.ndarray, float]:
    """Select an unsupervised, dust-resistant stellar-locus anchor mask on a single plate."""
    n = len(det["x_source"])
    edge_px = float(np.clip(0.025 * min(width, height), 150.0, 350.0))
    dist_edge = _safe(det, "dist_edge", 0.0)
    sflags = _safe(det, "sextractor_flags", -1.0)
    fneg = _safe(det, "flag_negradius", 0.0) if "flag_negradius" in det else np.zeros(n)
    isoarea = _safe(det, "isoarea", 0.0)
    fmax = _safe(det, "flux_max", 0.0)
    fauto = _safe(det, "flux_auto", 0.0)
    fiso = _safe(det, "flux_iso", 0.0)
    fr = _safe(det, "flux_radius", 0.0)
    a_s = _safe(det, "a_source", 0.0)
    b_s = _safe(det, "b_source", 0.0)
    elong = _safe(det, "elongation", 99.0)
    mag = _safe(det, "mag_auto")
    mag_iso = _safe(det, "mag_iso")

    clean = (
        (dist_edge >= edge_px) & (sflags == 0) & (fneg == 0) & (isoarea >= 5.0)
        & (fmax > 0.0) & (fauto > 0.0) & (fiso > 0.0) & (fr > 0.3)
        & (a_s > 0.2) & (b_s > 0.2) & np.isfinite(mag) & np.isfinite(mag_iso)
    )
    if clean.sum() < 40:
        return (dist_edge >= edge_px) & (isoarea >= 4.0) & (fr > 0.2) & np.isfinite(mag), edge_px

    m_lo, m_hi = np.percentile(mag[clean], [2.0, 65.0])
    seed = clean & (mag >= m_lo) & (mag <= m_hi)
    if seed.sum() < 50:
        seed = clean.copy()
    if "flag_usepsf" in det:
        usepsf = _safe(det, "flag_usepsf", 0.0) == 1.0
        if (seed & usepsf).sum() >= max(80, int(0.25 * seed.sum())):
            seed = seed & usepsf

    med_el = float(np.median(elong[seed]))
    el_cap = max(2.2, 1.5 * min(med_el, 3.0))
    seed = seed & (elong <= el_cap)

    log_fr = np.log(np.maximum(fr, 0.1))
    log_ab = 0.5 * np.log(np.maximum(a_s * b_s, 0.04))
    peak_to_mean = np.log(np.clip(fmax * isoarea / np.maximum(fiso, 1e-6), 1e-3, 1e4))
    dmag_wing = np.clip(mag - mag_iso, -3.0, 3.0)
    peak_off = np.hypot(_safe(det, "x_peak") - _safe(det, "x_image"), _safe(det, "y_peak") - _safe(det, "y_image")) / np.maximum(fr, 1.0)
    peak_off = np.where(np.isfinite(peak_off), peak_off, 0.0)

    cur = seed.copy()
    for zmax in (3.0, 2.5):
        nxt = (
            cur & _robust_z_clip(log_fr, cur, zmax) & _robust_z_clip(log_ab, cur, zmax)
            & _robust_z_clip(peak_to_mean, cur, zmax) & _robust_z_clip(dmag_wing, cur, zmax) & (peak_off <= 1.2)
        )
        if nxt.sum() >= 40:
            cur = nxt

    anchors = (
        clean & (elong <= el_cap) & _robust_z_clip(peak_to_mean, cur, 3.0)
        & _robust_z_clip(dmag_wing, cur, 3.0) & _robust_z_clip(log_fr - log_ab, cur, 3.0) & (peak_off <= 1.2)
    )
    if anchors.sum() < 40:
        anchors = cur if cur.sum() >= 25 else clean
    return anchors, edge_px


def compute_t2_features(det: dict, width: float, height: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute all 64 plate-relative T2 features."""
    n_all = len(det["x_source"])
    anchors, _ = select_stellar_anchors(det, width, height)

    x_s, y_s = _safe(det, "x_source", 0.0), _safe(det, "y_source", 0.0)
    a_s = np.maximum(_safe(det, "a_source", 0.5), 1e-3)
    b_s = np.maximum(_safe(det, "b_source", 0.5), 1e-3)
    theta_deg = _safe(det, "theta_source", 0.0)
    elong = np.maximum(_safe(det, "elongation", 1.0), 1.0)
    fr = np.maximum(_safe(det, "flux_radius", 0.5), 1e-3)
    isoarea = np.maximum(_safe(det, "isoarea", 1.0), 1.0)
    fmax = np.maximum(_safe(det, "flux_max", 0.0), 0.0)
    bg = np.maximum(_safe(det, "background", 1.0), 1e-3)
    fauto = np.maximum(_safe(det, "flux_auto", 1e-6), 1e-6)
    feauto = np.maximum(_safe(det, "fluxerr_auto", 1e-6), 1e-6)
    fiso = np.maximum(_safe(det, "flux_iso", 1e-6), 1e-6)
    feiso = np.maximum(_safe(det, "fluxerr_iso", 1e-6), 1e-6)
    mag, mag_iso = _safe(det, "mag_auto"), _safe(det, "mag_iso")
    merr_a = np.clip(_safe(det, "magerr_auto", 0.0), 0.0, 5.0)
    merr_i = np.clip(_safe(det, "magerr_iso", 0.0), 0.0, 5.0)
    dist_c = _safe(det, "dist_center", 0.0)
    dist_e = np.maximum(_safe(det, "dist_edge", 0.0), 0.0)

    med_fr = max(float(np.median(fr[anchors])), 0.25)
    med_a = max(float(np.median(a_s[anchors])), 0.25)
    med_b = max(float(np.median(b_s[anchors])), 0.25)
    med_area = max(float(np.median(isoarea[anchors])), 1.0)
    half_diag = max(0.5 * math.hypot(width, height), 1.0)

    anc_mags = np.sort(mag[anchors & np.isfinite(mag)])
    if len(anc_mags) >= 5:
        m_fill = np.where(np.isfinite(mag), mag, anc_mags[-1] + 5.0)
        mag_rank = (np.searchsorted(anc_mags, m_fill, side="left") / float(len(anc_mags))).astype("float32")
    else:
        mag_rank = np.full(n_all, 0.5, dtype="float32")

    e_mag = np.clip((a_s * a_s - b_s * b_s) / np.maximum(a_s * a_s + b_s * b_s, 1e-8), 0.0, 0.9999)
    two_th = 2.0 * np.radians(theta_deg)
    e1, e2 = e_mag * np.cos(two_th), e_mag * np.sin(two_th)

    log_elong = np.log(elong)
    log_fr_rel, log_a_rel, log_b_rel = np.log(fr / med_fr), np.log(a_s / med_a), np.log(b_s / med_b)
    log_area_rel = np.log(isoarea / med_area)
    fill_factor = np.log(np.clip(math.pi * a_s * b_s / isoarea, 1e-3, 1e3))
    fr_over_ab = np.log(np.clip(fr / np.sqrt(a_s * b_s), 1e-3, 1e3))
    fr_over_sqrtarea = np.log(np.clip(fr / np.sqrt(isoarea), 1e-3, 1e3))
    dmag_wing = np.clip(np.where(np.isfinite(mag - mag_iso), mag - mag_iso, 0.0), -3.0, 3.0)
    peak_to_mean = np.log(np.clip(fmax * isoarea / fiso, 1e-3, 1e4))
    peak_to_auto = np.log(np.clip(fmax * isoarea / fauto, 1e-3, 1e4))
    snr_auto, snr_iso = np.clip(fauto / feauto, 0.0, 1e5), np.clip(fiso / feiso, 0.0, 1e5)
    log_snr_auto, log_snr_iso = np.log1p(snr_auto), np.log1p(snr_iso)
    snr_ratio = np.clip(np.log(np.maximum(snr_auto, 0.1) / np.maximum(snr_iso, 0.1)), -5.0, 5.0)
    log_magerr_auto, log_magerr_iso = np.log1p(merr_a), np.log1p(merr_i)
    log_fmax_over_bg = np.log1p(np.clip(fmax / bg, 0.0, 1e5))

    x_im, y_im = _safe(det, "x_image"), _safe(det, "y_image")
    peak_offset = np.clip(np.hypot(_safe(det, "x_peak") - x_im, _safe(det, "y_peak") - y_im) / fr, 0.0, 10.0)
    peak_offset = np.where(np.isfinite(peak_offset), peak_offset, 0.0)
    psf_offset = np.clip(np.hypot(_safe(det, "x_psf") - x_im, _safe(det, "y_psf") - y_im) / fr, 0.0, 10.0)
    src_img_offset = np.clip(np.hypot(x_s - x_im, y_s - y_im) / fr, 0.0, 10.0)
    src_img_offset = np.where(np.isfinite(src_img_offset), src_img_offset, 0.0)

    erra_s = np.maximum(_safe(det, "erra_source", 1e-5), 1e-5)
    errb_s = np.maximum(_safe(det, "errb_source", 1e-5), 1e-5)
    err_axis_ratio = np.clip(np.log(erra_s / errb_s), -5.0, 5.0)
    erra_p, erra_i = _safe(det, "erra_psf"), _safe(det, "erra_image")
    with np.errstate(divide="ignore", invalid="ignore"):
        psf_err_ratio = np.clip(np.log(np.where((erra_p > 0) & (erra_i > 0), erra_p / erra_i, np.nan)), -5.0, 5.0)

    sf_int = np.nan_to_num(_safe(det, "sextractor_flags", 0.0), nan=0.0).astype(int)
    flag_usepsf = (_safe(det, "flag_usepsf", 0.0) > 0).astype("float32")
    flag_negradius = (_safe(det, "flag_negradius", 0.0) > 0).astype("float32")
    sf_b0, sf_b1 = ((sf_int & 1) > 0).astype("float32"), ((sf_int & 2) > 0).astype("float32")
    sf_b2, sf_b3 = ((sf_int & 4) > 0).astype("float32"), ((sf_int & 8) > 0).astype("float32")
    r_norm = np.clip(dist_c / half_diag, 0.0, 1.5)
    log_edge_rel = np.log1p(dist_e / med_fr)

    global_mat = np.column_stack([
        log_elong, e_mag, log_fr_rel, log_a_rel, log_b_rel, log_area_rel,
        fill_factor, fr_over_ab, fr_over_sqrtarea, dmag_wing,
        peak_to_mean, peak_to_auto, log_snr_auto, log_snr_iso, snr_ratio,
        log_magerr_auto, log_magerr_iso, peak_offset, psf_offset, src_img_offset,
        err_axis_ratio, psf_err_ratio,
        flag_usepsf, flag_negradius, sf_b0, sf_b1, sf_b2, sf_b3,
        mag_rank, r_norm, log_edge_rel,
    ]).astype("float32")

    local_base = np.column_stack([
        log_elong, log_fr_rel, log_a_rel, log_b_rel, log_area_rel,
        fill_factor, fr_over_ab, fr_over_sqrtarea, dmag_wing,
        peak_to_mean, peak_to_auto, log_snr_auto, peak_offset, log_fmax_over_bg,
    ]).astype("float32")

    anc_idx = np.flatnonzero(anchors)
    n_loc = local_base.shape[1]
    z_loc = np.zeros((n_all, n_loc), dtype="float32")
    pct_loc = np.full((n_all, n_loc), 0.5, dtype="float32")
    de_norm = np.zeros(n_all, dtype="float32")
    e_par = np.zeros(n_all, dtype="float32")
    e_perp = np.zeros(n_all, dtype="float32")
    log_dens_rel = np.zeros(n_all, dtype="float32")
    local_bg_z = np.zeros(n_all, dtype="float32")

    if len(anc_idx) >= 10:
        spots = np.column_stack([x_s, y_s]).astype("float32")
        r_excl = max(6.0 * med_fr, 15.0)
        qbin = np.clip((mag_rank * 10.0).astype(int), 0, 9)
        anc_mr = mag_rank[anc_idx]
        for b in np.unique(qbin):
            pos_w = np.flatnonzero(qbin == b)
            mid = (b + 0.5) / 10.0
            pool = anc_idx[np.abs(anc_mr - mid) <= 0.18]
            if len(pool) < 24:
                pool = anc_idx[np.abs(anc_mr - mid) <= 0.35]
            if len(pool) < 16:
                pool = anc_idx
            k = min(32, len(pool))
            dist, nbrs = cKDTree(spots[pool]).query(spots[pos_w], k=k)
            if k == 1:
                dist, nbrs = dist[:, None], nbrs[:, None]
            nbr_idx = pool[nbrs]
            valid = dist > r_excl
            use = np.where(valid.sum(axis=1, keepdims=True) >= 6, valid, dist > 0.0)
            vals = local_base[nbr_idx]
            vals_m = np.where(use[:, :, None], vals, np.nan)
            med = np.nanmedian(vals_m, axis=1)
            mad = 1.4826 * np.nanmedian(np.abs(vals_m - med[:, None, :]), axis=1)
            scale = np.where(np.isfinite(mad) & (mad > 1e-3), mad, 0.25)
            cur_v = local_base[pos_w]
            z_loc[pos_w] = np.nan_to_num(np.clip((cur_v - med) / scale, -15.0, 15.0), nan=0.0)

            denom = np.maximum(use.sum(axis=1, keepdims=True), 1)
            pct_loc[pos_w] = np.nan_to_num((use[:, :, None] & (vals <= cur_v[:, None, :])).sum(axis=1) / denom, nan=0.5)

            e1_m = np.nan_to_num(np.nanmedian(np.where(use, e1[nbr_idx], np.nan), axis=1), nan=0.0)
            e2_m = np.nan_to_num(np.nanmedian(np.where(use, e2[nbr_idx], np.nan), axis=1), nan=0.0)
            de1, de2 = e1[pos_w] - e1_m, e2[pos_w] - e2_m
            de_norm[pos_w] = np.hypot(de1, de2)
            em_norm = np.hypot(e1_m, e2_m)
            ux = np.where(em_norm > 0.02, e1_m / np.maximum(em_norm, 1e-6), 1.0)
            uy = np.where(em_norm > 0.02, e2_m / np.maximum(em_norm, 1e-6), 0.0)
            e_par[pos_w] = np.where(em_norm > 0.02, de1 * ux + de2 * uy, de_norm[pos_w])
            e_perp[pos_w] = np.where(em_norm > 0.02, np.abs(-de1 * uy + de2 * ux), 0.0)

            med_d = np.nanmedian(np.where(use, dist, np.nan), axis=1)
            log_dens_rel[pos_w] = np.log1p(np.nan_to_num(med_d, nan=med_fr) / med_fr)

            bg_v = np.where(use, bg[nbr_idx], np.nan)
            bg_med = np.nanmedian(bg_v, axis=1)
            bg_mad = 1.4826 * np.nanmedian(np.abs(bg_v - bg_med[:, None]), axis=1)
            bg_sc = np.where(np.isfinite(bg_mad) & (bg_mad > 1e-3 * np.maximum(bg_med, 1.0)), bg_mad, 0.05 * np.maximum(bg_med, 1.0))
            local_bg_z[pos_w] = np.clip(np.nan_to_num((bg[pos_w] - bg_med) / np.maximum(bg_sc, 1e-6), nan=0.0), -15.0, 15.0)

    X_t2 = np.column_stack([global_mat, z_loc, pct_loc, de_norm, e_par, e_perp, log_dens_rel, local_bg_z]).astype("float32")
    return X_t2, anchors, mag_rank


def load_catalog(path: Path, width_arg: float | None, height_arg: float | None) -> tuple[dict, float, float, dict]:
    """Load an APPLAUSE DR4 plate source catalog from .npz, .csv, or .tsv."""
    suf = path.suffix.lower()
    det: dict[str, np.ndarray] = {}
    meta: dict = {}
    if suf == ".npz":
        z = np.load(path, allow_pickle=False)
        for k in z.files:
            if k in ("width", "height", "plate_id", "scan_id", "archive_id"):
                meta[k] = float(z[k].item()) if k in ("width", "height") else int(z[k].item())
            elif k in ("label", "iso_psf", "source_id", "id", "expected_logit"):
                meta["source_id" if k == "id" else k] = z[k]
            else:
                det[k] = z[k]
    elif suf in (".csv", ".tsv"):
        delim = "\t" if suf == ".tsv" else ","
        with path.open("r", newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh, delimiter=delim)
            rows = list(reader)
        if not rows:
            raise ValueError(f"{path}: empty table")
        cols = list(rows[0].keys())
        for c in cols:
            if c in ("source_id", "id"):
                meta["source_id"] = np.array([int(r[c]) if r[c] else i for i, r in enumerate(rows)], dtype="int64")
            elif c == "label":
                meta["label"] = np.array([int(r[c]) if r[c] else -1 for r in rows], dtype="int8")
            elif c == "iso_psf":
                meta["iso_psf"] = np.array([r[c].lower() in ("1", "true", "t") for r in rows], dtype="bool")
            else:
                try:
                    det[c] = np.array([float(r[c]) if r[c] not in ("", "NaN", "nan", "null", None) else np.nan for r in rows], dtype="float32")
                except ValueError:
                    pass
    else:
        raise ValueError(f"Unsupported input format: {path} (use .npz, .csv, or .tsv)")

    missing = [c for c in REQUIRED_COLS if c not in det]
    if missing:
        raise ValueError(f"{path}: missing required APPLAUSE DR4 columns: {missing}")

    w = width_arg if width_arg is not None else meta.get("width", float(np.nanmax(det["x_source"]) + 32.0))
    h = height_arg if height_arg is not None else meta.get("height", float(np.nanmax(det["y_source"]) + 32.0))
    return det, float(w), float(h), meta


def compute_plate_threshold(logits: np.ndarray, anchors: np.ndarray, mag_rank: np.ndarray, mode: str, threshold: float | None) -> tuple[float, float | None]:
    """Compute effective star logit cutoff for a plate under recall-safe, high-precision, or explicit cutoff."""
    if threshold is not None:
        return float(threshold), None
    if mode == "high-precision":
        return TAU_GLOBAL, None
    br = anchors & (mag_rank <= 0.40)
    sa = logits[br] if br.sum() >= 25 else logits[anchors]
    if len(sa) < 15:
        mu_p = MU_GLOBAL
    else:
        w = len(sa) / (len(sa) + ADAPT_N0)
        mu_p = w * float(np.quantile(sa, 0.75)) + (1.0 - w) * MU_GLOBAL
    return float(TAU_GLOBAL + ADAPT_SLOPE * (mu_p - MU_GLOBAL)), float(mu_p)


def collect_inputs(paths: list[str], use_example: bool, example_path: str | None) -> list[Path]:
    found: list[Path] = []
    if use_example:
        found.append(resolve_asset(example_path, EXAMPLE_REL))
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            for ext in ("*.npz", "*.csv", "*.tsv"):
                found.extend(sorted(p.glob(ext)))
        elif p.is_file():
            found.append(p)
        else:
            raise FileNotFoundError(f"Input not found: {p}")
    if not found:
        raise SystemExit("Provide one or more .npz/.csv/.tsv plate catalogs or directories, or pass --example.")
    return found


def main() -> int:
    ap = argparse.ArgumentParser(description="Score APPLAUSE DR4 plate catalogs (star vs flaw) without FITS pixels via ONNX.")
    ap.add_argument("inputs", nargs="*", help="Input .npz/.csv/.tsv catalog file(s) or directory.")
    ap.add_argument("--example", action="store_true", help="Fetch and score the real sealed Tartu 301 plate sample (p50045, 5,429 sources).")
    ap.add_argument("--example-path", default=None, help="Override path to example .npz bundle.")
    ap.add_argument("--model", default=None, help="Path to plate_flaw_applause_tabular_v1.onnx (defaults to local or HF cache).")
    ap.add_argument("--mode", choices=("recall-safe", "high-precision"), default="recall-safe", help="Operating preset (default: recall-safe shrunk upper-mode).")
    ap.add_argument("--threshold", type=float, default=None, help="Explicit fixed logit cutoff (overrides --mode).")
    ap.add_argument("--width", type=float, default=None, help="Plate scan width in pixels (inferred if omitted).")
    ap.add_argument("--height", type=float, default=None, help="Plate scan height in pixels (inferred if omitted).")
    ap.add_argument("--threads", type=int, default=1, help="ONNX Runtime intra-op CPU threads (default: 1).")
    ap.add_argument("--out", default=None, help="Write per-source predictions to .json or .csv.")
    ap.add_argument("--json", action="store_true", help="Print JSON summary to stdout.")
    args = ap.parse_args()

    input_files = collect_inputs(args.inputs, args.example, args.example_path)
    model_path = resolve_asset(args.model, MODEL_NAME)
    model_sha256 = hashlib.sha256(model_path.read_bytes()).hexdigest()

    so = ort.SessionOptions()
    so.intra_op_num_threads = max(1, args.threads)
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])

    results = []
    for path in input_files:
        det, width, height, meta = load_catalog(path, args.width, args.height)
        t0 = time.perf_counter()
        X_t2, anchors, mag_rank = compute_t2_features(det, width, height)
        t_feat = time.perf_counter() - t0
        t1 = time.perf_counter()
        logits = sess.run(["logit"], {"features": X_t2})[0].ravel().astype("float64")
        t_score = time.perf_counter() - t1
        dt = t_feat + t_score

        tau_p, mu_p = compute_plate_threshold(logits, anchors, mag_rank, args.mode, args.threshold)
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        pred_star = logits >= tau_p

        rec: dict = {
            "file": str(path),
            "n_detections": int(len(logits)),
            "n_anchors": int(anchors.sum()),
            "predicted_stars": int(pred_star.sum()),
            "predicted_flaws": int((~pred_star).sum()),
            "mode": "explicit" if args.threshold is not None else args.mode,
            "threshold_logit": round(tau_p, 4),
            "mu_p_upper_mode": round(mu_p, 4) if mu_p is not None else None,
            "feature_seconds": round(t_feat, 4),
            "score_seconds": round(t_score, 4),
            "total_seconds": round(dt, 4),
            "candidates_per_sec": round(len(logits) / max(dt, 1e-6)),
        }
        if "label" in meta:
            lbl = meta["label"]
            iso = meta["iso_psf"] if "iso_psf" in meta else np.ones(len(lbl), dtype=bool)
            sm, fm = (lbl == 1) & iso, (lbl == 0) & iso
            if sm.any():
                rec["labeled_stars_kept"] = f"{int((sm & pred_star).sum())}/{int(sm.sum())} ({100.0 * float((sm & pred_star).sum() / sm.sum()):.1f}%)"
            if fm.any():
                rec["labeled_flaws_passed"] = f"{int((fm & pred_star).sum())}/{int(fm.sum())} ({100.0 * float((fm & pred_star).sum() / fm.sum()):.1f}%)"
        if "expected_logit" in meta:
            rec["max_diff_vs_reference"] = round(float(np.max(np.abs(logits - meta["expected_logit"]))), 7)

        sids = meta.get("source_id", np.arange(len(logits), dtype="int64"))
        rec_full = dict(rec)
        if args.out:
            rec_full["predictions"] = [
                {"source_id": int(sids[i]), "logit": round(float(logits[i]), 5), "prob_star": round(float(probs[i]), 5), "is_star": bool(pred_star[i])}
                for i in range(len(logits))
            ]
        results.append((rec, rec_full))

    summary = {
        "model": model_path.name,
        "model_sha256": model_sha256,
        "mode": "explicit" if args.threshold is not None else args.mode,
        "threads": max(1, args.threads),
        "files": [r[0] for r in results],
    }
    if args.out:
        out_p = Path(args.out)
        if out_p.suffix.lower() == ".csv":
            with out_p.open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["file", "source_id", "logit", "prob_star", "is_star", "threshold_logit"])
                for _, full in results:
                    for row in full["predictions"]:
                        w.writerow([Path(full["file"]).name, row["source_id"], row["logit"], row["prob_star"], int(row["is_star"]), full["threshold_logit"]])
        else:
            out_p.write_text(json.dumps(dict(summary, files=[r[1] for r in results]), indent=2) + "\n")
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        for r, _ in results:
            extra = f" | stars kept: {r['labeled_stars_kept']}, flaws passed: {r['labeled_flaws_passed']}" if "labeled_stars_kept" in r else ""
            print(f"{Path(r['file']).name}: {r['n_detections']:,} sources -> {r['predicted_stars']:,} stars, {r['predicted_flaws']:,} flaws (tau={r['threshold_logit']}, {r['candidates_per_sec']:,}/s){extra}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

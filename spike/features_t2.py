"""Strictly dimensionless, plate-relative tabular morphology features (T2) and zero-label plate anchors.

All T2 features are invariant to:
  - pixel scale (uniform scaling of x, y, a, b, flux_radius, isoarea, dist_edge, dist_center),
  - photometric zero-point (additive shift of mag_auto and mag_iso),
  - multiplicative flux/ADU scaling (uniform scaling of flux_*, fluxerr_*, flux_max, background),
  - plate orientation (using local PSF-aligned 2D ellipticity residuals).
"""

from __future__ import annotations

import math
import numpy as np
from scipy.spatial import cKDTree

T2_SOURCE_COLS = [
    "source_id", "x_source", "y_source", "a_source", "b_source", "theta_source",
    "erra_source", "errb_source", "errtheta_source", "elongation",
    "x_peak", "y_peak", "flag_usepsf", "x_image", "y_image",
    "erra_image", "errb_image", "x_psf", "y_psf", "erra_psf", "errb_psf",
    "mag_auto", "magerr_auto", "flux_auto", "fluxerr_auto",
    "mag_iso", "magerr_iso", "flux_iso", "fluxerr_iso",
    "flux_max", "flux_radius", "isoarea", "background",
    "sextractor_flags", "dist_center", "dist_edge", "annular_bin",
    "flag_negradius", "model_prediction",
]

LOCAL_BASE_NAMES = [
    "log_elong", "log_fr_rel", "log_a_rel", "log_b_rel", "log_area_rel",
    "fill_factor", "fr_over_ab", "fr_over_sqrtarea", "dmag_wing",
    "peak_to_mean", "peak_to_auto", "log_snr_auto", "peak_offset", "log_fmax_over_bg",
]

GLOBAL_NAMES = [
    "log_elong", "e_mag", "log_fr_rel", "log_a_rel", "log_b_rel", "log_area_rel",
    "fill_factor", "fr_over_ab", "fr_over_sqrtarea", "dmag_wing",
    "peak_to_mean", "peak_to_auto", "log_snr_auto", "log_snr_iso", "snr_ratio",
    "log_magerr_auto", "log_magerr_iso", "peak_offset", "psf_offset", "src_img_offset",
    "err_axis_ratio", "psf_err_ratio",
    "flag_usepsf", "flag_negradius", "sf_bit0_nbr", "sf_bit1_blend", "sf_bit2_sat", "sf_bit3_trunc",
    "mag_rank", "r_norm", "log_edge_rel",
]

T2_FEATURE_NAMES = (
    GLOBAL_NAMES
    + [f"z_{n}" for n in LOCAL_BASE_NAMES]
    + [f"pct_{n}" for n in LOCAL_BASE_NAMES]
    + ["de_norm", "e_par", "e_perp", "log_local_density_rel", "local_bg_z"]
)


def _safe(det: dict, key: str, fill: float = np.nan) -> np.ndarray:
    arr = np.asarray(det[key], dtype="float64")
    if not math.isnan(fill):
        return np.where(np.isfinite(arr), arr, fill)
    return arr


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
    """Select an unsupervised, inference-available stellar-locus anchor mask on a single plate.

    Resists flaw-dominated plates (such as Hamburg AG 106) by restricting initial mode finding
    to the brighter clean population and applying iterative robust sigma-clipping on
    dimensionless size, concentration, and wing-growth descriptors.
    """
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
        (dist_edge >= edge_px)
        & (sflags == 0)
        & (fneg == 0)
        & (isoarea >= 5.0)
        & (fmax > 0.0)
        & (fauto > 0.0)
        & (fiso > 0.0)
        & (fr > 0.3)
        & (a_s > 0.2)
        & (b_s > 0.2)
        & np.isfinite(mag)
        & np.isfinite(mag_iso)
    )
    if clean.sum() < 40:
        fallback = (dist_edge >= edge_px) & (isoarea >= 4.0) & (fr > 0.2) & np.isfinite(mag)
        return fallback, edge_px

    # Prefer bright-half clean detections to seed the stellar locus (avoids faint dust mode on 106)
    m_c = mag[clean]
    m_lo, m_hi = np.percentile(m_c, [2.0, 65.0])
    seed = clean & (mag >= m_lo) & (mag <= m_hi)
    if seed.sum() < 50:
        seed = clean.copy()

    # Optional PSF-fit availability preference when well-populated on the plate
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
    x_pk = _safe(det, "x_peak")
    y_pk = _safe(det, "y_peak")
    x_im = _safe(det, "x_image")
    y_im = _safe(det, "y_image")
    peak_off = np.hypot(x_pk - x_im, y_pk - y_im) / np.maximum(fr, 1.0)
    peak_off = np.where(np.isfinite(peak_off), peak_off, 0.0)

    # Two-pass robust locus clipping on seed, then expand to all clean sources compatible with locus
    cur = seed.copy()
    for zmax in (3.0, 2.5):
        nxt = (
            cur
            & _robust_z_clip(log_fr, cur, zmax)
            & _robust_z_clip(log_ab, cur, zmax)
            & _robust_z_clip(peak_to_mean, cur, zmax)
            & _robust_z_clip(dmag_wing, cur, zmax)
            & (peak_off <= 1.2)
        )
        if nxt.sum() >= 40:
            cur = nxt

    # Expand across full magnitude range using the clean locus bounds on dimensionless shape
    anchors = (
        clean
        & (elong <= el_cap)
        & _robust_z_clip(peak_to_mean, cur, 3.0)
        & _robust_z_clip(dmag_wing, cur, 3.0)
        & _robust_z_clip(log_fr - log_ab, cur, 3.0)
        & (peak_off <= 1.2)
    )
    if anchors.sum() < 40:
        anchors = cur if cur.sum() >= 25 else clean
    return anchors, edge_px


def compute_t2_features(
    det: dict,
    width: float,
    height: float,
    take_indices: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Compute strictly dimensionless plate-relative T2 features.

    Returns:
      X_t2: (len(take), len(T2_FEATURE_NAMES)) float32 feature array
      anchors_all: (N,) bool unsupervised stellar-locus anchor mask over all plate detections
      mag_rank_all: (N,) float32 plate-relative magnitude CDF rank in [0, 1]
      plate_stats: dict of plate-level diagnostic scalars
    """
    n_all = len(det["x_source"])
    take = np.arange(n_all, dtype=int) if take_indices is None else np.asarray(take_indices, dtype=int)
    anchors, edge_px = select_stellar_anchors(det, width, height)

    x_s = _safe(det, "x_source", 0.0)
    y_s = _safe(det, "y_source", 0.0)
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
    mag = _safe(det, "mag_auto")
    mag_iso = _safe(det, "mag_iso")
    merr_a = np.clip(_safe(det, "magerr_auto", 0.0), 0.0, 5.0)
    merr_i = np.clip(_safe(det, "magerr_iso", 0.0), 0.0, 5.0)
    dist_c = _safe(det, "dist_center", 0.0)
    dist_e = np.maximum(_safe(det, "dist_edge", 0.0), 0.0)

    # Plate reference scales strictly from unsupervised anchors (all scale linearly with pixel size)
    med_fr = max(float(np.median(fr[anchors])), 0.25)
    med_a = max(float(np.median(a_s[anchors])), 0.25)
    med_b = max(float(np.median(b_s[anchors])), 0.25)
    med_area = max(float(np.median(isoarea[anchors])), 1.0)
    half_diag = max(0.5 * math.hypot(width, height), 1.0)

    # Empirical CDF rank of mag_auto within anchors (strictly invariant to additive zero-point shift!)
    anc_mags = np.sort(mag[anchors & np.isfinite(mag)])
    if len(anc_mags) >= 5:
        m_fill = np.where(np.isfinite(mag), mag, anc_mags[-1] + 5.0)
        mag_rank = (np.searchsorted(anc_mags, m_fill, side="left") / float(len(anc_mags))).astype("float32")
    else:
        mag_rank = np.full(n_all, 0.5, dtype="float32")

    # 2D ellipticity spin-2 vector (invariant to isotropic pixel scaling)
    e_mag = np.clip((a_s * a_s - b_s * b_s) / np.maximum(a_s * a_s + b_s * b_s, 1e-8), 0.0, 0.9999)
    two_th = 2.0 * np.radians(theta_deg)
    e1 = e_mag * np.cos(two_th)
    e2 = e_mag * np.sin(two_th)

    # Dimensionless per-source descriptors
    log_elong = np.log(elong)
    log_fr_rel = np.log(fr / med_fr)
    log_a_rel = np.log(a_s / med_a)
    log_b_rel = np.log(b_s / med_b)
    log_area_rel = np.log(isoarea / med_area)
    fill_factor = np.log(np.clip(math.pi * a_s * b_s / isoarea, 1e-3, 1e3))
    fr_over_ab = np.log(np.clip(fr / np.sqrt(a_s * b_s), 1e-3, 1e3))
    fr_over_sqrtarea = np.log(np.clip(fr / np.sqrt(isoarea), 1e-3, 1e3))
    dmag_wing = np.clip(np.where(np.isfinite(mag - mag_iso), mag - mag_iso, 0.0), -3.0, 3.0)
    peak_to_mean = np.log(np.clip(fmax * isoarea / fiso, 1e-3, 1e4))
    peak_to_auto = np.log(np.clip(fmax * isoarea / fauto, 1e-3, 1e4))
    snr_auto = np.clip(fauto / feauto, 0.0, 1e5)
    snr_iso = np.clip(fiso / feiso, 0.0, 1e5)
    log_snr_auto = np.log1p(snr_auto)
    log_snr_iso = np.log1p(snr_iso)
    snr_ratio = np.clip(np.log(np.maximum(snr_auto, 0.1) / np.maximum(snr_iso, 0.1)), -5.0, 5.0)
    log_magerr_auto = np.log1p(merr_a)
    log_magerr_iso = np.log1p(merr_i)
    log_fmax_over_bg = np.log1p(np.clip(fmax / bg, 0.0, 1e5))

    x_pk, y_pk = _safe(det, "x_peak"), _safe(det, "y_peak")
    x_im, y_im = _safe(det, "x_image"), _safe(det, "y_image")
    x_pf, y_pf = _safe(det, "x_psf"), _safe(det, "y_psf")
    peak_offset = np.clip(np.hypot(x_pk - x_im, y_pk - y_im) / fr, 0.0, 10.0)
    peak_offset = np.where(np.isfinite(peak_offset), peak_offset, 0.0)
    psf_offset = np.clip(np.hypot(x_pf - x_im, y_pf - y_im) / fr, 0.0, 10.0)
    src_img_offset = np.clip(np.hypot(x_s - x_im, y_s - y_im) / fr, 0.0, 10.0)
    src_img_offset = np.where(np.isfinite(src_img_offset), src_img_offset, 0.0)

    erra_s = np.maximum(_safe(det, "erra_source", 1e-5), 1e-5)
    errb_s = np.maximum(_safe(det, "errb_source", 1e-5), 1e-5)
    err_axis_ratio = np.clip(np.log(erra_s / errb_s), -5.0, 5.0)
    erra_p = _safe(det, "erra_psf")
    erra_i = _safe(det, "erra_image")
    with np.errstate(divide="ignore", invalid="ignore"):
        psf_err_ratio = np.clip(np.log(np.where((erra_p > 0) & (erra_i > 0), erra_p / erra_i, np.nan)), -5.0, 5.0)

    sf_int = np.nan_to_num(_safe(det, "sextractor_flags", 0.0), nan=0.0).astype(int)
    flag_usepsf = (_safe(det, "flag_usepsf", 0.0) > 0).astype("float32")
    flag_negradius = (_safe(det, "flag_negradius", 0.0) > 0).astype("float32")
    sf_b0 = ((sf_int & 1) > 0).astype("float32")
    sf_b1 = ((sf_int & 2) > 0).astype("float32")
    sf_b2 = ((sf_int & 4) > 0).astype("float32")
    sf_b3 = ((sf_int & 8) > 0).astype("float32")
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

    # Local stellar-locus residuals & empirical ranks over 10 plate-relative magnitude deciles
    anc_idx = np.flatnonzero(anchors)
    n_t = len(take)
    n_loc = local_base.shape[1]
    z_loc = np.zeros((n_t, n_loc), dtype="float32")
    pct_loc = np.full((n_t, n_loc), 0.5, dtype="float32")
    de_norm = np.zeros(n_t, dtype="float32")
    e_par = np.zeros(n_t, dtype="float32")
    e_perp = np.zeros(n_t, dtype="float32")
    log_dens_rel = np.zeros(n_t, dtype="float32")
    local_bg_z = np.zeros(n_t, dtype="float32")

    if len(anc_idx) >= 10:
        spots = np.column_stack([x_s, y_s]).astype("float32")
        r_excl = max(6.0 * med_fr, 15.0)
        qbin = np.clip((mag_rank[take] * 10.0).astype(int), 0, 9)
        anc_mr = mag_rank[anc_idx]
        for b in np.unique(qbin):
            pos_w = np.flatnonzero(qbin == b)
            wanted = take[pos_w]
            mid = (b + 0.5) / 10.0
            pool = anc_idx[np.abs(anc_mr - mid) <= 0.18]
            if len(pool) < 24:
                pool = anc_idx[np.abs(anc_mr - mid) <= 0.35]
            if len(pool) < 16:
                pool = anc_idx
            k = min(32, len(pool))
            dist, nbrs = cKDTree(spots[pool]).query(spots[wanted], k=k)
            if k == 1:
                dist, nbrs = dist[:, None], nbrs[:, None]
            nbr_idx = pool[nbrs]
            valid = dist > r_excl
            use = np.where(valid.sum(axis=1, keepdims=True) >= 6, valid, dist > 0.0)
            vals = local_base[nbr_idx]  # (B, k, n_loc)
            vals_m = np.where(use[:, :, None], vals, np.nan)
            med = np.nanmedian(vals_m, axis=1)
            mad = 1.4826 * np.nanmedian(np.abs(vals_m - med[:, None, :]), axis=1)
            scale = np.where(np.isfinite(mad) & (mad > 1e-3), mad, 0.25)
            cur_v = local_base[wanted]
            z = np.clip((cur_v - med) / scale, -15.0, 15.0)
            z_loc[pos_w] = np.nan_to_num(z, nan=0.0)

            # Local empirical rank percentile in [0, 1]
            denom = np.maximum(use.sum(axis=1, keepdims=True), 1)
            pct = (use[:, :, None] & (vals <= cur_v[:, None, :])).sum(axis=1) / denom
            pct_loc[pos_w] = np.nan_to_num(pct, nan=0.5)

            # 2D ellipticity alignment residuals against local stellar PSF
            e1_m = np.nanmedian(np.where(use, e1[nbr_idx], np.nan), axis=1)
            e2_m = np.nanmedian(np.where(use, e2[nbr_idx], np.nan), axis=1)
            e1_m = np.nan_to_num(e1_m, nan=0.0)
            e2_m = np.nan_to_num(e2_m, nan=0.0)
            de1 = e1[wanted] - e1_m
            de2 = e2[wanted] - e2_m
            de_norm[pos_w] = np.hypot(de1, de2)
            em_norm = np.hypot(e1_m, e2_m)
            ux = np.where(em_norm > 0.02, e1_m / np.maximum(em_norm, 1e-6), 1.0)
            uy = np.where(em_norm > 0.02, e2_m / np.maximum(em_norm, 1e-6), 0.0)
            e_par[pos_w] = np.where(em_norm > 0.02, de1 * ux + de2 * uy, de_norm[pos_w])
            e_perp[pos_w] = np.where(em_norm > 0.02, np.abs(-de1 * uy + de2 * ux), 0.0)

            med_d = np.nanmedian(np.where(use, dist, np.nan), axis=1)
            log_dens_rel[pos_w] = np.log1p(np.nan_to_num(med_d, nan=med_fr) / med_fr)

            # Strictly plate-relative local background jump
            bg_v = np.where(use, bg[nbr_idx], np.nan)
            bg_med = np.nanmedian(bg_v, axis=1)
            bg_mad = 1.4826 * np.nanmedian(np.abs(bg_v - bg_med[:, None]), axis=1)
            bg_sc = np.where(np.isfinite(bg_mad) & (bg_mad > 1e-3 * np.maximum(bg_med, 1.0)), bg_mad, 0.05 * np.maximum(bg_med, 1.0))
            local_bg_z[pos_w] = np.clip(np.nan_to_num((bg[wanted] - bg_med) / np.maximum(bg_sc, 1e-6), nan=0.0), -15.0, 15.0)

    X_t2 = np.column_stack([
        global_mat[take], z_loc, pct_loc, de_norm, e_par, e_perp, log_dens_rel, local_bg_z
    ]).astype("float32")
    stats = {
        "n_det": int(n_all),
        "n_anchors": int(len(anc_idx)),
        "anchor_frac": round(float(len(anc_idx) / max(n_all, 1)), 4),
        "med_fr": round(med_fr, 3),
        "edge_px": round(edge_px, 1),
    }
    return X_t2, anchors, mag_rank, stats


if __name__ == "__main__":
    # Scale / zero-point / flux invariance self-test
    rng = np.random.default_rng(42)
    N = 1200
    w, h = 10000.0, 10000.0
    fr = rng.uniform(2.0, 4.0, N)
    a = fr * rng.uniform(0.9, 1.4, N)
    b = fr * rng.uniform(0.6, 0.95, N)
    iso = np.maximum(np.rint(math.pi * a * b * rng.uniform(1.5, 2.5, N)), 6.0)
    fauto = rng.uniform(500.0, 50000.0, N)
    fiso = fauto * rng.uniform(0.7, 1.0, N)
    bg = rng.uniform(1000.0, 1200.0, N)
    mag = -2.5 * np.log10(fauto) + 20.0
    mag_i = -2.5 * np.log10(fiso) + 20.0
    x = rng.uniform(500.0, w - 500.0, N)
    y = rng.uniform(500.0, h - 500.0, N)
    det = {
        "x_source": x, "y_source": y, "a_source": a, "b_source": b,
        "theta_source": rng.uniform(-90.0, 90.0, N), "elongation": a / b,
        "erra_source": a * 0.05, "errb_source": b * 0.05, "errtheta_source": np.full(N, 5.0),
        "x_peak": x + rng.normal(0, 0.2, N), "y_peak": y + rng.normal(0, 0.2, N),
        "x_image": x, "y_image": y, "erra_image": a * 0.05, "errb_image": b * 0.05,
        "x_psf": x + rng.normal(0, 0.1, N), "y_psf": y + rng.normal(0, 0.1, N),
        "erra_psf": a * 0.04, "errb_psf": b * 0.04, "flag_usepsf": np.ones(N),
        "mag_auto": mag, "magerr_auto": np.full(N, 0.05), "flux_auto": fauto, "fluxerr_auto": fauto * 0.05,
        "mag_iso": mag_i, "magerr_iso": np.full(N, 0.06), "flux_iso": fiso, "fluxerr_iso": fiso * 0.06,
        "flux_max": fiso / (0.5 * iso), "flux_radius": fr, "isoarea": iso, "background": bg,
        "sextractor_flags": np.zeros(N), "flag_negradius": np.zeros(N),
        "dist_center": np.hypot(x - w / 2, y - h / 2),
        "dist_edge": np.minimum(np.minimum(x, w - x), np.minimum(y, h - y)),
        "annular_bin": np.ones(N), "model_prediction": np.full(N, 0.9),
    }
    X1, a1, mr1, s1 = compute_t2_features(det, w, h)
    # Apply simultaneous 3.7x pixel scale, 12.5x flux scale, +6.4 mag zero-point shift!
    s_px, s_fl, d_mag = 3.7, 12.5, 6.4
    det2 = dict(det)
    for k in ("x_source", "y_source", "a_source", "b_source", "erra_source", "errb_source",
              "x_peak", "y_peak", "x_image", "y_image", "erra_image", "errb_image",
              "x_psf", "y_psf", "erra_psf", "errb_psf", "flux_radius", "dist_center", "dist_edge"):
        det2[k] = det[k] * s_px
    det2["isoarea"] = det["isoarea"] * (s_px ** 2)
    for k in ("flux_auto", "fluxerr_auto", "flux_iso", "fluxerr_iso"):
        det2[k] = det[k] * s_fl * (s_px ** 2)
    for k in ("flux_max", "background"):
        det2[k] = det[k] * s_fl
    det2["mag_auto"] = det["mag_auto"] + d_mag
    det2["mag_iso"] = det["mag_iso"] + d_mag
    X2, a2, mr2, s2 = compute_t2_features(det2, w * s_px, h * s_px)
    max_diff = float(np.nanmax(np.abs(X1 - X2)))
    assert max_diff < 1e-4, f"Invariance violated! max_diff={max_diff}"
    print(f"features_t2.py invariance self-test PASSED: {X1.shape[1]} features, max_diff={max_diff:.2e}, anchors={s1['n_anchors']}/{N}")

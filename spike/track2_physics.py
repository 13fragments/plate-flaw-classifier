"""Track 2 physical trail-fitting engine: canonical 48x48 rotation, excess covariance, and Vereš line-segment LLR.

Given raw photographic cutouts (48x48 around detection centroid) and a local stellar PSF template
P_* (48x48), both rotated identically by -theta_source (SExtractor angle CCW from +x axis) so the
candidate major axis lies horizontally along +x:
  1. Computes image-moment excess covariance relative to P_* (Q_trail ~ Q_* + (L^2/12) u u^T).
  2. Fits a PSF-convolved finite line-segment template bank (Vereš et al., 2012) vs point-source,
     narrow-scratch (sub-PSF transverse width), and infinite continuing-scratch templates.
  3. Measures endcap continuation beyond fitted endpoints on the 48x48 frame, longitudinal ridge
     uniformity, double-star center dip, transverse FWHM stability, and centerline straightness.
"""

from __future__ import annotations

import math
import numpy as np
from scipy.ndimage import affine_transform, convolve1d

HALF_48 = 24
SIZE_48 = 48
TRAIL_LENGTHS = np.array([3.0, 5.0, 7.0, 9.0, 12.0, 16.0, 20.0, 26.0], dtype="float32")

PHYS_FEATURE_NAMES = [
    "L_fit", "snr_trail_fit", "chi2_point", "chi2_trail", "chi2_scratch", "chi2_long",
    "llr_trail_vs_point", "llr_trail_vs_scratch", "llr_trail_vs_long",
    "L_mom", "dv_x_mom", "dv_y_mom", "trans_width_ratio",
    "endcap_cont_ratio", "ridge_cv", "center_dip_ratio",
    "centerline_rms", "asymmetry_lr", "peak_to_ridge",
    "trans_fwhm_cv", "outer_flux_frac", "moment_angle_err_deg",
]


def extract_rotated_48(image, x_src: float, y_src: float, theta_deg: float, bzero: int = 32768) -> np.ndarray | None:
    """Single combined subpixel translation + rotation (-theta_deg) into a 48x48 float32 cutout.

    SExtractor theta_source is CCW from +x (column axis). Rotating the image by -theta_deg maps
    the major axis onto the horizontal +x axis (row=24, varying col) with identical bilinear
    interpolation for every class.
    """
    h, w = image.shape
    x0 = float(x_src) - 1.0
    y0 = float(y_src) - 1.0
    # Need safe margin of 36 px around (x0, y0) so 48x48 rotated corners stay strictly in bounds
    margin = 36
    cx, cy = int(round(x0)), int(round(y0))
    if cx < margin or cy < margin or cx + margin >= w or cy + margin >= h:
        return None
    win = image[cy - margin:cy + margin + 1, cx - margin:cx + margin + 1].astype("float32")
    if image.dtype == np.dtype(">i2") or image.dtype == np.int16:
        win = win + float(bzero)

    # Local source center in win coordinates
    ly = y0 - (cy - margin)
    lx = x0 - (cx - margin)
    rad = math.radians(float(theta_deg))
    c, s = math.cos(rad), math.sin(rad)
    # Output (r_out, c_out) relative to (24, 24) samples input at:
    # dx_in =  c * dc - s * dr  (col axis)
    # dy_in =  s * dc + c * dr  (row axis)
    # Verify: moving +1 along output col (dc=+1, dr=0) moves +(cos th, sin th) in input = major axis!
    mat = np.array([[c, s], [-s, c]], dtype="float64")
    center_out = np.array([HALF_48 - 0.5, HALF_48 - 0.5], dtype="float64")
    center_in = np.array([ly, lx], dtype="float64")
    offset = center_in - mat @ center_out
    rot = affine_transform(win, mat, offset=offset, output_shape=(SIZE_48, SIZE_48), order=1, mode="nearest")
    return rot.astype("float32")


def to_positive_signal(cut48: np.ndarray, inverted_scan: bool = False) -> tuple[np.ndarray, float]:
    """Convert raw 48x48 photographic cutout to background-subtracted positive-signal array & noise."""
    arr = cut48.astype("float32")
    # Outer corner annulus (r >= 18 px from center AND |y - 24| >= 6 to stay off horizontal ridge!)
    yy, xx = np.mgrid[:SIZE_48, :SIZE_48]
    dy = yy - (HALF_48 - 0.5)
    dx = xx - (HALF_48 - 0.5)
    bg_mask = (np.hypot(dx, dy) >= 17.0) & (np.abs(dy) >= 6.0)
    bg_vals = arr[bg_mask]
    med = float(np.median(bg_vals))
    mad = 1.4826 * float(np.median(np.abs(bg_vals - med)))
    noise = max(mad, 1.0)
    # Standard APPLAUSE scans have dark (low-value) stars on bright background -> invert sign so stars > 0
    sig = (arr - med) if inverted_scan else (med - arr)
    return sig.astype("float32"), noise


def build_template_bank(psf48_sig: np.ndarray) -> dict:
    """Precompute unit-norm PSF-convolved trail, narrow-scratch, and infinite-line banks for one PSF."""
    # Clean positive PSF core inside r <= 12 px
    yy, xx = np.mgrid[:SIZE_48, :SIZE_48]
    dy = yy - (HALF_48 - 0.5)
    dx = xx - (HALF_48 - 0.5)
    r = np.hypot(dx, dy)
    p = np.where(r <= 12.0, np.maximum(psf48_sig, 0.0), 0.0).astype("float32")
    p_norm = float(np.linalg.norm(p))
    if p_norm < 1e-6:
        # Fallback circular Gaussian sigma=2.0 px
        p = np.exp(-(dx ** 2 + dy ** 2) / (2.0 * 4.0)).astype("float32")
        p_norm = float(np.linalg.norm(p))
    p_unit = p / p_norm

    # Measure local PSF second moments
    w_p = np.maximum(p_unit, 0.0)
    w_sum = float(w_p.sum()) + 1e-8
    psf_qxx = float((w_p * dx * dx).sum() / w_sum)
    psf_qyy = float((w_p * dy * dy).sum() / w_sum)
    psf_sig_y = math.sqrt(max(psf_qyy, 0.25))

    def _convolve_line(img2d: np.ndarray, length: float) -> np.ndarray:
        half_k = int(math.ceil(length / 2.0))
        kx = np.arange(-half_k, half_k + 1, dtype="float32")
        # Exact subpixel top-hat kernel of width `length`
        ker = np.clip((length / 2.0 + 0.5) - np.abs(kx), 0.0, 1.0)
        ker /= max(float(ker.sum()), 1e-6)
        out = convolve1d(img2d, ker, axis=1, mode="constant", cval=0.0)
        nrm = float(np.linalg.norm(out))
        return (out / max(nrm, 1e-8)).astype("float32")

    trail_bank = np.stack([_convolve_line(p_unit, float(L)) for L in TRAIL_LENGTHS], axis=0)

    # Narrow scratch PSF: sub-PSF transverse Gaussian (0.35 * psf_sig_y, capped <= 0.75 px)
    sig_scr = min(0.75, max(0.35 * psf_sig_y, 0.4))
    scr_core = np.exp(-(dy ** 2) / (2.0 * sig_scr ** 2) - (dx ** 2) / (2.0 * sig_scr ** 2)).astype("float32")
    scratch_bank = np.stack([_convolve_line(scr_core, float(L)) for L in TRAIL_LENGTHS], axis=0)

    # Infinite / continuing line across full 48 px width (both PSF-width and narrow)
    long_psf = _convolve_line(p_unit, 48.0)
    long_scr = _convolve_line(scr_core, 48.0)

    # Inner 32x32 mask for template scoring (8..40) + full 48x48 mask for continuation checks
    inner = np.zeros((SIZE_48, SIZE_48), dtype=bool)
    inner[8:40, 8:40] = True
    return {
        "point": p_unit,
        "trail_bank": trail_bank,
        "scratch_bank": scratch_bank,
        "long_psf": long_psf,
        "long_scr": long_scr,
        "psf_qxx": psf_qxx,
        "psf_qyy": psf_qyy,
        "psf_sig_y": psf_sig_y,
        "inner": inner,
    }


def fit_physical_trail(cut48: np.ndarray, bank: dict, inverted_scan: bool = False) -> np.ndarray:
    """Compute the 22 physical trail-fitting features for one canonically rotated 48x48 cutout."""
    sig, noise = to_positive_signal(cut48, inverted_scan=inverted_scan)
    inner = bank["inner"]
    s_in = sig[inner]
    e_tot = float(np.dot(s_in, s_in)) + 1e-6

    def _fit_one(tmpl: np.ndarray) -> tuple[float, float]:
        t = tmpl[inner]
        tt = float(np.dot(t, t)) + 1e-8
        amp = max(0.0, float(np.dot(s_in, t)) / tt)
        diff = s_in - amp * t
        chi2 = float(np.dot(diff, diff)) / e_tot
        snr = amp * math.sqrt(tt) / noise
        return chi2, snr

    chi2_pt, _ = _fit_one(bank["point"])

    # Vectorized trail bank fit
    tb = bank["trail_bank"][:, inner]  # (K, 1024)
    tt_t = np.sum(tb * tb, axis=1) + 1e-8
    amp_t = np.maximum(0.0, (tb @ s_in) / tt_t)
    resid_t = s_in[None, :] - amp_t[:, None] * tb
    chi2_t_all = np.sum(resid_t * resid_t, axis=1) / e_tot
    best_i = int(np.argmin(chi2_t_all))
    chi2_tr = float(chi2_t_all[best_i])
    L_fit = float(TRAIL_LENGTHS[best_i])
    snr_tr = float(amp_t[best_i] * math.sqrt(float(tt_t[best_i])) / noise)

    # Vectorized narrow scratch bank fit
    sb = bank["scratch_bank"][:, inner]
    tt_s = np.sum(sb * sb, axis=1) + 1e-8
    amp_s = np.maximum(0.0, (sb @ s_in) / tt_s)
    resid_s = s_in[None, :] - amp_s[:, None] * sb
    chi2_scr = float(np.min(np.sum(resid_s * resid_s, axis=1) / e_tot))

    # Continuing scratch across full 48x48 frame
    e_full = float(np.sum(sig * sig)) + 1e-6
    best_long = 1.0
    for lt in (bank["long_psf"], bank["long_scr"]):
        tt_l = float(np.sum(lt * lt)) + 1e-8
        amp_l = max(0.0, float(np.sum(sig * lt)) / tt_l)
        c_l = float(np.sum((sig - amp_l * lt) ** 2)) / e_full
        best_long = min(best_long, c_l)
    # Full-frame chi2 of best finite trail for apples-to-apples comparison with long_line!
    t_best_full = bank["trail_bank"][best_i]
    amp_bf = max(0.0, float(np.sum(sig * t_best_full)) / (float(np.sum(t_best_full * t_best_full)) + 1e-8))
    chi2_tr_full = float(np.sum((sig - amp_bf * t_best_full) ** 2)) / e_full

    llr_vs_pt = chi2_pt - chi2_tr
    llr_vs_scr = chi2_scr - chi2_tr
    llr_vs_long = best_long - chi2_tr_full

    # Image-moment excess covariance on positive thresholded signal inside inner 32x32
    yy, xx = np.mgrid[:SIZE_48, :SIZE_48]
    dy = yy - (HALF_48 - 0.5)
    dx = xx - (HALF_48 - 0.5)
    sig_pos = np.where(inner & (sig > 1.5 * noise), sig, 0.0)
    if sig_pos.sum() <= 0.0:
        sig_pos = np.where(inner, np.maximum(sig, 0.0), 0.0)
    wsum = float(sig_pos.sum()) + 1e-8
    mx = float((sig_pos * dx).sum() / wsum)
    my = float((sig_pos * dy).sum() / wsum)
    qxx = float((sig_pos * (dx - mx) ** 2).sum() / wsum)
    qyy = float((sig_pos * (dy - my) ** 2).sum() / wsum)
    qxy = float((sig_pos * (dx - mx) * (dy - my)).sum() / wsum)
    dv_x = qxx - bank["psf_qxx"]
    dv_y = qyy - bank["psf_qyy"]
    L_mom = math.sqrt(max(12.0 * dv_x, 0.0))
    trans_width_ratio = math.sqrt(max(qyy, 0.05) / max(bank["psf_qyy"], 0.05))
    ang_err = abs(0.5 * math.degrees(math.atan2(2.0 * qxy, qxx - qyy)))

    # Longitudinal profile, endcap continuation, double-star center dip, centerline straightness, transverse FWHM CV
    half_L = max(L_fit / 2.0, 2.0)
    half_w = max(int(round(1.5 * bank["psf_sig_y"])), 2)
    r_lo = max(0, HALF_48 - half_w)
    r_hi = min(SIZE_48, HALF_48 + half_w)
    strip = sig[r_lo:r_hi, :]  # (2*half_w, 48)
    y_rel = (np.arange(r_lo, r_hi, dtype="float32") - (HALF_48 - 0.5))[:, None]

    c_mid = HALF_48 - 0.5
    x_cols = np.arange(SIZE_48, dtype="float32") - c_mid
    ridge_mask = np.abs(x_cols) <= half_L
    # Endcap continuation zone: 2.5*psf_sig_y past fitted endpoints out to edge of 48x48
    pad_end = max(2.2 * bank["psf_sig_y"], 3.0)
    cont_mask = (np.abs(x_cols) >= half_L + pad_end) & (np.abs(x_cols) <= min(half_L + pad_end + 8.0, 22.5))

    ridge_profile = np.mean(strip[:, ridge_mask], axis=0) if ridge_mask.any() else np.array([0.0], dtype="float32")
    ridge_mean = float(np.mean(ridge_profile))
    ridge_med = float(np.median(ridge_profile))
    ridge_cv = float(np.std(ridge_profile) / max(abs(ridge_mean), noise))
    cont_mean = float(np.mean(strip[:, cont_mask])) if cont_mask.any() else 0.0
    endcap_cont_ratio = float(np.clip(cont_mean / max(ridge_mean, noise), -2.0, 5.0))

    # Double-star center dip: central third vs outer thirds of fitted segment
    n_rp = len(ridge_profile)
    if n_rp >= 5:
        t1, t2 = n_rp // 3, (2 * n_rp) // 3
        mid_f = float(np.mean(ridge_profile[t1:max(t2, t1 + 1)]))
        out_f = float(np.mean(np.concatenate([ridge_profile[:max(t1, 1)], ridge_profile[min(t2, n_rp - 1):]])))
        center_dip_ratio = float(np.clip(mid_f / max(out_f, noise), -2.0, 5.0))
    else:
        center_dip_ratio = 1.0

    # Left-right flux asymmetry & peak-to-ridge ratio
    left_f = float(np.mean(strip[:, (x_cols >= -half_L) & (x_cols < 0)])) if ((x_cols >= -half_L) & (x_cols < 0)).any() else 0.0
    right_f = float(np.mean(strip[:, (x_cols > 0) & (x_cols <= half_L)])) if ((x_cols > 0) & (x_cols <= half_L)).any() else 0.0
    asymmetry_lr = abs(left_f - right_f) / max(abs(left_f) + abs(right_f), noise)
    peak_to_ridge = float(np.clip(np.max(strip[:, ridge_mask]) / max(ridge_med, noise), 0.0, 25.0)) if ridge_mask.any() else 1.0

    # Centerline straightness (y_centroid vs x along ridge) & transverse width CV
    strip_pos = np.maximum(strip[:, ridge_mask], 0.0)
    col_sums = np.sum(strip_pos, axis=0)
    good_c = col_sums > 2.0 * noise
    if good_c.sum() >= 4:
        xc = x_cols[ridge_mask][good_c]
        yc = np.sum(strip_pos[:, good_c] * y_rel, axis=0) / col_sums[good_c]
        # Linear fit y = a + b*x
        p_lin = np.polyfit(xc, yc, 1)
        centerline_rms = float(np.sqrt(np.mean((yc - np.polyval(p_lin, xc)) ** 2)))
        vy = np.sum(strip_pos[:, good_c] * (y_rel - yc[None, :]) ** 2, axis=0) / col_sums[good_c]
        sy = np.sqrt(np.maximum(vy, 0.05))
        trans_fwhm_cv = float(np.std(sy) / max(float(np.mean(sy)), 0.1))
    else:
        centerline_rms = 0.0
        trans_fwhm_cv = 0.0

    # Fraction of total positive flux outside the 32x32 inner box (catches long scratches/diffraction spikes)
    pos_full = np.maximum(sig, 0.0)
    outer_flux_frac = float(pos_full[~inner].sum() / max(float(pos_full.sum()), 1e-6))

    return np.array([
        L_fit, snr_tr, chi2_pt, chi2_tr, chi2_scr, best_long,
        llr_vs_pt, llr_vs_scr, llr_vs_long,
        L_mom, dv_x, dv_y, trans_width_ratio,
        endcap_cont_ratio, ridge_cv, center_dip_ratio,
        centerline_rms, asymmetry_lr, peak_to_ridge,
        trans_fwhm_cv, outer_flux_frac, ang_err,
    ], dtype="float32")


if __name__ == "__main__":
    # Physics self-test: synthetic tilted star, 10px trail, narrow scratch, continuing scratch, and close binary!
    rng = np.random.default_rng(7)
    H, W = 200, 200
    yy, xx = np.mgrid[:H, :W].astype("float32")
    sig_psf = 2.0
    bg_level = 30000.0
    noise_sd = 40.0

    def make_scene(signal_2d):
        return np.clip(bg_level - signal_2d + rng.normal(0, noise_sd, (H, W)), 0, 65535).astype("uint16")

    # Local PSF template (circular Gaussian sigma=2.0 px)
    psf_raw = make_scene(8000.0 * np.exp(-((xx - 100.0) ** 2 + (yy - 100.0) ** 2) / (2 * sig_psf ** 2)))
    psf_cut = extract_rotated_48(psf_raw, 101.0, 101.0, 0.0)
    psf_sig, _ = to_positive_signal(psf_cut)
    bank = build_template_bank(psf_sig)

    th = 37.0  # tilted 37 deg CCW from +x
    ux, uy = math.cos(math.radians(th)), math.sin(math.radians(th))
    t_par = (xx - 100.0) * ux + (yy - 100.0) * uy
    t_prp = -(xx - 100.0) * uy + (yy - 100.0) * ux

    # 1. Real 10 px trail (PSF convolved with 10px segment along 37 deg)
    trail_s = np.zeros((H, W), dtype="float32")
    for s in np.linspace(-5.0, 5.0, 41):
        trail_s += np.exp(-((t_par - s) ** 2 + t_prp ** 2) / (2 * sig_psf ** 2))
    trail_s *= 6000.0 / trail_s.max()
    f_tr = dict(zip(PHYS_FEATURE_NAMES, fit_physical_trail(extract_rotated_48(make_scene(trail_s), 101.0, 101.0, th), bank)))

    # 2. Stationary star
    star_s = 8000.0 * np.exp(-((xx - 100.0) ** 2 + (yy - 100.0) ** 2) / (2 * sig_psf ** 2))
    f_st = dict(zip(PHYS_FEATURE_NAMES, fit_physical_trail(extract_rotated_48(make_scene(star_s), 101.0, 101.0, th), bank)))

    # 3. Sharp narrow scratch (transverse sigma = 0.5 px, length 10 px)
    scr_s = 6000.0 * (np.abs(t_par) <= 5.0) * np.exp(-(t_prp ** 2) / (2 * 0.5 ** 2))
    f_sc = dict(zip(PHYS_FEATURE_NAMES, fit_physical_trail(extract_rotated_48(make_scene(scr_s), 101.0, 101.0, th), bank)))

    # 4. Continuing scratch across full 48x48 frame
    long_s = 6000.0 * np.exp(-(t_prp ** 2) / (2 * sig_psf ** 2))
    f_lg = dict(zip(PHYS_FEATURE_NAMES, fit_physical_trail(extract_rotated_48(make_scene(long_s), 101.0, 101.0, th), bank)))

    # 5. Close double star (2 stars separated by 10 px along 37 deg)
    bin_s = 6000.0 * (np.exp(-((t_par - 5.0) ** 2 + t_prp ** 2) / (2 * sig_psf ** 2)) + np.exp(-((t_par + 5.0) ** 2 + t_prp ** 2) / (2 * sig_psf ** 2)))
    f_bn = dict(zip(PHYS_FEATURE_NAMES, fit_physical_trail(extract_rotated_48(make_scene(bin_s), 101.0, 101.0, th), bank)))

    assert f_tr["moment_angle_err_deg"] < 2.0, f"Rotation misaligned: {f_tr['moment_angle_err_deg']}"
    assert 8.0 <= f_tr["L_fit"] <= 13.0 and f_tr["llr_trail_vs_point"] > 0.15
    assert f_tr["llr_trail_vs_scratch"] > 0.05 and f_sc["llr_trail_vs_scratch"] < -0.05
    assert f_tr["endcap_cont_ratio"] < 0.1 and f_lg["endcap_cont_ratio"] > 0.7
    assert f_tr["center_dip_ratio"] > 0.9 and f_bn["center_dip_ratio"] < 0.35
    print("track2_physics.py self-tests PASSED:")
    for name, f in [("10px_trail", f_tr), ("star", f_st), ("narrow_scr", f_sc), ("cont_scr", f_lg), ("binary", f_bn)]:
        print(
            f"  {name:11s}: L_fit={f['L_fit']:4.1f}, L_mom={f['L_mom']:4.1f}, ang={f['moment_angle_err_deg']:4.1f}°, "
            f"llr_pt={f['llr_trail_vs_point']:+.3f}, llr_scr={f['llr_trail_vs_scratch']:+.3f}, "
            f"endcap={f['endcap_cont_ratio']:+.2f}, dip={f['center_dip_ratio']:.2f}"
        )

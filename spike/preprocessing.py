"""Canonical deterministic preprocessing and local-PSF context for Phase 1 and Phase 2.

Single source of truth used identically for training, development evaluation, and inference:
1. normalize_patch(): strictly per-cutout border-annulus robust arcsinh normalization.
2. build_plate_psf_grid(): subpixel-registered 6x6 spatial x 5 magnitude-bin median PSF grid
   built solely from inference-available clean detections on the same plate.
3. compute_local_psf_features(): strictly inference-available local stellar-locus residuals.
"""
import numpy as np
from scipy.spatial import cKDTree

HALF = 16
BORDER_WIDTH = 6
GRID_N = 6
MAG_EDGES = np.array([8.5, 9.5, 10.5, 11.5], dtype="float32")  # 5 bins: <8.5, 8.5-9.5, 9.5-10.5, 10.5-11.5, >=11.5
PSF_COLS = ("elongation", "flux_radius", "a_source", "b_source", "isoarea", "flux_max", "background")
TABULAR_COLS = ("elongation", "isoarea", "flux_max", "flux_radius", "mag_auto", "background",
                "a_source", "b_source", "sextractor_flags", "annular_bin")

_BORDER_MASK = np.ones((2 * HALF, 2 * HALF), dtype=bool)
_BORDER_MASK[BORDER_WIDTH:2 * HALF - BORDER_WIDTH, BORDER_WIDTH:2 * HALF - BORDER_WIDTH] = False
_BORDER_FLAT = _BORDER_MASK.reshape(-1)


def normalize_patch(patches, floor=1.0, clip=8.0):
    """Deterministic per-cutout full-patch arcsinh normalization.

    Returns float32 array of identical shape, invariant to batch size or ordering.
    """
    arr = np.asarray(patches, dtype="float32")
    single = arr.ndim == 2
    if single:
        arr = arr[None]
    flat = arr.reshape(len(arr), -1)
    med = np.median(flat, axis=1, keepdims=True)
    mad = 1.4826 * np.median(np.abs(flat - med), axis=1, keepdims=True)
    noise = np.maximum(mad, np.float32(floor))
    out = np.clip(np.arcsinh((flat - med) / noise), -np.float32(clip), np.float32(clip))
    out = out.reshape(arr.shape).astype("float32")
    return out[0] if single else out


def normalize_patch_i8(patches, floor=1.0):
    """Deterministic per-cutout int8 normalized cutout (exact scale: float32 * 16 in [-127, 127])."""
    return np.clip(np.rint(normalize_patch(patches, floor=floor, clip=8.0) * 16.0), -127.0, 127.0).astype("int8")


def subpixel_crop_32(image, x_src, y_src):
    """Extract a 32x32 float32 cutout subpixel-aligned so (x_src-1, y_src-1) sits at pixel (16, 16).

    image is raw int16 FITS scan (add 32768 to convert to uint16) or uint16 array.
    """
    h, w = image.shape
    x0 = float(x_src) - 1.0
    y0 = float(y_src) - 1.0
    cx = int(np.floor(x0))
    cy = int(np.floor(y0))
    dx = x0 - cx  # in [0, 1)
    dy = y0 - cy  # in [0, 1)
    r0, c0 = cy - HALF, cx - HALF
    if r0 < 0 or c0 < 0 or r0 + 2 * HALF + 1 > h or c0 + 2 * HALF + 1 > w:
        return None
    win = image[r0:r0 + 2 * HALF + 1, c0:c0 + 2 * HALF + 1].astype("float32")
    if image.dtype == np.dtype(">i2") or image.dtype == np.int16:
        win = win + 32768.0
    # Bilinear interpolation at (r + dy, c + dx) so (cy+dy, cx+dx) maps to index (16, 16)
    wx0, wx1 = 1.0 - dx, dx
    wy0, wy1 = 1.0 - dy, dy
    out = (
        wy0 * (wx0 * win[:-1, :-1] + wx1 * win[:-1, 1:])
        + wy1 * (wx0 * win[1:, :-1] + wx1 * win[1:, 1:])
    )
    return out


def subpixel_shift_cutout_32(cutout, x_src, y_src):
    """Subpixel-align an already-extracted 32x32 uint16 cutout (cut around round(x)-1, round(y)-1)."""
    col = int(np.rint(float(x_src))) - 1
    row = int(np.rint(float(y_src))) - 1
    dx = (float(x_src) - 1.0) - col  # in [-0.5, 0.5]
    dy = (float(y_src) - 1.0) - row  # in [-0.5, 0.5]
    arr = np.pad(cutout.astype("float32"), 1, mode="edge")  # 34x34, original (0,0) at (1,1)
    # Sample at (r + 1 + dy, c + 1 + dx)
    r0 = 1 if dy >= 0 else 0
    c0 = 1 if dx >= 0 else 0
    fy = dy if dy >= 0 else 1.0 + dy
    fx = dx if dx >= 0 else 1.0 + dx
    wy0, wy1 = 1.0 - fy, fy
    wx0, wx1 = 1.0 - fx, fx
    return (
        wy0 * (wx0 * arr[r0:r0 + 32, c0:c0 + 32] + wx1 * arr[r0:r0 + 32, c0 + 1:c0 + 33])
        + wy1 * (wx0 * arr[r0 + 1:r0 + 33, c0:c0 + 32] + wx1 * arr[r0 + 1:r0 + 33, c0 + 1:c0 + 33])
    )


def build_plate_psf_grid_from_patches(patches_mmap, index, det, max_per_bin=32, min_per_bin=8):
    """Build the same (GRID_N, GRID_N, 5, 32, 32) int8 local PSF grid from stored 32x32 patches."""
    x = det["x_source"][index].astype("float64")
    y = det["y_source"][index].astype("float64")
    w = float(max(np.max(x) + 32.0, 1.0)) if len(x) else 1.0
    h = float(max(np.max(y) + 32.0, 1.0)) if len(y) else 1.0
    mag = det["mag_auto"][index].astype("float32")
    clean = (
        (det["dist_edge"][index] >= 300.0)
        & (det["sextractor_flags"][index] == 0)
        & (det["isoarea"][index] >= 5.0)
        & (det["flux_max"][index] > 0.0)
        & (det["elongation"][index] < 5.0)
        & np.isfinite(mag)
    )
    clean_pos = np.flatnonzero(clean)
    n_bins = len(MAG_EDGES) + 1
    grid = np.zeros((GRID_N, GRID_N, n_bins, 2 * HALF, 2 * HALF), dtype="float32")
    counts = np.zeros((GRID_N, GRID_N, n_bins), dtype="int32")
    if len(clean_pos) < min_per_bin:
        return np.zeros_like(grid, dtype="int8"), counts, (int(w), int(h))

    gy, gx, mb = plate_grid_coords(x[clean_pos], y[clean_pos], mag[clean_pos], w, h)
    buckets = {}
    for pos_i, p_idx in enumerate(clean_pos):
        buckets.setdefault((int(gy[pos_i]), int(gx[pos_i]), int(mb[pos_i])), []).append(int(p_idx))

    rng = np.random.default_rng(20261217)
    patch_cache = {}

    def get_norm(positions):
        out = []
        for p_idx in positions:
            if p_idx not in patch_cache:
                c = subpixel_shift_cutout_32(patches_mmap[p_idx], x[p_idx], y[p_idx])
                patch_cache[p_idx] = normalize_patch(c)
            out.append(patch_cache[p_idx])
        return np.stack(out) if out else None

    for r in range(GRID_N):
        for c in range(GRID_N):
            for b in range(n_bins):
                pool = buckets.get((r, c, b), [])
                if len(pool) >= min_per_bin:
                    sel = pool if len(pool) <= max_per_bin else rng.choice(pool, max_per_bin, replace=False).tolist()
                    grid[r, c, b] = np.median(get_norm(sel), axis=0)
                    counts[r, c, b] = len(sel)

    global_by_mag = {}
    for b in range(n_bins):
        gpool = [idx for (rr, cc, bb), pl in buckets.items() if bb == b for idx in pl]
        if len(gpool) >= min_per_bin:
            sel = gpool if len(gpool) <= max_per_bin else rng.choice(gpool, max_per_bin, replace=False).tolist()
            global_by_mag[b] = np.median(get_norm(sel), axis=0)
    sel_all = clean_pos.tolist() if len(clean_pos) <= 64 else rng.choice(clean_pos, 64, replace=False).tolist()
    global_all = np.median(get_norm(sel_all), axis=0)

    for r in range(GRID_N):
        for c in range(GRID_N):
            for b in range(n_bins):
                if counts[r, c, b] >= min_per_bin:
                    continue
                pool = [idx for dr in (-1, 0, 1) for dc in (-1, 0, 1) for idx in buckets.get((r + dr, c + dc, b), [])]
                if len(pool) < min_per_bin:
                    pool = [idx for dr in (-1, 0, 1) for dc in (-1, 0, 1) for db in (-1, 0, 1) for idx in buckets.get((r + dr, c + dc, b + db), [])]
                if len(pool) >= min_per_bin:
                    sel = pool if len(pool) <= max_per_bin else rng.choice(pool, max_per_bin, replace=False).tolist()
                    grid[r, c, b] = np.median(get_norm(sel), axis=0)
                    counts[r, c, b] = -len(sel)
                    continue
                grid[r, c, b] = global_by_mag.get(b, global_all)
                counts[r, c, b] = -1

    return np.clip(np.rint(grid * 16.0), -127, 127).astype("int8"), counts, (int(w), int(h))


def plate_grid_coords(x_src, y_src, mag_auto, width, height, mag_edges=MAG_EDGES):
    """Map detection coordinates and magnitude into (cell_y, cell_x, mag_bin)."""
    gx = np.clip((x_src / max(float(width), 1.0) * GRID_N).astype(int), 0, GRID_N - 1)
    gy = np.clip((y_src / max(float(height), 1.0) * GRID_N).astype(int), 0, GRID_N - 1)
    mb = np.digitize(np.nan_to_num(mag_auto, nan=99.0), mag_edges).astype(int)
    return gy, gx, mb


def choose_plate_mag_edges(det, adaptive=False):
    """Return (mag_edges, shifted_bool, clean_med_mag) strictly from clean plate detections."""
    mag = det["mag_auto"].astype("float32")
    clean = (
        (det["dist_edge"] >= 300.0)
        & (det["sextractor_flags"] == 0)
        & (det["isoarea"] >= 5.0)
        & (det["flux_max"] > 0.0)
        & (det["elongation"] < 5.0)
        & np.isfinite(mag)
    )
    if not clean.any():
        return MAG_EDGES, False, float("nan")
    med_mag = float(np.median(mag[clean]))
    if (not adaptive) or abs(med_mag - 10.0) <= 1.0:
        return MAG_EDGES, False, med_mag
    edges = np.percentile(mag[clean], [10, 30, 55, 80]).astype("float32")
    return edges, True, med_mag


def build_plate_psf_grid(image, det, max_per_bin=32, min_per_bin=8, mag_edges=MAG_EDGES):
    """Build a (GRID_N, GRID_N, 5, 32, 32) int8 local stellar-locus median PSF grid in RAM.

    Uses strictly inference-available clean detections (sextractor_flags==0, isoarea>=5,
    elongation<5, dist_edge>=300). Falls back deterministically to wider spatial/mag support
    if a cell has fewer than min_per_bin stars.
    """
    h, w = image.shape
    x = det["x_source"].astype("float64")
    y = det["y_source"].astype("float64")
    mag = det["mag_auto"].astype("float32")
    clean = (
        (det["dist_edge"] >= 300.0)
        & (det["sextractor_flags"] == 0)
        & (det["isoarea"] >= 5.0)
        & (det["flux_max"] > 0.0)
        & (det["elongation"] < 5.0)
        & np.isfinite(mag)
        & (x >= HALF + 2) & (x < w - HALF - 2)
        & (y >= HALF + 2) & (y < h - HALF - 2)
    )
    clean_idx = np.flatnonzero(clean)
    n_bins = len(mag_edges) + 1
    grid = np.zeros((GRID_N, GRID_N, n_bins, 2 * HALF, 2 * HALF), dtype="float32")
    counts = np.zeros((GRID_N, GRID_N, n_bins), dtype="int32")
    if len(clean_idx) < min_per_bin:
        return np.zeros_like(grid, dtype="int8"), counts

    gy, gx, mb = plate_grid_coords(x[clean_idx], y[clean_idx], mag[clean_idx], w, h, mag_edges=mag_edges)
    # Pre-group clean detections by (gy, gx, mb)
    buckets = {}
    for pos, idx in enumerate(clean_idx):
        key = (int(gy[pos]), int(gx[pos]), int(mb[pos]))
        buckets.setdefault(key, []).append(int(idx))

    rng = np.random.default_rng(20261217)
    patch_cache = {}

    def get_norm_patches(indices):
        out = []
        for idx in indices:
            if idx not in patch_cache:
                c = subpixel_crop_32(image, x[idx], y[idx])
                patch_cache[idx] = normalize_patch(c) if c is not None else None
            if patch_cache[idx] is not None:
                out.append(patch_cache[idx])
        return np.stack(out) if out else None

    # Pass 1: exact cell + mag_bin
    for r in range(GRID_N):
        for c in range(GRID_N):
            for b in range(n_bins):
                pool = buckets.get((r, c, b), [])
                if len(pool) >= min_per_bin:
                    sel = pool if len(pool) <= max_per_bin else rng.choice(pool, max_per_bin, replace=False).tolist()
                    st = get_norm_patches(sel)
                    if st is not None and len(st) >= min_per_bin:
                        grid[r, c, b] = np.median(st, axis=0)
                        counts[r, c, b] = len(st)

    # Pass 2: deterministic fallback (3x3 spatial neighborhood same mag -> all mags in 3x3 -> global plate mag -> global plate)
    global_by_mag = {}
    for b in range(n_bins):
        gpool = [idx for (rr, cc, bb), pl in buckets.items() if bb == b for idx in pl]
        if len(gpool) >= min_per_bin:
            sel = gpool if len(gpool) <= max_per_bin else rng.choice(gpool, max_per_bin, replace=False).tolist()
            st = get_norm_patches(sel)
            if st is not None:
                global_by_mag[b] = np.median(st, axis=0)
    all_clean = clean_idx.tolist()
    sel_all = all_clean if len(all_clean) <= 64 else rng.choice(all_clean, 64, replace=False).tolist()
    global_all_st = get_norm_patches(sel_all)
    global_all = np.median(global_all_st, axis=0) if global_all_st is not None else np.zeros((2 * HALF, 2 * HALF), dtype="float32")

    for r in range(GRID_N):
        for c in range(GRID_N):
            for b in range(n_bins):
                if counts[r, c, b] >= min_per_bin:
                    continue
                # 3x3 spatial neighbors in same mag bin
                pool = [idx for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                        for idx in buckets.get((r + dr, c + dc, b), [])]
                if len(pool) < min_per_bin:
                    # adjacent mag bins in 3x3
                    pool = [idx for dr in (-1, 0, 1) for dc in (-1, 0, 1) for db in (-1, 0, 1)
                            for idx in buckets.get((r + dr, c + dc, b + db), [])]
                if len(pool) >= min_per_bin:
                    sel = pool if len(pool) <= max_per_bin else rng.choice(pool, max_per_bin, replace=False).tolist()
                    st = get_norm_patches(sel)
                    if st is not None and len(st) >= min_per_bin:
                        grid[r, c, b] = np.median(st, axis=0)
                        counts[r, c, b] = -len(st)  # negative indicates fallback
                        continue
                grid[r, c, b] = global_by_mag.get(b, global_all)
                counts[r, c, b] = -1

    grid_i8 = np.clip(np.rint(grid * 16.0), -127, 127).astype("int8")
    return grid_i8, counts


def compute_local_psf_features(det, take_indices=None):
    """Compute strictly inference-available raw + local stellar-locus residual features.

    Uses only detections with dist_edge>=300 on the same plate. Excludes neighbors <40 px.
    Returns (raw_10, psf_22) float32 arrays for take_indices (or all detections if None).
    """
    n_all = len(det["x_source"])
    keep = np.flatnonzero(det["dist_edge"] >= 300.0)
    if take_indices is None:
        take = keep
    else:
        take = np.asarray(take_indices, dtype=int)

    raw_all = np.column_stack([det[k] for k in TABULAR_COLS]).astype("float32")
    x_all = det["x_source"].astype("float32")
    y_all = det["y_source"].astype("float32")
    mag_all = np.nan_to_num(det["mag_auto"].astype("float32"), nan=99.0)
    fmax = np.maximum(det["flux_max"].astype("float32"), 1.0)
    bg = np.maximum(det["background"].astype("float32"), 1.0)
    area = np.maximum(det["isoarea"].astype("float32"), 1.0)
    conc = np.log1p(fmax / area)
    snr_proxy = fmax / np.sqrt(bg)
    base_all = np.column_stack([det[k].astype("float32") for k in PSF_COLS] + [conc, snr_proxy])

    # Reference pool: clean detections on plate (strictly inference-available)
    clean_pool = np.flatnonzero(
        (det["dist_edge"] >= 300.0) & (det["sextractor_flags"] == 0) & (det["isoarea"] >= 4.0) & np.isfinite(det["mag_auto"])
    )
    if len(clean_pool) < 20:
        clean_pool = keep
    spots_all = np.column_stack([x_all, y_all])

    z_feats = np.zeros((len(take), base_all.shape[1]), dtype="float32")
    local_density = np.zeros(len(take), dtype="float32")
    mag_take = mag_all[take]
    step = np.floor(mag_take / 0.5).astype(int)

    for s in np.unique(step):
        pos_w = np.flatnonzero(step == s)
        wanted = take[pos_w]
        mid = (s + 0.5) * 0.5
        pool = clean_pool[np.abs(mag_all[clean_pool] - mid) <= 0.75]
        if len(pool) < 12:
            pool = clean_pool
        k = min(32, len(pool))
        if k <= 1:
            continue
        dist, nbrs = cKDTree(spots_all[pool]).query(spots_all[wanted], k=k)
        nbr_idx = pool[nbrs]
        valid = dist > 40.0
        use = np.where(valid.sum(axis=1, keepdims=True) >= 5, valid, dist > 0)
        vals = base_all[nbr_idx]
        vals_m = np.where(use[:, :, None], vals, np.nan)
        med = np.nanmedian(vals_m, axis=1)
        mad = 1.4826 * np.nanmedian(np.abs(vals_m - med[:, None, :]), axis=1)
        mad = np.where(np.isfinite(mad) & (mad > 1e-4), mad, 1.0)
        z = np.clip((base_all[wanted] - med) / mad, -15.0, 15.0)
        z_feats[pos_w] = np.nan_to_num(z, nan=0.0)
        local_density[pos_w] = np.nan_to_num(np.nanmedian(np.where(use, dist, np.nan), axis=1), nan=0.0)

    raw_take = raw_all[take]
    psf_take = np.column_stack([raw_take, conc[take], snr_proxy[take], local_density, z_feats]).astype("float32")
    return raw_take, psf_take


if __name__ == "__main__":
    # Self-tests: singleton == batch parity, zero-MAD safety, subpixel centroid alignment
    rng = np.random.default_rng(0)
    x = rng.integers(10000, 40000, size=(37, 32, 32), dtype="uint16")
    x[0] = 25000  # zero-MAD constant cutout
    batched = normalize_patch(x)
    assert np.all(np.isfinite(batched)), "non-finite output on zero-MAD cutout"
    for i in (0, 1, 15, 36):
        single = normalize_patch(x[i])
        assert np.array_equal(single, batched[i]), f"parity mismatch at index {i}"

    # Subpixel alignment test: synthetic Gaussian centered at (x_src=40.35, y_src=50.72) -> 0-based (39.35, 49.72)
    yy, xx = np.mgrid[:100, :100].astype("float32")
    img = (30000.0 - 10000.0 * np.exp(-((xx - 39.35) ** 2 + (yy - 49.72) ** 2) / (2 * 2.2 ** 2))).astype("uint16")
    crop = subpixel_crop_32(img, 40.35, 50.72)
    sig = np.maximum(30000.0 - crop, 0.0)
    gy, gx = np.mgrid[:32, :32]
    cy = float((sig * gy).sum() / sig.sum())
    cx = float((sig * gx).sum() / sig.sum())
    assert abs(cx - 16.0) < 0.02 and abs(cy - 16.0) < 0.02, f"centroid off: ({cx:.3f}, {cy:.3f})"
    print(f"preprocessing.py self-tests PASSED (subpixel centroid=({cx:.4f}, {cy:.4f}), singleton==batch bit-exact)")

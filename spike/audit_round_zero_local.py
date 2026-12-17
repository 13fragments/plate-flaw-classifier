"""Round 0 local diagnostics on development and retired Bamberg fields (no new CNN training).

Checks:
1. Batch-dependent normalize() score drift and zero-MAD / bright-star bias.
2. Center-mask shortcut probe across isolation radii (all, 20", 60").
3. Label-pipeline defects: TAP overflow signs, reference-only vs image+reference labels,
   reference-plate astrometric screening, NaN/dropped magnitude bins.
4. End-to-end isolated candidate workload (including unlabeled OPEN detections) and
   20-90" astrometric-shift ring check on passed vs rejected flaws.
5. Field/plate/seed noise floor and upgraded baselines (APPLAUSE, frozen first/second,
   raw GBDT, and local-PSF-relative GBDT trained on train_a..h).
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from audit_test import isolated
from data_set import DATA, FEATURES, FLAW, STAR, fields, load_plate, normalize, star_weights
from label_detections import EDGE, MATCH, NEAR, OPEN, chord, plane, vectors
from screen_plates import CELL, FEWEST, LIMIT as SCREEN_LIMIT
from test_round_two import load_models
from train import ROUNDS, predict

EVAL_FIELDS = ("development", "test_cen", "test_dense", "test_sparse")
TRAIN_FIELDS = tuple(f"train_{c}" for c in ROUNDS["second"])
PSF_COLS = ("elongation", "flux_radius", "a_source", "b_source", "isoarea", "flux_max", "background")


def score_second(models, raw_patches, norm_fn=normalize):
    normed = norm_fn(raw_patches)
    return np.mean([predict(m, normed) for m in models], axis=0)


def normalize_fixed(patches, floor=1.0):
    p = patches.reshape(len(patches), -1).astype("float32")
    middle = np.median(p, axis=1, keepdims=True)
    noise = 1.4826 * np.median(np.abs(p - middle), axis=1, keepdims=True)
    noise = np.maximum(noise, floor)
    return np.clip(np.arcsinh((p - middle) / noise) * 16, -127, 127).astype("int8").reshape(patches.shape)


def check_normalization_drift(models, limit):
    """Measure score drift under plate-chunk, mixed-203, and singleton normalization."""
    rng = np.random.default_rng(20261217)
    samples, plate_scores, zero_mad_total, total_cuts = [], [], 0, 0
    bright_ratios, faint_ratios = [], []
    mask = np.ones((32, 32), bool)
    mask[6:26, 6:26] = False  # 6-px border annulus

    for name in EVAL_FIELDS:
        for plate in fields()[name]["images"]:
            raw = np.load(DATA / "patches" / f"{plate}.npy", mmap_mode="r")
            idx = np.load(DATA / "patches" / f"{plate}_index.npy")
            d = np.load(DATA / "detections" / f"{plate}.npz")
            mag = d["mag_auto"][idx]
            total_cuts += len(raw)
            # Check zero-MAD across full plate in chunks
            for i in range(0, len(raw), 20000):
                ch = raw[i:i + 20000].reshape(-1, 1024).astype("float32")
                med = np.median(ch, axis=1, keepdims=True)
                mad = 1.4826 * np.median(np.abs(ch - med), axis=1)
                zero_mad_total += int((mad == 0).sum())
            if name == "development":
                take = rng.choice(len(raw), min(350, len(raw)), replace=False)
                cut = np.array(raw[take])
                samples.append(cut)
                # Score from plate-chunk saved scores
                saved = np.load(DATA / "scores" / f"{name}.npz")[f"second_{plate}"]
                plate_scores.append(saved[take])
                # Border vs full-patch MAD bias
                flat = cut.reshape(len(cut), -1).astype("float32")
                full_mad = 1.4826 * np.median(np.abs(flat - np.median(flat, axis=1, keepdims=True)), axis=1)
                bord = cut[:, mask].astype("float32")
                bord_mad = 1.4826 * np.median(np.abs(bord - np.median(bord, axis=1, keepdims=True)), axis=1)
                ratio = full_mad / np.maximum(bord_mad, 1.0)
                m = mag[take]
                bright_ratios.extend(ratio[m < 8.5].tolist())
                faint_ratios.extend(ratio[m > 10.5].tolist())

    cuts = np.concatenate(samples)
    s_plate = np.concatenate(plate_scores)
    # Mixed batches of 203 (as in test_asteroids.py)
    perm = rng.permutation(len(cuts))
    s_batch203 = np.empty(len(cuts), dtype="float32")
    for i in range(0, len(cuts), 203):
        sel = perm[i:i + 203]
        s_batch203[sel] = score_second(models, cuts[sel], normalize)
    # Singleton with safe positive floor=1.0 (raw normalize on 1 cutout is identical when mad>0)
    s_single = score_second(models, cuts, lambda x: normalize_fixed(x, floor=1.0))

    def diff_stats(a, b):
        diff = np.abs(a - b)
        flips = (a >= limit) != (b >= limit)
        return {
            "mean_abs_diff": round(float(diff.mean()), 4),
            "p95_abs_diff": round(float(np.percentile(diff, 95)), 4),
            "p99_abs_diff": round(float(np.percentile(diff, 99)), 4),
            "max_abs_diff": round(float(diff.max()), 4),
            "decision_flips": int(flips.sum()),
            "flip_rate": round(float(flips.mean()), 4),
        }

    return {
        "total_cutouts_checked": total_cuts,
        "zero_mad_cutouts": zero_mad_total,
        "sample_size": int(len(cuts)),
        "plate_vs_batch203": diff_stats(s_plate, s_batch203),
        "plate_vs_singleton": diff_stats(s_plate, s_single),
        "batch203_vs_singleton": diff_stats(s_batch203, s_single),
        "full_to_border_mad_ratio": {
            "bright_mag_lt_8.5": {"n": len(bright_ratios), "median": round(float(np.median(bright_ratios)), 3), "p90": round(float(np.percentile(bright_ratios, 90)), 3)} if bright_ratios else {},
            "faint_mag_gt_10.5": {"n": len(faint_ratios), "median": round(float(np.median(faint_ratios)), 3), "p90": round(float(np.percentile(faint_ratios, 90)), 3)} if faint_ratios else {},
        },
    }


def isolated_radius(p, tree, arcsec):
    d = np.load(DATA / "detections" / f"{p['plate']}.npz")
    every, here = cKDTree(vectors(d["ra"], d["dec"])), vectors(p["ra"], p["dec"])
    same = np.array([len(x) for x in every.query_ball_point(here, chord(arcsec))]) == 1
    return same & (np.array([len(x) for x in tree.query_ball_point(here, chord(arcsec))]) <= 1)


def check_center_mask_shortcut(models):
    """Test whether frozen second separates stars from flaws when the central object is masked."""
    rng = np.random.default_rng(20261217)
    yy, xx = np.ogrid[:32, :32]
    rr = np.hypot(xx - 15.5, yy - 15.5)
    border = rr >= 11.0
    out = {}

    for name in EVAL_FIELDS:
        gaia = np.load(DATA / f"gaia_{name}.npz")
        tree = cKDTree(vectors(gaia["ra"], gaia["dec"]))
        buckets = {k: ([], []) for k in ("all", "iso_20", "iso_60")}
        for plate in fields()[name]["images"]:
            p = load_plate(plate, images=False)
            raw = np.load(DATA / "patches" / f"{plate}.npy", mmap_mode="r")
            iso20 = isolated_radius(p, tree, 20.0)
            iso60 = isolated_radius(p, tree, 60.0)
            for tag, mask in (("all", np.ones(len(p["label"]), bool)), ("iso_20", iso20), ("iso_60", iso60)):
                sub = {**p, "label": np.where(mask, p["label"], -1)}
                weight, usable = star_weights(sub)
                if not usable.any() or not (weight > 0).any():
                    continue
                flaws = np.flatnonzero(usable)
                n = min(len(flaws), 150)
                flaws = rng.choice(flaws, n, replace=False)
                stars = rng.choice(len(weight), min(n, int((weight > 0).sum())), replace=False, p=weight / weight.sum())
                take = np.concatenate([stars, flaws])
                buckets[tag][0].append(np.array(raw[take]))
                buckets[tag][1].append(sub["label"][take])

        out[name] = {}
        for tag, (imgs, lbls) in buckets.items():
            x = np.concatenate(imgs)
            y = np.concatenate(lbls)
            norm = normalize_fixed(x, floor=1.0)
            med_border = np.median(norm[:, border], axis=1).astype("int8")
            s_raw = np.mean([predict(m, norm) for m in models], axis=0)
            aucs = {"n": int(len(y)), "raw_auc": round(float(roc_auc_score(y, s_raw)), 4)}
            for rad in (6, 9):
                masked = norm.copy()
                masked[:, rr <= rad] = med_border[:, None]
                s_m = np.mean([predict(m, masked) for m in models], axis=0)
                aucs[f"masked_r{rad}_auc"] = round(float(roc_auc_score(y, s_m)), 4)
            out[name][tag] = aucs
    return out


def audit_label_pipeline():
    """Audit TAP overflow signs, reference-only vs image+reference labels, reference astrometry, and bin drops."""
    flds = fields()
    row_counts, nan_mag_total, total_img_dets, dropped_flaws, kept_flaws = [], 0, 0, 0, 0
    for name, f in flds.items():
        for plate in f["images"] + f["reference"]:
            d = np.load(DATA / "detections" / f"{plate}.npz")
            row_counts.append((int(len(d["ra"])), plate, name, plate in f["images"]))
            if plate in f["images"] and "mag_auto" in d:
                total_img_dets += len(d["mag_auto"])
                nan_mag_total += int(np.isnan(d["mag_auto"]).sum())
                if (DATA / "patches" / f"{plate}_index.npy").exists():
                    p = load_plate(plate, images=False)
                    _, usable = star_weights(p)
                    kept_flaws += int(usable.sum())
                    dropped_flaws += int((p["label"] == FLAW).sum() - usable.sum())

    row_counts.sort(reverse=True)
    # Recompute labels on EVAL_FIELDS using reference-only pool and screen reference plates
    ref_coupling, ref_screen, depth_audit = {}, {}, {}
    for name in EVAL_FIELDS:
        field = flds[name]
        center = (field["center"][0] * 15 + 0.4, field["center"][1])
        gaia = np.load(DATA / f"gaia_{name}.npz")
        sky = cKDTree(vectors(gaia["ra"], gaia["dec"]))
        bright = (gaia["g"] > 8.5) & (gaia["g"] < 10.5)
        bstar = vectors(gaia["ra"][bright], gaia["dec"][bright])
        bplace = np.floor(plane(bstar, center) / CELL).astype(int) + 50
        bcount = np.zeros((100, 100))
        np.add.at(bcount, tuple(bplace.T), 1)
        valid_cells = bcount >= FEWEST

        # Screen reference plates and measure their Gaia star counts (depth proxy)
        ref_plates = {p: np.load(DATA / "detections" / f"{p}.npz") for p in field["reference"]}
        ref_trees = {p: cKDTree(vectors(d["ra"], d["dec"])) for p, d in ref_plates.items()}
        ref_boxes = {p: np.percentile(plane(vectors(d["ra"], d["dec"]), center), (0.2, 99.8), axis=0) for p, d in ref_plates.items()}
        bad_refs, ref_good_fracs, ref_counts = [], [], []
        for p, d in ref_plates.items():
            here = vectors(d["ra"], d["dec"])
            found = ref_trees[p].query(bstar, distance_upper_bound=chord(MATCH))[0] < chord(MATCH)
            hit = np.zeros((100, 100))
            np.add.at(hit, tuple(bplace[found].T), 1)
            frac = float((hit[valid_cells] >= SCREEN_LIMIT * bcount[valid_cells]).mean()) if valid_cells.any() else 0.0
            ref_good_fracs.append(frac)
            ref_counts.append(len(d["ra"]))
            if frac < 0.5:
                bad_refs.append((p, round(frac, 2), len(d["ra"])))
        ref_screen[name] = {
            "reference_plates": len(ref_plates),
            "bad_ref_lt_50pct_cells": len(bad_refs),
            "examples": bad_refs[:5],
            "median_good_cell_share": round(float(np.median(ref_good_fracs)), 3),
        }

        # Compare original (images+reference) vs reference-only labels (before astrometric screen)
        flips = {"star_to_open": 0, "open_to_star": 0, "flaw_to_open": 0, "open_to_flaw": 0, "star_orig": 0, "flaw_orig": 0}
        shallower_shares = []
        for p in field["images"]:
            d = np.load(DATA / "detections" / f"{p}.npz")
            orig = np.load(DATA / "detections" / f"{p}_label.npz")["label_before_screen"]
            shallower_shares.append(float(np.mean(np.array(ref_counts) < 0.7 * len(d["ra"]))))
            here = vectors(d["ra"], d["dec"])
            flat = plane(here, center)
            cover, match, near = (np.zeros(len(here), int) for _ in range(3))
            for q in field["reference"]:
                inside = np.all((flat > ref_boxes[q][0]) & (flat < ref_boxes[q][1]), axis=1)
                dist = ref_trees[q].query(here, distance_upper_bound=chord(NEAR))[0]
                cover += inside
                match += inside & (dist < chord(MATCH))
                near += inside & (dist < chord(NEAR))
            star_d = sky.query(here, distance_upper_bound=chord(NEAR))[0]
            ref_only = np.full(len(here), OPEN)
            usable = (cover >= 10) & (d["dist_edge"] >= EDGE)
            ref_only[usable & (star_d < chord(MATCH)) & (match >= 0.3 * cover)] = STAR
            ref_only[usable & (star_d >= chord(NEAR)) & (near == 0)] = FLAW
            flips["star_orig"] += int((orig == STAR).sum())
            flips["flaw_orig"] += int((orig == FLAW).sum())
            flips["star_to_open"] += int(((orig == STAR) & (ref_only != STAR)).sum())
            flips["open_to_star"] += int(((orig != STAR) & (ref_only == STAR)).sum())
            flips["flaw_to_open"] += int(((orig == FLAW) & (ref_only != FLAW)).sum())
            flips["open_to_flaw"] += int(((orig != FLAW) & (ref_only == FLAW)).sum())
        ref_coupling[name] = flips
        depth_audit[name] = {"mean_share_refs_lt_70pct_source_count": round(float(np.mean(shallower_shares)), 3)}

    return {
        "max_detection_rows_top10": row_counts[:10],
        "nan_mag_auto_in_images": nan_mag_total,
        "total_image_detections": total_img_dets,
        "flaws_dropped_by_20star_bin_rule": dropped_flaws,
        "flaws_kept_by_bin_rule": kept_flaws,
        "reference_plate_screen": ref_screen,
        "reference_only_vs_original_label_flips": ref_coupling,
        "reference_depth_proxy": depth_audit,
    }


def audit_workload_and_shifts(limits):
    """Measure total isolated non-Gaia candidate workload (FLAW + OPEN) and astrometric shift rings."""
    workload, shifts = {}, {}
    for name in EVAL_FIELDS:
        gaia = np.load(DATA / f"gaia_{name}.npz")
        saved = np.load(DATA / "scores" / f"{name}.npz")
        tree = cKDTree(vectors(gaia["ra"], gaia["dec"]))
        rings = {"passed": [], "rejected": [], "shifted": []}
        totals = {k: 0 for k in ("iso_no_gaia_total", "iso_flaw_labeled", "iso_open_no_gaia",
                                  "app09_all", "app90_all", "first_all", "second_all",
                                  "app09_flaw", "app90_flaw", "first_flaw", "second_flaw")}
        for plate in fields()[name]["images"]:
            p = load_plate(plate, images=False)
            iso = isolated(p, tree)
            spots = vectors(p["ra"], p["dec"])
            gdist = tree.query(spots, distance_upper_bound=chord(NEAR))[0]
            no_gaia = iso & ~np.isfinite(gdist)
            flaw_m = no_gaia & (p["label"] == FLAW)
            open_m = no_gaia & (p["label"] == OPEN)
            s_app = p["score"]
            s_first = saved[f"first_{plate}"]
            s_sec = saved[f"second_{plate}"]
            totals["iso_no_gaia_total"] += int(no_gaia.sum())
            totals["iso_flaw_labeled"] += int(flaw_m.sum())
            totals["iso_open_no_gaia"] += int(open_m.sum())
            for tag, mask in (("all", no_gaia), ("flaw", flaw_m)):
                totals[f"app09_{tag}"] += int((mask & (s_app >= limits["filter_usual"])).sum())
                totals[f"app90_{tag}"] += int((mask & (s_app >= limits["filter"])).sum())
                totals[f"first_{tag}"] += int((mask & (s_first >= limits["first"])).sum())
                totals[f"second_{tag}"] += int((mask & (s_sec >= limits["second"])).sum())

            # Astrometric shift ring (20-40" and 20-90" to bright Gaia < 90th pct star mag)
            faint = np.load(DATA / "detections" / f"{plate}_label.npz")["gaia_g"]
            cutoff = np.nanpercentile(faint, 90) if np.isfinite(faint).any() else 13.0
            bright = gaia["g"] < cutoff
            btree = cKDTree(vectors(gaia["ra"][bright], gaia["dec"][bright]))
            p_iso = {**p, "label": np.where(iso, p["label"], -1)}
            usable = star_weights(p_iso)[1]
            if not usable.any():
                continue
            good = s_sec >= limits["second"]
            to_arcsec = lambda v: np.degrees(2 * np.arcsin(np.clip(btree.query(v)[0] / 2, 0, 1))) * 3600
            for key, v in (("passed", spots[usable & good]), ("rejected", spots[usable & ~good]), ("shifted", vectors(p["ra"][usable], p["dec"][usable] + 0.1))):
                if len(v):
                    rings[key].append(to_arcsec(v))

        totals["second_vs_app09_all_ratio"] = round(totals["second_all"] / max(totals["app09_all"], 1), 3)
        totals["second_vs_app90_all_ratio"] = round(totals["second_all"] / max(totals["app90_all"], 1), 3)
        totals["second_vs_app09_flaw_ratio"] = round(totals["second_flaw"] / max(totals["app09_flaw"], 1), 3)
        workload[name] = totals

        sh = {}
        for key, arrs in rings.items():
            s = np.concatenate(arrs) if arrs else np.empty(0)
            sh[key] = {
                "n": int(len(s)),
                "ring_20_40": round(float(np.mean((s >= 20) & (s < 40))), 4) if len(s) else None,
                "ring_40_60": round(float(np.mean((s >= 40) & (s < 60))), 4) if len(s) else None,
                "ring_60_90": round(float(np.mean((s >= 60) & (s < 90))), 4) if len(s) else None,
            }
        shifts[name] = sh
    return {"workload": workload, "astrometric_shift_rings": shifts}


def local_psf_features(plate):
    """Compute strictly inference-available local stellar-locus residuals (no labels/Gaia)."""
    idx = np.load(DATA / "patches" / f"{plate}_index.npy")
    d = np.load(DATA / "detections" / f"{plate}.npz")
    raw = np.column_stack([d[k][idx] for k in FEATURES]).astype("float32")
    x, y = d["x_source"][idx].astype("float32"), d["y_source"][idx].astype("float32")
    mag = np.nan_to_num(d["mag_auto"][idx].astype("float32"), nan=99.0)
    spots = np.column_stack([x, y])
    # Derived concentration & SNR proxies
    fmax = np.maximum(d["flux_max"][idx].astype("float32"), 1.0)
    bg = np.maximum(d["background"][idx].astype("float32"), 1.0)
    area = np.maximum(d["isoarea"][idx].astype("float32"), 1.0)
    frad = np.maximum(d["flux_radius"][idx].astype("float32"), 0.1)
    conc = np.log1p(fmax / area)
    snr_proxy = fmax / np.sqrt(bg)
    base = np.column_stack([d[k][idx].astype("float32") for k in PSF_COLS] + [conc, snr_proxy])
    n = len(idx)
    z_feats = np.zeros((n, base.shape[1]), dtype="float32")
    local_density = np.zeros(n, dtype="float32")
    step = np.floor(mag / 0.5).astype(int)

    for s in np.unique(step):
        wanted = np.flatnonzero(step == s)
        mid = (s + 0.5) * 0.5
        pool = np.flatnonzero(np.abs(mag - mid) <= 0.75)
        if len(pool) < 10:
            pool = np.arange(n)
        k = min(32, len(pool))
        dist, nbrs = cKDTree(spots[pool]).query(spots[wanted], k=k)
        if k == 1:
            continue
        # Exclude self / overlapping (< 40 px) where possible
        nbr_idx = pool[nbrs]
        # Vectorized median and MAD across up to 24 valid neighbors (>40 px)
        valid = dist > 40.0
        # Fallback if fewer than 5 valid
        use = np.where(valid.sum(axis=1, keepdims=True) >= 5, valid, dist > 0)
        vals = base[nbr_idx]  # (W, k, C)
        vals_masked = np.where(use[:, :, None], vals, np.nan)
        med = np.nanmedian(vals_masked, axis=1)
        mad = 1.4826 * np.nanmedian(np.abs(vals_masked - med[:, None, :]), axis=1)
        mad = np.where(np.isfinite(mad) & (mad > 1e-4), mad, 1.0)
        z = np.clip((base[wanted] - med) / mad, -15.0, 15.0)
        z_feats[wanted] = np.nan_to_num(z, nan=0.0)
        local_density[wanted] = np.nanmedian(np.where(use, dist, np.nan), axis=1)

    return raw, np.column_stack([raw, conc, snr_proxy, local_density, z_feats]).astype("float32")


def run_baselines_and_noise_floor(limits):
    """Train raw and local-PSF-relative GBDT on train_a..h and evaluate alongside frozen models on EVAL_FIELDS."""
    rng = np.random.default_rng(0)
    x_raw_tr, x_psf_tr, y_tr = [], [], []
    for name in TRAIN_FIELDS:
        gaia = np.load(DATA / f"gaia_{name}.npz")
        tree = cKDTree(vectors(gaia["ra"], gaia["dec"]))
        for plate in fields()[name]["images"]:
            p = load_plate(plate, images=False)
            p["label"] = np.where(isolated(p, tree), p["label"], -1)
            weight, usable = star_weights(p)
            if not usable.any() or not (weight > 0).any():
                continue
            flaw = np.flatnonzero(usable)
            flaw = rng.choice(flaw, min(len(flaw), 8000), replace=False)
            star = rng.choice(len(weight), min(len(flaw), int((weight > 0).sum())), replace=False, p=weight / weight.sum())
            take = np.concatenate([star, flaw])
            raw_f, psf_f = local_psf_features(plate)
            x_raw_tr.append(raw_f[take])
            x_psf_tr.append(psf_f[take])
            y_tr.append(p["label"][take])

    x_raw_tr = np.concatenate(x_raw_tr)
    x_psf_tr = np.concatenate(x_psf_tr)
    y_tr = np.concatenate(y_tr)
    gbdt_raw = HistGradientBoostingClassifier(random_state=0, max_iter=300).fit(x_raw_tr, y_tr)
    gbdt_psf = HistGradientBoostingClassifier(random_state=0, max_iter=300).fit(x_psf_tr, y_tr)

    # Collect per-field scores on EVAL_FIELDS
    field_data = {}
    for name in EVAL_FIELDS:
        gaia = np.load(DATA / f"gaia_{name}.npz")
        saved = np.load(DATA / "scores" / f"{name}.npz")
        tree = cKDTree(vectors(gaia["ra"], gaia["dec"]))
        plates = []
        for plate in fields()[name]["images"]:
            p = load_plate(plate, images=False)
            iso = isolated(p, tree)
            p["label"] = np.where(iso, p["label"], -1)
            weight, usable = star_weights(p)
            if not usable.any():
                continue
            raw_f, psf_f = local_psf_features(plate)
            sc = {
                "applause": p["score"],
                "first": saved[f"first_{plate}"],
                "second": saved[f"second_{plate}"],
                "second_seed_0": saved[f"second_seed_0_{plate}"],
                "second_seed_1": saved[f"second_seed_1_{plate}"],
                "second_seed_2": saved[f"second_seed_2_{plate}"],
                "gbdt_raw_iso": gbdt_raw.decision_function(raw_f),
                "gbdt_local_psf": gbdt_psf.decision_function(psf_f),
            }
            plates.append({"plate": plate, "weight": weight, "usable": usable, "scores": sc})
        field_data[name] = plates

    def cal_threshold(plates, model, keep=0.9):
        w = np.concatenate([p["weight"] for p in plates])
        s = np.concatenate([p["scores"][model] for p in plates])
        order = np.argsort(-s)
        return float(s[order][min(np.searchsorted(np.cumsum(w[order]) / w.sum(), keep), len(s) - 1)])

    def eval_at_thresh(plates, model, thresh):
        w = np.concatenate([p["weight"] for p in plates])
        u = np.concatenate([p["usable"] for p in plates])
        s = np.concatenate([p["scores"][model] for p in plates])
        passed = s >= thresh
        # Also compute paired bootstrap CI for flaw pass rate across plates
        per_p = np.array([[int((p["usable"] & (p["scores"][model] >= thresh)).sum()), int(p["usable"].sum())] for p in plates])
        b_rng = np.random.default_rng(0)
        draws = b_rng.integers(0, len(plates), (2000, len(plates)))
        rates = per_p[draws].sum(1)[:, 0] / np.maximum(per_p[draws].sum(1)[:, 1], 1)
        # Matched-recall FPR (exact 90% on this field) for calibration-free ranking check
        order = np.argsort(-s)
        t90_here = float(s[order][min(np.searchsorted(np.cumsum(w[order]) / w.sum(), 0.9), len(s) - 1)])
        t95_here = float(s[order][min(np.searchsorted(np.cumsum(w[order]) / w.sum(), 0.95), len(s) - 1)])
        return {
            "stars_kept": round(float(np.average(passed, weights=w)), 4),
            "flaws_passed": int((u & passed).sum()),
            "flaws_total": int(u.sum()),
            "flaw_pass_rate": round(float((u & passed).sum() / u.sum()), 4),
            "flaw_rate_ci95_by_plate": [round(float(x), 4) for x in np.percentile(rates, (2.5, 97.5))],
            "flaw_pass_rate_at_exact_90": round(float((u & (s >= t90_here)).sum() / u.sum()), 4),
            "flaw_pass_rate_at_exact_95": round(float((u & (s >= t95_here)).sum() / u.sum()), 4),
        }

    model_names = ("applause", "first", "second", "second_seed_0", "second_seed_1", "second_seed_2", "gbdt_raw_iso", "gbdt_local_psf")
    dev_thresh = {m: cal_threshold(field_data["development"], m, 0.9) for m in model_names}
    dev_thresh["applause_09"] = 0.9

    results = {"train_rows_isolated": int(len(y_tr)), "dev90_thresholds": {k: round(v, 6) for k, v in dev_thresh.items()}, "by_field": {}}
    for name in EVAL_FIELDS:
        results["by_field"][name] = {}
        for m in model_names:
            results["by_field"][name][m] = eval_at_thresh(field_data[name], m, dev_thresh[m])
        results["by_field"][name]["applause_09"] = eval_at_thresh(field_data[name], "applause", 0.9)

    # Seed spread summary across fields (exact 90% and dev-calibrated 90%)
    seed_spread = {}
    for name in EVAL_FIELDS:
        vals_exact = [results["by_field"][name][f"second_seed_{i}"]["flaw_pass_rate_at_exact_90"] for i in range(3)]
        vals_dev = [results["by_field"][name][f"second_seed_{i}"]["flaw_pass_rate"] for i in range(3)]
        seed_spread[name] = {
            "exact90_range": round(max(vals_exact) - min(vals_exact), 4),
            "exact90_rel_spread": round((max(vals_exact) - min(vals_exact)) / max(np.mean(vals_exact), 1e-6), 4),
            "dev90_range": round(max(vals_dev) - min(vals_dev), 4),
            "ensemble_vs_seed_mean_exact90": round(results["by_field"][name]["second"]["flaw_pass_rate_at_exact_90"] - float(np.mean(vals_exact)), 4),
        }
    results["seed_spread"] = seed_spread

    # Plate-level calibration check: what if each plate uses its own 10th percentile of bright-star-like scores?
    # Purely diagnostic: check upper bound from per-plate threshold at 90% of that plate's weighted stars
    plate_cal = {}
    for name in EVAL_FIELDS:
        passed_global, passed_per_plate, total_flaws = 0, 0, 0
        for p in field_data[name]:
            w, u, s = p["weight"], p["usable"], p["scores"]["second"]
            order = np.argsort(-s)
            t_p = float(s[order][min(np.searchsorted(np.cumsum(w[order]) / w.sum(), 0.9), len(s) - 1)])
            passed_global += int((u & (s >= dev_thresh["second"])).sum())
            passed_per_plate += int((u & (s >= t_p)).sum())
            total_flaws += int(u.sum())
        plate_cal[name] = {
            "flaws_total": total_flaws,
            "global_dev90_passed": passed_global,
            "oracle_per_plate_90_passed": passed_per_plate,
            "oracle_vs_global_ratio": round(passed_per_plate / max(passed_global, 1), 3),
        }
    results["oracle_per_plate_calibration_bound"] = plate_cal
    return results


if __name__ == "__main__":
    t0 = time.time()
    torch.set_num_threads(4)
    limits = json.loads((Path(__file__).parent / "results" / "limits.json").read_text())["limits"]
    models = load_models("second")

    out = {}
    print("[1/5] Normalization drift...", flush=True)
    out["normalization_drift"] = check_normalization_drift(models, limits["second"])
    print(" ", json.dumps(out["normalization_drift"]), flush=True)

    print("[2/5] Center-mask shortcut probe...", flush=True)
    out["center_mask_shortcut"] = check_center_mask_shortcut(models)
    print(" ", json.dumps(out["center_mask_shortcut"]), flush=True)

    print("[3/5] Label-pipeline audit...", flush=True)
    out["label_pipeline_audit"] = audit_label_pipeline()
    print("  max rows top 5:", out["label_pipeline_audit"]["max_detection_rows_top10"][:5], flush=True)
    print("  nan mag_auto:", out["label_pipeline_audit"]["nan_mag_auto_in_images"], "dropped flaws:", out["label_pipeline_audit"]["flaws_dropped_by_20star_bin_rule"], flush=True)
    print("  ref screen:", json.dumps(out["label_pipeline_audit"]["reference_plate_screen"]), flush=True)
    print("  ref coupling:", json.dumps(out["label_pipeline_audit"]["reference_only_vs_original_label_flips"]), flush=True)

    print("[4/5] End-to-end workload & astrometric shift rings...", flush=True)
    out["workload_and_shifts"] = audit_workload_and_shifts(limits)
    print("  workload:", json.dumps(out["workload_and_shifts"]["workload"]), flush=True)
    print("  shifts:", json.dumps(out["workload_and_shifts"]["astrometric_shift_rings"]), flush=True)

    print("[5/5] Noise floor & upgraded baselines (including local-PSF GBDT)...", flush=True)
    out["baselines_and_noise_floor"] = run_baselines_and_noise_floor(limits)
    for name in EVAL_FIELDS:
        row = {m: (v["stars_kept"], v["flaw_pass_rate"], v["flaw_pass_rate_at_exact_90"]) for m, v in out["baselines_and_noise_floor"]["by_field"][name].items() if not m.startswith("second_seed")}
        print(f"  {name}: {row}", flush=True)
    print("  seed spread:", json.dumps(out["baselines_and_noise_floor"]["seed_spread"]), flush=True)
    print("  oracle per-plate cal:", json.dumps(out["baselines_and_noise_floor"]["oracle_per_plate_calibration_bound"]), flush=True)

    out["elapsed_seconds"] = round(time.time() - t0, 1)
    dest = Path(__file__).parent / "results" / "audit_round_zero_local.json"
    dest.write_text(json.dumps(out, indent=1))
    print(f"Done in {out['elapsed_seconds']} s -> {dest}", flush=True)

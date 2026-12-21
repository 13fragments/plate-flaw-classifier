"""Phase 3 Confirmation C: zero-shot cross-telescope transfer on Hamburg 110/111 direct plates.

Selects 8 mutually disjoint (>= 8.5 deg) well-covered single-exposure prism-free Hamburg fields
from archives 110 and 111, applies Decision 2A (per-plate clean-star quantile brightness bins
only if clean median mag_auto shifts > 1.0 mag from Bamberg's 10.0 center), and evaluates
zero-shot transfer of phase2_plate_aware vs APPLAUSE, local-PSF GBDT, frozen second, and phase1_full.
"""
import gc
import json
import random
import shutil
import time
from collections import Counter, defaultdict
from math import asin, cos, degrees, radians, sin
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from build_phase1_data import (
    fetch_gaia_field,
    fetch_plate_det,
    score_frozen_full_plate,
    select_compact_rows,
    tap_query_ok,
)
from cut_patches import EDGE, HALF, read_scan
from data_set import FLAW, STAR
from eval_phase1 import RESULTS_DIR, load_eval_fields, load_phase1_models, train_tabular_baselines
from eval_phase2 import attach_all_scores, load_phase2_models
from label_detections import MATCH, NEAR, OPEN, chord, plane, vectors
from preprocessing import (
    build_plate_psf_grid,
    choose_plate_mag_edges,
    compute_local_psf_features,
    normalize_patch_i8,
    plate_grid_coords,
)
from run_confirm_a_bamberg import eval_split_fixed_and_matched, load_dev_thresholds
from test_round_two import load_models as load_legacy_models
from train_phase1 import OUT_ROOT
from train_phase2 import load_phase2_fields

SEED = 20261217
N_FIELDS = 8
MIN_FIELD_SEP_DEG = 8.5
CLUSTER_RAD_DEG = 3.0
MAX_IMG_PLATES = 8
MAX_REF_PLATES = 20
HB_CELL = 0.75  # Proportional to Hamburg 8-deg FOV (vs 1.5 deg on 14-deg Bamberg)


def screen_hamburg_cells(d, bstar, bflat, bplace, center):
    """Strict 80%-match astrometric grid scaled for Hamburg 8-deg (incl. circular Schmidt) plates."""
    here = vectors(d["ra"], d["dec"])
    box = np.percentile(plane(here, center), (5.0, 95.0), axis=0)
    in_box = np.all((bflat > box[0]) & (bflat < box[1]), axis=1)
    if not in_box.any():
        return np.zeros((100, 100), bool), 0.0
    found = cKDTree(here).query(bstar[in_box], distance_upper_bound=chord(MATCH))[0] < chord(MATCH)
    cnt, hit = np.zeros((100, 100)), np.zeros((100, 100))
    np.add.at(cnt, tuple(bplace[in_box].T), 1)
    np.add.at(hit, tuple(bplace[in_box][found].T), 1)
    good = (cnt >= 10) & (hit >= 0.80 * cnt)
    valid = cnt >= 10
    frac = float(good[valid].mean()) if valid.any() else 0.0
    return good, frac


def label_hamburg_plate(d, ref_trees, ref_boxes, sky_tree, bstar, bflat, bplace, center):
    here = vectors(d["ra"], d["dec"])
    flat = plane(here, center)
    cover, match, near = (np.zeros(len(here), int) for _ in range(3))
    for q, rtree in ref_trees.items():
        box = ref_boxes[q]
        inside = np.all((flat > box[0]) & (flat < box[1]), axis=1)
        dist = rtree.query(here, distance_upper_bound=chord(NEAR))[0]
        cover += inside
        match += inside & (dist < chord(MATCH))
        near += inside & (dist < chord(NEAR))

    star_d = sky_tree.query(here, distance_upper_bound=chord(NEAR))[0]
    label = np.full(len(here), OPEN, dtype="int8")
    usable = (cover >= 10) & (d["dist_edge"] >= EDGE) & np.isfinite(d["mag_auto"])
    label[usable & (star_d < chord(MATCH)) & (match >= 0.3 * cover)] = STAR
    label[usable & (star_d >= chord(NEAR)) & (near == 0)] = FLAW

    good_grid, good_frac = screen_hamburg_cells(d, bstar, bflat, bplace, center)
    cell_xy = np.clip(np.floor(flat / HB_CELL).astype(int) + 50, 0, 99)
    in_good = good_grid[tuple(cell_xy.T)]
    label = np.where(in_good, label, OPEN).astype("int8")

    every = cKDTree(here)
    iso20 = (np.array([len(x) for x in every.query_ball_point(here, chord(20.0))]) == 1) & (
        np.array([len(x) for x in sky_tree.query_ball_point(here, chord(20.0))]) <= 1
    )
    iso60 = (np.array([len(x) for x in every.query_ball_point(here, chord(60.0))]) == 1) & (
        np.array([len(x) for x in sky_tree.query_ball_point(here, chord(60.0))]) <= 1
    )
    return label, iso20, iso60, in_good, cover, near, good_frac


def ang_sep_deg(ra1, dec1, ra2, dec2):
    a1, d1, a2, d2 = map(radians, (ra1, dec1, ra2, dec2))
    x = sin((d2 - d1) / 2) ** 2 + cos(d1) * cos(d2) * sin((a2 - a1) / 2) ** 2
    return degrees(2 * asin(min(1.0, x ** 0.5)))


def galactic_latitude(ra_deg, dec_deg):
    ra, dec = radians(ra_deg), radians(dec_deg)
    ra_g, dec_g = radians(192.85948), radians(27.12825)
    return degrees(asin(sin(dec) * sin(dec_g) + cos(dec) * cos(dec_g) * cos(ra - ra_g)))


def freeze_hamburg_manifest():
    mpath = Path(__file__).parent / "inputs" / "confirm_c_hamburg_fields.json"
    if mpath.exists():
        return json.loads(mpath.read_text())["fields"]

    plates = []
    for arch in (110, 111):
        p_rows = tap_query_ok(f"SELECT plate_id, prism, grating, numexp FROM applause_dr4.plate WHERE archive_id={arch}")
        direct = {r[0] for r in p_rows if (r[1] in ("", None)) and (r[2] in ("", None)) and (r[3] in ("1", "1.0", "", None))}
        e_rows = tap_query_ok(f"SELECT plate_id, exptime FROM applause_dr4.exposure WHERE archive_id={arch}")
        ecnt = Counter(r[0] for r in e_rows)
        expt_map = {r[0]: float(r[1]) for r in e_rows if r[1]}
        s_rows = tap_query_ok(
            f"SELECT plate_id, process_id, scan_id, ra_icrs, dec_icrs, pixel_scale, num_gaia_edr3 "
            f"FROM applause_dr4.solution WHERE archive_id={arch} AND solution_num=1"
        )
        sol = {}
        for r in s_rows:
            if r[0] not in sol or int(r[1]) > int(sol[r[0]][1]):
                sol[r[0]] = r
        for pid, sr in sol.items():
            if pid not in direct or ecnt[pid] != 1 or not (sr[3] and sr[4]):
                continue
            expt = expt_map.get(pid, 0.0)
            if expt <= 0:
                continue
            plates.append({
                "plate": pid, "archive": arch, "scan_id": int(sr[2]),
                "ra": float(sr[3]), "dec": float(sr[4]),
                "scale": float(sr[5]) if sr[5] else 3.50,
                "exptime": expt, "n_gaia": int(sr[6]) if sr[6] else 0,
            })

    # Greedy disjoint >= 8.5 deg densest Hamburg clusters (radius 3.0 deg around plate center)
    remaining = list(plates)
    selected_fields = []
    while len(selected_fields) < N_FIELDS and remaining:
        best_center, best_members = None, []
        for cand in remaining:
            if any(ang_sep_deg(cand["ra"], cand["dec"], f["ra"], f["dec"]) < MIN_FIELD_SEP_DEG for f in selected_fields):
                continue
            members = [p for p in remaining if ang_sep_deg(cand["ra"], cand["dec"], p["ra"], p["dec"]) <= CLUSTER_RAD_DEG]
            if len(members) > len(best_members):
                best_center, best_members = cand, members
        if len(best_members) < 16:
            break
        ra_c = float(np.median([p["ra"] for p in best_members]))
        dec_c = float(np.median([p["dec"] for p in best_members]))
        fname = f"hb_{len(selected_fields)+1:02d}_r{int(round(ra_c)):03d}_d{int(round(dec_c)):+03d}".replace("+", "p").replace("-", "m")
        selected_fields.append({
            "name": fname,
            "ra": round(ra_c, 3),
            "dec": round(dec_c, 3),
            "gal_b": round(galactic_latitude(ra_c, dec_c), 1),
            "n_plates": len(best_members),
            "by_archive": {str(a): sum(p["archive"] == a for p in best_members) for a in (110, 111)},
            "plates": sorted(best_members, key=lambda x: x["plate"]),
        })
        used_ids = {p["plate"] for p in best_members}
        remaining = [p for p in remaining if p["plate"] not in used_ids]

    payload = {"seed": SEED, "min_sep_deg": MIN_FIELD_SEP_DEG, "cluster_rad_deg": CLUSTER_RAD_DEG, "fields": selected_fields}
    mpath.write_text(json.dumps(payload, indent=1))
    print(f"Froze Confirm C Hamburg manifest -> {mpath} ({len(selected_fields)} fields):",
          [(f["name"], f["n_plates"], f["by_archive"]) for f in selected_fields], flush=True)
    return selected_fields


def build_hamburg_split(field_specs):
    out_dir = OUT_ROOT / "fields" / "sealed_confirm_c_hamburg"
    out_dir.mkdir(parents=True, exist_ok=True)
    models_first = load_legacy_models("first")
    models_second = load_legacy_models("second")
    rng = np.random.default_rng(SEED + 300)

    for spec in field_specs:
        free_mb = shutil.disk_usage(OUT_ROOT).free / 1e6
        if free_mb < 250:
            raise RuntimeError(f"Low disk on {OUT_ROOT}: {free_mb:.0f} MB free")
        name = spec["name"]
        target = out_dir / f"{name}.npz"
        if target.exists():
            print(f"[skip] confirm_c/{name} exists", flush=True)
            continue

        t0 = time.time()
        pool = list(spec["plates"])
        random.Random(f"{SEED}_hamburg_{name}").shuffle(pool)
        # Balance 110 and 111 among image candidates when both are present
        p110 = [p for p in pool if p["archive"] == 110]
        p111 = [p for p in pool if p["archive"] == 111]
        img_cands = []
        if p110 and p111:
            half = MAX_IMG_PLATES // 2
            img_cands = p110[:half + 1] + p111[:half + 1]
            rem_img = [p for p in pool if p["plate"] not in {x["plate"] for x in img_cands}]
            img_cands += rem_img[:max(0, (MAX_IMG_PLATES + 2) - len(img_cands))]
        else:
            img_cands = pool[:MAX_IMG_PLATES + 2]
        img_ids = {p["plate"] for p in img_cands}
        ref_cands = [p for p in pool if p["plate"] not in img_ids][:MAX_REF_PLATES + 10]
        # Ensure enough references when field only has ~18-24 plates
        if len(ref_cands) < 12 and len(pool) >= 16:
            n_img = max(4, len(pool) - 14)
            img_cands = pool[:n_img]
            img_ids = {p["plate"] for p in img_cands}
            ref_cands = [p for p in pool if p["plate"] not in img_ids]

        print(f"\n[confirm_c/{name}] center=({spec['ra']:.1f},{spec['dec']:+.1f}) gal_b={spec['gal_b']} img_cands={len(img_cands)} ref_cands={len(ref_cands)}", flush=True)
        # Reuse Gaia cache tiles (convert RA deg to hours for fetch_gaia_field)
        gaia = fetch_gaia_field(spec["ra"] / 15.0, spec["dec"])
        center = (spec["ra"], spec["dec"])
        sky_tree = cKDTree(vectors(gaia["ra"], gaia["dec"]))
        bright = (gaia["g"] > 8.5) & (gaia["g"] < 10.5)
        bstar = vectors(gaia["ra"][bright], gaia["dec"][bright])
        bflat = plane(bstar, center)
        bplace = np.clip(np.floor(bflat / HB_CELL).astype(int) + 50, 0, 99)

        # Single-threaded polite TAP fetches to avoid saturating APPLAUSE Postgres connections
        ref_dets = [(p["plate"], fetch_plate_det(p["plate"], False)) for p in ref_cands]
        ref_trees, ref_boxes = {}, {}
        for rp, rd in ref_dets:
            if rd is None:
                continue
            _, frac = screen_hamburg_cells(rd, bstar, bflat, bplace, center)
            if frac >= 0.55:
                rv = vectors(rd["ra"], rd["dec"])
                ref_trees[rp] = cKDTree(rv)
                ref_boxes[rp] = np.percentile(plane(rv, center), (0.2, 99.8), axis=0)
                if len(ref_trees) >= MAX_REF_PLATES:
                    break
        if len(ref_trees) < 12:
            for rp, rd in ref_dets:
                if rd is None or rp in ref_trees:
                    continue
                _, frac = screen_hamburg_cells(rd, bstar, bflat, bplace, center)
                if frac >= 0.40:
                    rv = vectors(rd["ra"], rd["dec"])
                    ref_trees[rp] = cKDTree(rv)
                    ref_boxes[rp] = np.percentile(plane(rv, center), (0.2, 99.8), axis=0)
                    if len(ref_trees) >= MAX_REF_PLATES:
                        break
        print(f"  screened refs: {len(ref_trees)}", flush=True)
        if len(ref_trees) < 10:
            print(f"  [warn] skipping {name}: only {len(ref_trees)} screened refs (<10)", flush=True)
            continue

        img_dets = [(p, fetch_plate_det(p["plate"], True)) for p in img_cands]
        chosen_imgs = []
        for pinfo, d in img_dets:
            if d is None:
                continue
            _, gfrac = screen_hamburg_cells(d, bstar, bflat, bplace, center)
            if gfrac < 0.25:
                print(f"    skip bad-sky Hamburg plate {pinfo['plate']} (good_frac={gfrac:.2f})", flush=True)
                continue
            chosen_imgs.append((pinfo, d))
            if len(chosen_imgs) >= MAX_IMG_PLATES:
                break

        # Batch scan_id -> filename_scan lookup in one TAP query per field
        scan_ids = sorted({str(int(d["scan"])) for _, d in chosen_imgs})
        scan_urls = {}
        if scan_ids:
            for sid, fname in tap_query_ok(f"SELECT scan_id, filename_scan FROM applause_dr4.scan WHERE scan_id IN ({','.join(scan_ids)})"):
                scan_urls[str(int(sid))] = fname

        rows = defaultdict(list)
        plate_ids, stations, plate_wh, psf_grids, stats = [], [], [], [], []
        for pinfo, d in chosen_imgs:
            pid, st = pinfo["plate"], int(pinfo["archive"])
            label, iso20, iso60, in_good, _, _, gfrac = label_hamburg_plate(
                d, ref_trees, ref_boxes, sky_tree, bstar, bflat, bplace, center
            )
            try:
                address = scan_urls[str(int(d["scan"]))]
                image = read_scan(address)
            except Exception as err:
                print(f"    scan failed {pid}: {repr(err)[:120]}", flush=True)
                continue
            h_img, w_img = image.shape
            col = np.rint(d["x_source"]).astype(int) - 1
            row = np.rint(d["y_source"]).astype(int) - 1
            in_bounds = (d["dist_edge"] >= EDGE) & (col >= HALF) & (row >= HALF) & (col < w_img - HALF) & (row < h_img - HALF)
            label = np.where(in_bounds, label, OPEN).astype("int8")
            take, w20, w60 = select_compact_rows(label, iso20, iso60, in_good & in_bounds, d["mag_auto"], True, rng)
            if len(take) == 0:
                del image
                continue

            cuts = np.empty((len(take), 2 * HALF, 2 * HALF), dtype="uint16")
            for i_t, k in enumerate(take):
                cuts[i_t] = image[row[k] - HALF:row[k] + HALF, col[k] - HALF:col[k] + HALF].astype("int32") + 32768

            # Decision 2A: adaptive clean-star quantile brightness bins if shifted > 1.0 mag from Bamberg's 10.0 center
            mag_edges, shifted, med_mag = choose_plate_mag_edges(d, adaptive=True)
            grid_i8, _ = build_plate_psf_grid(image, d, mag_edges=mag_edges)
            raw_f, psf_f = compute_local_psf_features(d, take)
            gy, gx, mb = plate_grid_coords(d["x_source"][take], d["y_source"][take], d["mag_auto"][take], w_img, h_img, mag_edges=mag_edges)

            # Log star center polarity check (transmission scans have negative center-minus-median)
            cuts_i8 = normalize_patch_i8(cuts)
            star_m = label[take] == 1
            med_star_ctr = round(float(np.median(cuts_i8[star_m, 15:17, 15:17])), 1) if star_m.any() else None

            idx_all = np.flatnonzero(in_bounds)
            s_first_all, s_sec_all, s_seeds_all = score_frozen_full_plate(image, d, idx_all, models_first, models_second)
            pos_in_all = np.searchsorted(idx_all, take)
            assert np.array_equal(idx_all[pos_in_all], take)
            del image
            gc.collect()

            pidx = len(plate_ids)
            plate_ids.append(pid)
            stations.append(st)
            plate_wh.append([w_img, h_img])
            psf_grids.append(grid_i8)
            rows["plate_idx"].append(np.full(len(take), pidx, dtype="int16"))
            rows["patches_i8"].append(cuts_i8)
            rows["label"].append(label[take])
            rows["iso20"].append(iso20[take])
            rows["iso60"].append(iso60[take])
            rows["mag_auto"].append(d["mag_auto"][take].astype("float32"))
            rows["x_source"].append(d["x_source"][take].astype("float32"))
            rows["y_source"].append(d["y_source"][take].astype("float32"))
            rows["ra"].append(d["ra"][take].astype("float64"))
            rows["dec"].append(d["dec"][take].astype("float64"))
            rows["applause"].append(d["model_prediction"][take].astype("float32"))
            rows["features_raw"].append(raw_f)
            rows["features_psf"].append(psf_f)
            rows["grid_cell"].append(np.column_stack([gy, gx, mb]).astype("int16"))
            rows["w20"].append(w20)
            rows["w60"].append(w60)
            rows["frozen_first"].append(s_first_all[pos_in_all])
            rows["frozen_second"].append(s_sec_all[pos_in_all])
            for sd in range(3):
                rows[f"frozen_second_s{sd}"].append(s_seeds_all[sd, pos_in_all])

            stats.append({
                "plate": pid, "archive": st, "good_frac": round(gfrac, 3), "rows": int(len(take)),
                "flaws20": int(((label == FLAW) & iso20).sum()), "flaws60": int(((label == FLAW) & iso60).sum()),
                "clean_med_mag": round(med_mag, 2), "adaptive_quantiles_used": bool(shifted),
                "mag_edges": [round(float(x), 2) for x in mag_edges], "med_star_ctr_i8": med_star_ctr,
            })
            print(f"    Hamburg {pid} (arch {st}): {len(take)} rows, flaws20={stats[-1]['flaws20']}, med_mag={med_mag:.2f}, adapt={shifted}, ctr_i8={med_star_ctr}", flush=True)

        if not plate_ids:
            print(f"  [warn] no usable plates for {name}", flush=True)
            continue
        out = {k: np.concatenate(v) for k, v in rows.items()}
        out["plate_ids"] = np.array(plate_ids)
        out["stations"] = np.array(stations, dtype="int16")
        out["plate_wh"] = np.array(plate_wh, dtype="int32")
        out["psf_grids"] = np.stack(psf_grids)
        out["meta_json"] = np.array(json.dumps({"field": name, "ra": spec["ra"], "dec": spec["dec"],
                                                "gal_b": spec["gal_b"], "screened_refs": len(ref_trees), "plates": stats}))
        np.savez_compressed(target, **out)
        print(f"[done] confirm_c/{name}: {len(plate_ids)} plates, {len(out['label'])} rows, {target.stat().st_size/1e6:.1f} MB ({time.time()-t0:.0f}s)", flush=True)


def by_hamburg_archive(items, dev_thrs, iso_key="iso20"):
    w_key = "w60" if iso_key == "iso60" else "w20"
    t_p2 = dev_thrs[iso_key]["phase2_locked"]
    t_sec = dev_thrs[iso_key]["frozen_second"]
    out = {}
    for arch in (110, 111):
        tf, fp2, fsec, fapp, ws, kp2, ksec = 0, 0, 0, 0, 0.0, 0.0, 0.0
        for f in items:
            ms = f["stations"][f["plate_idx"]] == arch
            fm = ms & (f["label"] == FLAW) & f[iso_key]
            wm = f[w_key] * ms
            tf += int(fm.sum())
            fp2 += int((fm & (f["scores"]["phase2_plate_aware"] >= t_p2)).sum())
            fsec += int((fm & (f["scores"]["frozen_second"] >= t_sec)).sum())
            fapp += int((fm & (f["scores"]["applause"] >= 0.9)).sum())
            ws += float(wm.sum())
            kp2 += float((wm * (f["scores"]["phase2_plate_aware"] >= t_p2)).sum())
            ksec += float((wm * (f["scores"]["frozen_second"] >= t_sec)).sum())
        if tf:
            out[str(arch)] = {
                "flaws": tf,
                "applause_09_fpr": round(fapp / tf, 4),
                "second_fpr": round(fsec / tf, 4),
                "phase2_locked_fpr": round(fp2 / tf, 4),
                "second_star_keep": round(ksec / max(ws, 1e-6), 4),
                "phase2_locked_star_keep": round(kp2 / max(ws, 1e-6), 4),
            }
    return out


if __name__ == "__main__":
    torch.set_num_threads(4)
    t0 = time.time()
    specs = freeze_hamburg_manifest()
    build_hamburg_split(specs)

    m_p1 = load_phase1_models("full")
    m_p2 = load_phase2_models(fuse=True)
    gbdt_raw, gbdt_psf = train_tabular_baselines(["legacy_train", "round1_train_add"])
    dev_thrs = load_dev_thresholds()

    eval1 = load_eval_fields("sealed_confirm_c_hamburg")
    eval2 = load_phase2_fields(["sealed_confirm_c_hamburg"])
    attach_all_scores(eval1, eval2, m_p1, m_p2, gbdt_raw, gbdt_psf)

    iso20 = eval_split_fixed_and_matched(eval1, dev_thrs, "iso20")
    iso60 = eval_split_fixed_and_matched(eval1, dev_thrs, "iso60")
    iso20["by_hamburg_archive"] = by_hamburg_archive(eval1, dev_thrs, "iso20")
    iso60["by_hamburg_archive"] = by_hamburg_archive(eval1, dev_thrs, "iso60")

    # Summarize Decision 2A adaptive bin usage & scan polarity across all Hamburg plates
    all_plate_stats = [p for f in eval1 for p in f["meta"]["plates"]]
    adapt_used = sum(1 for p in all_plate_stats if p["adaptive_quantiles_used"])
    med_mags = [p["clean_med_mag"] for p in all_plate_stats]
    ctrs = [p["med_star_ctr_i8"] for p in all_plate_stats if p["med_star_ctr_i8"] is not None]

    # Preregistered Confirmation C verdict (against Hamburg's own matched-90% APPLAUSE fpr)
    app90_fpr = iso20["matched_recall"]["applause"]["fpr_at_exact_90"]
    p2_locked_fpr = iso20["fixed_dev_thresholds"]["phase2_locked_03446"]["flaw_pass_rate"]
    red_locked_vs_hb_app90 = round(100.0 * (1.0 - p2_locked_fpr / max(app90_fpr, 1e-6)), 2)
    keep_locked = iso20["fixed_dev_thresholds"]["phase2_locked_03446"]["stars_kept"]
    red_matched90_app90 = iso20["paired_matched90_ci"]["phase2_over_applause_exact90"]["rel_reduction_pct"]
    if red_locked_vs_hb_app90 >= 30.0 and keep_locked >= 0.85:
        verdict = "ZERO_SHOT_PASS"
    elif red_matched90_app90 >= 30.0:
        verdict = "CUTOFF_SHIFT_TRANSFER"
    else:
        verdict = "FAIL_BAMBERG_ONLY"

    out = {
        "locked_candidate": "phase2_plate_aware",
        "locked_threshold": dev_thrs["iso20"]["phase2_locked"],
        "hamburg_plates_summary": {
            "total_plates": len(all_plate_stats),
            "adaptive_quantiles_triggered": adapt_used,
            "clean_med_mag_range": [round(min(med_mags), 2), round(max(med_mags), 2)] if med_mags else [],
            "med_star_ctr_i8_median": round(float(np.median(ctrs)), 1) if ctrs else None,
        },
        "confirm_c_iso20": iso20,
        "confirm_c_iso60": iso60,
        "verdict_metrics": {
            "red_locked_vs_hamburg_applause90_pct": red_locked_vs_hb_app90,
            "keep_locked": keep_locked,
            "red_matched90_vs_hamburg_applause90_pct": red_matched90_app90,
        },
        "verdict": verdict,
        "elapsed_seconds": round(time.time() - t0, 1),
    }

    dest = RESULTS_DIR / "phase3_confirm_c_hamburg.json"
    dest.write_text(json.dumps(out, indent=1))
    for tag in ("confirm_c_iso20", "confirm_c_iso60"):
        s = out[tag]
        print(f"\n=== CONFIRMATION C HAMBURG {tag.upper()} ({s['n_fields']} fields, {s['n_plates']} plates, {s['total_flaws']} flaws) ===")
        for k, v in s["fixed_dev_thresholds"].items():
            print(f"  {k:24s} (thr={v['threshold']:7.4f}): keep={v['stars_kept']:.4f} fpr={v['flaw_pass_rate']:.4f} ({v['flaws_passed']:5d})")
        print("  Matched exact 90%:", {m: s["matched_recall"][m]["fpr_at_exact_90"] for m in ("applause", "gbdt_local_psf_iso20", "frozen_second", "phase1_full", "phase2_plate_aware")})
        print("  Paired matched90 CIs:", json.dumps(s["paired_matched90_ci"], indent=2))
        print("  By Hamburg archive:", json.dumps(s["by_hamburg_archive"], indent=2))
    print("\nHamburg adaptive/polarity summary:", out["hamburg_plates_summary"])
    print("Preregistered Confirmation C verdict:", verdict)
    print(f"Saved -> {dest}", flush=True)

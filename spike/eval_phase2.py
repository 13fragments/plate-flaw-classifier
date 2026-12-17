"""Evaluate Phase 2 plate-aware CNN vs Phase 1, frozen second, APPLAUSE, and local-PSF GBDT.

Reports:
- Exact 90% & 95% weighted star recall and 12-fold LOFO dev-90% transfer on dev_expanded (iso20 & iso60).
- Paired field-clustered 95% bootstrap CIs vs phase1_full, frozen_second, and APPLAUSE.
- Station (203/204/205), density (dense/sparse), and seed spread breakdowns.
- Inference-authentic two-plate faint real-object retention (computing real local PSF templates
  and local-PSF z-scores from each pair's Plate A).
- Single-core CPU end-to-end throughput (normalization + grid lookup + 3-seed forward pass).
- Legacy retired fields continuity check.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from data_set import DATA, FLAW
from eval_phase1 import RESULTS_DIR, load_eval_fields, load_phase1_models, summarize_split, threshold_for_recall, train_tabular_baselines
from label_detections import chord, vectors
from preprocessing import compute_local_psf_features, normalize_patch_i8
from train_phase1 import OUT_ROOT, predict_norm
from train_phase2 import PlateAwareNetwork, fuse_model_for_inference, load_phase2_fields, make_3ch_batch, predict_phase2_field


def load_phase2_models(fuse=True):
    folder = OUT_ROOT / "models" / "phase2_plate_aware"
    models = []
    for seed in range(3):
        m = PlateAwareNetwork().to(memory_format=torch.channels_last)
        m.load_state_dict(torch.load(folder / f"network_{seed}.pt", map_location="cpu"))
        m.eval()
        models.append(fuse_model_for_inference(m) if fuse else m)
    return models


def attach_all_scores(eval_items, p2_items, m_p1, m_p2, gbdt_raw, gbdt_psf):
    for f, f2 in zip(eval_items, p2_items):
        assert f["name"] == f2["name"]
        sc = {"applause": f["applause"]}
        if "frozen_first" in f:
            sc["frozen_first"] = f["frozen_first"]
            sc["frozen_second"] = f["frozen_second"]
            for sd in range(3):
                sc[f"frozen_second_s{sd}"] = f[f"frozen_second_s{sd}"]
        sc["gbdt_raw_iso20"] = gbdt_raw.decision_function(f["features_raw"])
        sc["gbdt_local_psf_iso20"] = gbdt_psf.decision_function(f["features_psf"])
        p1_preds = [predict_norm(m, f["patches_norm"]) for m in m_p1]
        sc["phase1_full"] = np.mean(p1_preds, axis=0)
        for sd, pr in enumerate(p1_preds):
            sc[f"phase1_full_s{sd}"] = pr
        p2_preds = [predict_phase2_field(m, f2) for m in m_p2]
        sc["phase2_plate_aware"] = np.mean(p2_preds, axis=0)
        for sd, pr in enumerate(p2_preds):
            sc[f"phase2_plate_aware_s{sd}"] = pr
        f["scores"] = sc


def paired_summary(items, iso_key="iso20"):
    base = summarize_split(items, iso_key)
    n_fields = len(items)
    rng = np.random.default_rng(0)
    draws = rng.integers(0, n_fields, (5000, n_fields))
    lofo = base["lofo_cv_dev90"]
    extra = {}
    for ref in ("phase1_full", "frozen_second", "applause", "applause_09", "gbdt_local_psf_iso20"):
        if ref not in lofo:
            continue
        a = np.array(lofo["phase2_plate_aware"]["per_field_passed"], dtype="float64")
        b = np.array(lofo[ref]["per_field_passed"], dtype="float64")
        ratios = a[draws].sum(axis=1) / np.maximum(b[draws].sum(axis=1), 1.0)
        extra[f"phase2_over_{ref}"] = {
            "ratio": round(float(a.sum() / max(b.sum(), 1.0)), 4),
            "rel_reduction_pct": round(100.0 * (1.0 - float(a.sum() / max(b.sum(), 1.0))), 2),
            "ci95_by_field": [round(float(x), 4) for x in np.percentile(ratios, (2.5, 97.5))],
        }
    base["paired_ratios_phase2"] = extra

    # Per-station & density for phase2 vs phase1 and frozen_second
    w_key = "w60" if iso_key == "iso60" else "w20"
    t_p2 = base["models"]["phase2_plate_aware"]["thr_exact_90"]
    t_p1 = base["models"]["phase1_full"]["thr_exact_90"]
    t_sec = base["models"]["frozen_second"]["thr_exact_90"] if "frozen_second" in base["models"] else None
    by_st = {}
    for st_id in (203, 204, 205):
        tot_f, p2, p1, ps, ws, k2 = 0, 0, 0, 0, 0.0, 0.0
        for f in items:
            ms = f["stations"][f["plate_idx"]] == st_id
            fm = ms & (f["label"] == FLAW) & f[iso_key]
            wm = f[w_key] * ms
            tot_f += int(fm.sum())
            p2 += int((fm & (f["scores"]["phase2_plate_aware"] >= t_p2)).sum())
            p1 += int((fm & (f["scores"]["phase1_full"] >= t_p1)).sum())
            if t_sec is not None:
                ps += int((fm & (f["scores"]["frozen_second"] >= t_sec)).sum())
            ws += float(wm.sum())
            k2 += float((wm * (f["scores"]["phase2_plate_aware"] >= t_p2)).sum())
        if tot_f:
            by_st[str(st_id)] = {
                "flaws": tot_f,
                "second_fpr": round(ps / tot_f, 4) if t_sec is not None else None,
                "phase1_fpr": round(p1 / tot_f, 4),
                "phase2_fpr": round(p2 / tot_f, 4),
                "phase2_over_phase1": round(p2 / max(p1, 1), 4),
                "phase2_over_second": round(p2 / max(ps, 1), 4) if t_sec is not None else None,
                "phase2_star_keep": round(k2 / max(ws, 1e-6), 4),
            }
    base["by_station_phase2"] = by_st

    vals = [base["models"][f"phase2_plate_aware_s{i}"]["fpr_at_exact_90"] for i in range(3)]
    base["seed_spread"]["phase2_plate_aware"] = {
        "seed_fprs_exact90": vals,
        "rel_spread": round((max(vals) - min(vals)) / max(float(np.mean(vals)), 1e-6), 4),
        "ensemble_fpr_exact90": base["models"]["phase2_plate_aware"]["fpr_at_exact_90"],
    }
    return base


def check_two_plate_faint_phase2(m_p2, thr_p2):
    """Inference-authentic two-plate faint retention: builds real local PSF template & z9 per pair Plate A."""
    sim_json = RESULTS_DIR / "audit_round_zero_inventory_and_sim.json"
    pairs = json.loads(sim_json.read_text())["simultaneous_physical_audit"]["pairs"]
    sim_dir = DATA / "round0_sim"
    cache = OUT_ROOT / "faint_two_plate_phase2.npz"
    if cache.exists():
        z = np.load(cache)
        cuts_i8, refs_i8, z9 = z["cuts_i8"], z["refs_i8"], z["z9"]
    else:
        from audit_simultaneous_and_inventory import cut_selected_patches
        from preprocessing import subpixel_shift_cutout_32
        rng = np.random.default_rng(20261217)
        c_all, r_all, z_all = [], [], []
        for pr in pairs:
            d1 = np.load(sim_dir / f"{pr['plate_A']}.npz")
            d2 = np.load(sim_dir / f"{pr['plate_B']}.npz")
            v1, v2 = vectors(d1["ra"], d1["dec"]), vectors(d2["ra"], d2["dec"])
            t1, t2 = cKDTree(v1), cKDTree(v2)
            d12 = t2.query(v1, distance_upper_bound=chord(20.0))[0]
            bcut = np.nanpercentile(d1["mag_auto"], 40)
            bidx = np.flatnonzero((d1["dist_edge"] >= 300) & (d1["mag_auto"] <= bcut))
            _, bnbrs = cKDTree(v1[bidx]).query(v1, k=20)
            lrate = np.mean(d12[bidx[bnbrs]] < chord(10.0), axis=1)
            _, nn2 = t2.query(v1)
            iso = np.array([len(x) for x in t1.query_ball_point(v1, chord(20.0))]) == 1
            elig = (d1["dist_edge"] >= 300) & (d2["dist_edge"][nn2] >= 400) & (lrate >= 0.85) & iso & np.isfinite(d1["mag_auto"])
            real_idx = np.flatnonzero(elig & (d12 < chord(8.0)))
            faint_cut = np.percentile(d1["mag_auto"][real_idx], 85)
            faint_pool = real_idx[d1["mag_auto"][real_idx] >= faint_cut]
            take = rng.choice(faint_pool, min(60, len(faint_pool)), replace=False)

            # Compute exact local-PSF z9 from Plate A detections
            _, psf_f = compute_local_psf_features(d1, take)
            z9_p = np.clip(np.nan_to_num(psf_f[:, 13:22], nan=0.0), -15.0, 15.0).astype("float32") / 5.0

            # Build real local PSF reference cutouts via 24 nearest clean stars of similar faint magnitude
            clean_pool = np.flatnonzero(
                (d1["dist_edge"] >= 300) & (d1["sextractor_flags"] == 0) & (d1["isoarea"] >= 5)
                & (d1["flux_max"] > 0) & (d1["elongation"] < 5) & np.isfinite(d1["mag_auto"])
                & (np.abs(d1["mag_auto"] - np.median(d1["mag_auto"][take])) <= 0.75)
            )
            spots = np.column_stack([d1["x_source"], d1["y_source"]])
            dist, nbrs = cKDTree(spots[clean_pool]).query(spots[take], k=min(24, len(clean_pool)))
            ref_indices_unique = np.unique(clean_pool[nbrs[dist > 40.0]])
            # Fetch target cuts + reference star cuts together in minimal HTTP Range requests
            fetch_ids = np.unique(np.concatenate([take, ref_indices_unique]))
            raw_cuts = cut_selected_patches(int(d1["scan"]), d1["x_source"][fetch_ids], d1["y_source"][fetch_ids])
            id_to_pos = {int(k): i for i, k in enumerate(fetch_ids)}

            # Target normalized int8 cuts
            t_cuts_i8 = normalize_patch_i8(np.stack([raw_cuts[id_to_pos[int(k)]] for k in take]))
            # Subpixel-aligned local median reference per target
            r_norm_cache = {}
            for k in ref_indices_unique:
                pos = id_to_pos[int(k)]
                shifted = subpixel_shift_cutout_32(raw_cuts[pos], d1["x_source"][k], d1["y_source"][k])
                r_norm_cache[int(k)] = normalize_patch_i8(shifted).astype("float32") / 16.0
            t_refs_i8 = np.zeros((len(take), 32, 32), dtype="int8")
            for idx_t, (ds, ns) in enumerate(zip(dist, nbrs)):
                valid_refs = [int(clean_pool[n]) for dval, n in zip(ds, ns) if dval > 40.0 and int(clean_pool[n]) in r_norm_cache]
                if not valid_refs:
                    valid_refs = list(r_norm_cache.keys())[:16]
                med_ref = np.median(np.stack([r_norm_cache[rk] for rk in valid_refs]), axis=0)
                t_refs_i8[idx_t] = np.clip(np.rint(med_ref * 16.0), -127, 127).astype("int8")

            c_all.append(t_cuts_i8); r_all.append(t_refs_i8); z_all.append(z9_p)
            print(f"  two-plate faint PSF built for {pr['plate_A']} ({len(take)} targets, {len(ref_indices_unique)} ref stars)", flush=True)
        cuts_i8, refs_i8, z9 = np.concatenate(c_all), np.concatenate(r_all), np.concatenate(z_all)
        np.savez_compressed(cache, cuts_i8=cuts_i8, refs_i8=refs_i8, z9=z9)

    xb = make_3ch_batch(cuts_i8, refs_i8).to(memory_format=torch.channels_last)
    zb = torch.from_numpy(z9)
    with torch.inference_mode():
        s = np.mean([m(xb, zb).numpy() for m in m_p2], axis=0)
    return {"n_faint_two_plate_real": int(len(cuts_i8)), "phase2_plate_aware": round(float(np.mean(s >= thr_p2)), 4)}


def benchmark_speed_phase2(m_p2, n_cutouts=4096):
    rng = np.random.default_rng(0)
    raw = rng.integers(10000, 40000, size=(n_cutouts, 32, 32), dtype="uint16")
    grid = rng.integers(-60, 60, size=(6, 6, 5, 32, 32), dtype="int8")
    grid_f = grid.astype("float32") * (1.0 / 16.0)
    gc = np.column_stack([rng.integers(0, 6, n_cutouts), rng.integers(0, 6, n_cutouts), rng.integers(0, 5, n_cutouts)])
    z9 = rng.standard_normal((n_cutouts, 9)).astype("float32")
    xb_buf = torch.empty((256, 3, 32, 32), dtype=torch.float32, memory_format=torch.channels_last)
    torch.set_num_threads(1)
    with torch.inference_mode():
        _ = [m(xb_buf[:4], torch.zeros((4, 9))) for m in m_p2]
    t0 = time.time()
    p_f = normalize_patch_i8(raw).astype("float32") * (1.0 / 16.0)
    outs = []
    with torch.inference_mode():
        for i in range(0, n_cutouts, 256):
            j = min(i + 256, n_cutouts)
            bs = j - i
            xb = xb_buf[:bs]
            ct = torch.from_numpy(p_f[i:j])
            rt = torch.from_numpy(grid_f[gc[i:j, 0], gc[i:j, 1], gc[i:j, 2]])
            xb[:, 0].copy_(ct)
            xb[:, 1].copy_(rt)
            torch.sub(ct, rt, out=xb[:, 2])
            zb = torch.from_numpy(z9[i:j])
            outs.append(np.mean([m(xb, zb).numpy() for m in m_p2], axis=0))
    dt = time.time() - t0
    torch.set_num_threads(4)
    return {"n_cutouts": n_cutouts, "seconds": round(dt, 3), "cutouts_per_sec_one_core_end_to_end": round(n_cutouts / dt)}


if __name__ == "__main__":
    torch.set_num_threads(4)
    t0 = time.time()
    m_p1 = load_phase1_models("full")
    m_p2 = load_phase2_models()
    gbdt_raw, gbdt_psf = train_tabular_baselines(["legacy_train", "round1_train_add"])

    dev1 = load_eval_fields("dev_expanded")
    dev2 = load_phase2_fields(["dev_expanded"])
    attach_all_scores(dev1, dev2, m_p1, m_p2, gbdt_raw, gbdt_psf)

    out = {
        "dev_expanded_iso20": paired_summary(dev1, "iso20"),
        "dev_expanded_iso60": paired_summary(dev1, "iso60"),
        "speed_one_core": benchmark_speed_phase2(m_p2, 4096),
    }
    thr20 = out["dev_expanded_iso20"]["models"]["phase2_plate_aware"]["thr_exact_90"]
    thr60 = out["dev_expanded_iso60"]["models"]["phase2_plate_aware"]["thr_exact_90"]
    out["two_plate_faint_retention_at_iso20_thr"] = check_two_plate_faint_phase2(m_p2, thr20)
    out["two_plate_faint_retention_at_iso60_thr"] = check_two_plate_faint_phase2(m_p2, thr60)

    # Legacy retired continuity check
    leg1 = load_eval_fields("legacy_eval")
    leg2 = load_phase2_fields(["legacy_eval"])
    attach_all_scores(leg1, leg2, m_p1, m_p2, gbdt_raw, gbdt_psf)
    out["legacy_retired_iso20"] = paired_summary(leg1, "iso20")
    out["legacy_retired_iso60"] = paired_summary(leg1, "iso60")
    out["elapsed_seconds"] = round(time.time() - t0, 1)

    dest = RESULTS_DIR / "phase2_dev_eval.json"
    dest.write_text(json.dumps(out, indent=1))

    for tag in ("dev_expanded_iso20", "dev_expanded_iso60"):
        s = out[tag]
        print(f"\n=== PHASE 2 {tag.upper()} ({s['n_fields']} fields, {s['n_plates']} plates, {s['total_flaws']} flaws) ===")
        for m in ("applause_09", "applause", "gbdt_raw_iso20", "gbdt_local_psf_iso20", "frozen_second", "phase1_full", "phase2_plate_aware"):
            v = s["lofo_cv_dev90"][m]
            ex = s["models"].get(m, {})
            print(f"  {m:22s}: LOFO keep={v['stars_kept']:.4f} fpr={v['flaw_pass_rate']:.4f} ({v['flaws_passed']:5d}) | exact90={ex.get('fpr_at_exact_90')} exact95={ex.get('fpr_at_exact_95')}")
        print("  Paired LOFO ratios:", json.dumps(s["paired_ratios_phase2"], indent=2))
        print("  By station:", json.dumps(s["by_station_phase2"], indent=2))
        print("  Seed spread:", json.dumps(s["seed_spread"]["phase2_plate_aware"]))
    print("\nTwo-plate faint retention:", out["two_plate_faint_retention_at_iso20_thr"], out["two_plate_faint_retention_at_iso60_thr"])
    print("Speed:", out["speed_one_core"])
    print(f"Saved -> {dest}", flush=True)

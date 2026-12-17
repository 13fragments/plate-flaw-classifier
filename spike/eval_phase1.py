"""Evaluate Phase 1 models vs APPLAUSE, frozen first/second, and local-PSF GBDT on dev_expanded.

Reports:
- Exact 90% & 95% weighted star recall flaw pass rates under both 60" and 20" isolation.
- 12-fold leave-one-field-out (LOFO) threshold transfer on dev_expanded.
- Paired field-clustered 95% bootstrap CIs for relative flaw reduction vs frozen second & APPLAUSE.
- Station (203/204/205) and Galactic-density (dense vs sparse) breakdowns.
- Seed spread vs ensemble gain, center-mask r<=9 shortcut probe, two-plate faint-source check,
  and single-core CPU throughput including normalize_patch().
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from data_set import DATA, FLAW, STAR
from label_detections import chord, vectors
from preprocessing import normalize_patch_i8
from train import network
from train_phase1 import OUT_ROOT, predict_norm

RESULTS_DIR = Path(__file__).parent / "results"


def load_phase1_models(variant):
    folder = OUT_ROOT / "models" / f"phase1_{variant}"
    if not folder.exists():
        return None
    models = []
    for seed in range(3):
        p = folder / f"network_{seed}.pt"
        if not p.exists():
            return None
        m = network().to(memory_format=torch.channels_last)
        m.load_state_dict(torch.load(p, map_location="cpu"))
        m.eval()
        models.append(m)
    return models


def load_eval_fields(split_dir):
    items = []
    for path in sorted((OUT_ROOT / "fields" / split_dir).glob("*.npz")):
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["meta_json"]))
        p_norm = (z["patches_i8"].astype("float32") / 16.0) if "patches_i8" in z else (normalize_patch_i8(z["patches"]).astype("float32") / 16.0)
        rec = {
            "name": path.stem,
            "meta": meta,
            "plate_idx": z["plate_idx"],
            "plate_ids": z["plate_ids"],
            "stations": z["stations"],
            "patches_norm": p_norm,
            "label": z["label"],
            "iso20": z["iso20"],
            "iso60": z["iso60"],
            "mag_auto": z["mag_auto"],
            "applause": z["applause"],
            "features_raw": z["features_raw"],
            "features_psf": z["features_psf"],
            "w20": z["w20"],
            "w60": z["w60"],
        }
        for k in ("frozen_first", "frozen_second", "frozen_second_s0", "frozen_second_s1", "frozen_second_s2"):
            if k in z:
                rec[k] = z[k]
        items.append(rec)
    return items


def train_tabular_baselines(train_splits):
    """Train raw and local-PSF GBDTs on the exact same iso60 balanced pool as Phase 1."""
    items = []
    for sd in train_splits:
        for path in sorted((OUT_ROOT / "fields" / sd).glob("*.npz")):
            z = np.load(path, allow_pickle=False)
            items.append({
                "plate_idx": z["plate_idx"],
                "plate_ids": z["plate_ids"],
                "label": z["label"],
                "iso20": z["iso20"],
                "iso60": z["iso60"],
                "mag_auto": z["mag_auto"],
                "raw": z["features_raw"],
                "psf": z["features_psf"],
            })
    rng = np.random.default_rng(0)
    xr, xp, ys = [], [], []
    for f in items:
        step = np.floor(np.nan_to_num(f["mag_auto"], nan=99.0) / 0.5).astype(int)
        for p in range(len(f["plate_ids"])):
            mp = f["plate_idx"] == p
            for b in np.unique(step[mp]):
                fm = np.flatnonzero(mp & (step == b) & (f["label"] == FLAW) & f["iso20"])
                sm = np.flatnonzero(mp & (step == b) & (f["label"] == STAR) & f["iso20"])
                if len(fm) > 0 and len(sm) >= 5:
                    s_pick = rng.choice(sm, len(fm), replace=len(sm) < len(fm))
                    take = np.concatenate([fm, s_pick])
                    xr.append(f["raw"][take])
                    xp.append(f["psf"][take])
                    ys.append(np.concatenate([np.zeros(len(fm)), np.ones(len(fm))]))
    xr, xp, ys = np.concatenate(xr), np.concatenate(xp), np.concatenate(ys)
    gbdt_raw = HistGradientBoostingClassifier(random_state=0, max_iter=300).fit(xr, ys)
    gbdt_psf = HistGradientBoostingClassifier(random_state=0, max_iter=300).fit(xp, ys)
    return gbdt_raw, gbdt_psf


def score_eval_items(items, models_dict, gbdt_raw, gbdt_psf):
    """Attach all model scores to each field dict."""
    for f in items:
        sc = {"applause": f["applause"]}
        if "frozen_first" in f:
            sc["frozen_first"] = f["frozen_first"]
            sc["frozen_second"] = f["frozen_second"]
            for sd in range(3):
                sc[f"frozen_second_s{sd}"] = f[f"frozen_second_s{sd}"]
        sc["gbdt_raw_iso60"] = gbdt_raw.decision_function(f["features_raw"])
        sc["gbdt_local_psf_iso60"] = gbdt_psf.decision_function(f["features_psf"])
        for name, mlist in models_dict.items():
            if mlist is None:
                continue
            preds = [predict_norm(m, f["patches_norm"]) for m in mlist]
            sc[name] = np.mean(preds, axis=0)
            for sd, pr in enumerate(preds):
                sc[f"{name}_s{sd}"] = pr
        f["scores"] = sc


def threshold_for_recall(weights, scores, keep=0.90):
    order = np.argsort(-scores)
    return float(scores[order][min(np.searchsorted(np.cumsum(weights[order]) / weights.sum(), keep), len(scores) - 1)])


def summarize_split(items, iso_key="iso60"):
    w_key = "w60" if iso_key == "iso60" else "w20"
    model_names = list(items[0]["scores"].keys())
    n_fields = len(items)

    # Pooled exact 90% and 95% flaw pass rates + per-field counts for paired field bootstrap
    summary = {"n_fields": n_fields, "n_plates": int(sum(len(f["plate_ids"]) for f in items)),
               "total_flaws": int(sum(((f["label"] == FLAW) & f[iso_key]).sum() for f in items)),
               "models": {}, "lofo_cv_dev90": {}, "paired_ratios_lofo": {}, "by_station_lofo": {}, "by_density_lofo": {}}

    # Compute LOFO (leave-one-field-out) predictions at dev-90% threshold for each model
    lofo_passed = {m: [] for m in model_names + ["applause_09"]}
    lofo_stars_kept = {m: [] for m in model_names + ["applause_09"]}
    lofo_flaw_totals = []

    for i, fi in enumerate(items):
        flaw_m = (fi["label"] == FLAW) & fi[iso_key]
        w_i = fi[w_key]
        lofo_flaw_totals.append(int(flaw_m.sum()))
        other = [items[j] for j in range(n_fields) if j != i] if n_fields > 1 else items
        w_other = np.concatenate([o[w_key] for o in other])
        for m in model_names:
            s_other = np.concatenate([o["scores"][m] for o in other])
            thr = threshold_for_recall(w_other, s_other, 0.90)
            s_i = fi["scores"][m]
            lofo_passed[m].append(int((flaw_m & (s_i >= thr)).sum()))
            lofo_stars_kept[m].append(float(np.average(s_i >= thr, weights=w_i)) if w_i.sum() > 0 else np.nan)
        # Fixed applause 0.9
        s_app = fi["scores"]["applause"]
        lofo_passed["applause_09"].append(int((flaw_m & (s_app >= 0.9)).sum()))
        lofo_stars_kept["applause_09"].append(float(np.average(s_app >= 0.9, weights=w_i)) if w_i.sum() > 0 else np.nan)

    # Exact pooled 90% / 95% and LOFO aggregates
    w_all = np.concatenate([f[w_key] for f in items])
    flaw_all = np.concatenate([(f["label"] == FLAW) & f[iso_key] for f in items])
    for m in model_names:
        s_all = np.concatenate([f["scores"][m] for f in items])
        t90 = threshold_for_recall(w_all, s_all, 0.90)
        t95 = threshold_for_recall(w_all, s_all, 0.95)
        fpr90 = float((flaw_all & (s_all >= t90)).sum() / max(flaw_all.sum(), 1))
        fpr95 = float((flaw_all & (s_all >= t95)).sum() / max(flaw_all.sum(), 1))
        summary["models"][m] = {
            "fpr_at_exact_90": round(fpr90, 4),
            "fpr_at_exact_95": round(fpr95, 4),
            "thr_exact_90": round(t90, 5),
            "flaws_passed_exact_90": int((flaw_all & (s_all >= t90)).sum()),
        }
    for m in model_names + ["applause_09"]:
        tot_p = sum(lofo_passed[m])
        tot_f = sum(lofo_flaw_totals)
        # Field-weighted star keep
        w_per_f = [float(f[w_key].sum()) for f in items]
        sk = float(np.average(lofo_stars_kept[m], weights=w_per_f))
        summary["lofo_cv_dev90"][m] = {
            "stars_kept": round(sk, 4),
            "flaws_passed": int(tot_p),
            "flaw_pass_rate": round(tot_p / max(tot_f, 1), 4),
            "per_field_passed": lofo_passed[m],
        }

    # Paired field-clustered bootstrap 95% CIs for key ratios (using LOFO passed counts!)
    rng = np.random.default_rng(0)
    draws = rng.integers(0, n_fields, (5000, n_fields))
    pairs_to_compare = []
    for cand in ("phase1_full", "phase1_replay", "gbdt_local_psf_iso60"):
        if cand in lofo_passed:
            for ref in ("frozen_second", "applause", "applause_09"):
                if ref in lofo_passed:
                    pairs_to_compare.append((cand, ref))
    for cand, ref in pairs_to_compare:
        a = np.array(lofo_passed[cand], dtype="float64")
        b = np.array(lofo_passed[ref], dtype="float64")
        ratios = a[draws].sum(axis=1) / np.maximum(b[draws].sum(axis=1), 1.0)
        # Also exact-90 per-field ratio
        summary["paired_ratios_lofo"][f"{cand}_over_{ref}"] = {
            "ratio": round(float(a.sum() / max(b.sum(), 1.0)), 4),
            "rel_reduction_pct": round(100.0 * (1.0 - float(a.sum() / max(b.sum(), 1.0))), 2),
            "ci95_by_field": [round(float(x), 4) for x in np.percentile(ratios, (2.5, 97.5))],
        }

    # Per-station and dense/sparse breakdown using exact-90 thresholds on dev
    if "phase1_full" in model_names and "frozen_second" in model_names:
        t_full = summary["models"]["phase1_full"]["thr_exact_90"]
        t_sec = summary["models"]["frozen_second"]["thr_exact_90"]
        t_app = summary["models"]["applause"]["thr_exact_90"]
        for st_id in (203, 204, 205):
            tot_f, p_sec, p_full, p_app, w_s, k_sec, k_full = 0, 0, 0, 0, 0.0, 0.0, 0.0
            for f in items:
                plate_st = f["stations"][f["plate_idx"]]
                ms = plate_st == st_id
                fm = ms & (f["label"] == FLAW) & f[iso_key]
                wm = f[w_key] * ms
                tot_f += int(fm.sum())
                p_sec += int((fm & (f["scores"]["frozen_second"] >= t_sec)).sum())
                p_full += int((fm & (f["scores"]["phase1_full"] >= t_full)).sum())
                p_app += int((fm & (f["scores"]["applause"] >= t_app)).sum())
                w_s += float(wm.sum())
                k_sec += float((wm * (f["scores"]["frozen_second"] >= t_sec)).sum())
                k_full += float((wm * (f["scores"]["phase1_full"] >= t_full)).sum())
            if tot_f > 0:
                summary["by_station_lofo"][str(st_id)] = {
                    "flaws": tot_f,
                    "applause_fpr": round(p_app / tot_f, 4),
                    "frozen_second_fpr": round(p_sec / tot_f, 4),
                    "phase1_full_fpr": round(p_full / tot_f, 4),
                    "full_over_second": round(p_full / max(p_sec, 1), 4),
                    "second_star_keep": round(k_sec / max(w_s, 1e-6), 4),
                    "full_star_keep": round(k_full / max(w_s, 1e-6), 4),
                }
        for dens_name, cond in (("dense", lambda gb: abs(gb) < 20.0), ("sparse", lambda gb: abs(gb) >= 20.0)):
            sub = [f for f in items if "gal_b" in f["meta"] and cond(f["meta"]["gal_b"])]
            if not sub:
                continue
            tot_f = sum(int(((f["label"] == FLAW) & f[iso_key]).sum()) for f in sub)
            p_sec = sum(int(((f["label"] == FLAW) & f[iso_key] & (f["scores"]["frozen_second"] >= t_sec)).sum()) for f in sub)
            p_full = sum(int(((f["label"] == FLAW) & f[iso_key] & (f["scores"]["phase1_full"] >= t_full)).sum()) for f in sub)
            summary["by_density_lofo"][dens_name] = {
                "fields": len(sub), "flaws": tot_f,
                "frozen_second_fpr": round(p_sec / max(tot_f, 1), 4),
                "phase1_full_fpr": round(p_full / max(tot_f, 1), 4),
                "full_over_second": round(p_full / max(p_sec, 1), 4),
            }

    # Seed spreads
    spreads = {}
    for base in ("frozen_second", "phase1_replay", "phase1_full"):
        if f"{base}_s0" in summary["models"]:
            vals = [summary["models"][f"{base}_s{i}"]["fpr_at_exact_90"] for i in range(3)]
            spreads[base] = {
                "seed_fprs_exact90": vals,
                "rel_spread": round((max(vals) - min(vals)) / max(float(np.mean(vals)), 1e-6), 4),
                "ensemble_fpr_exact90": summary["models"][base]["fpr_at_exact_90"],
            }
    summary["seed_spread"] = spreads
    return summary


def center_mask_probe(items, models_full):
    """Verify whether Phase 1 eliminated the r<=9 outer-cutout neighbor shortcut."""
    yy, xx = np.ogrid[:32, :32]
    rr = np.hypot(xx - 15.5, yy - 15.5)
    border = rr >= 11.0
    rng = np.random.default_rng(20261217)
    out = {}
    for iso_key in ("iso20", "iso60"):
        xs, ys = [], []
        for f in items:
            fm = np.flatnonzero((f["label"] == FLAW) & f[iso_key])
            w_key = "w60" if iso_key == "iso60" else "w20"
            sm_w = f[w_key]
            if len(fm) == 0 or sm_w.sum() == 0:
                continue
            n = min(len(fm), 200)
            fi = rng.choice(fm, n, replace=False)
            si = rng.choice(len(sm_w), min(n, int((sm_w > 0).sum())), replace=False, p=sm_w / sm_w.sum())
            take = np.concatenate([si, fi])
            xs.append(f["patches_norm"][take])
            ys.append(f["label"][take])
        x = np.concatenate(xs)
        y = np.concatenate(ys)
        s_raw = np.mean([predict_norm(m, x) for m in models_full], axis=0)
        masked = x.copy()
        med_b = np.median(x[:, border], axis=1)
        masked[:, rr <= 9] = med_b[:, None]
        s_m9 = np.mean([predict_norm(m, masked) for m in models_full], axis=0)
        out[iso_key] = {"n": int(len(y)), "raw_auc": round(float(roc_auc_score(y, s_raw)), 4),
                        "masked_r9_auc": round(float(roc_auc_score(y, s_m9)), 4)}
    return out


def benchmark_single_core_speed(models_full, n_cutouts=4096):
    """Measure end-to-end single-core throughput including deterministic normalize_patch_i8()."""
    raw_sample = np.random.default_rng(0).integers(10000, 40000, size=(n_cutouts, 32, 32), dtype="uint16")
    torch.set_num_threads(1)
    t0 = time.time()
    normed = normalize_patch_i8(raw_sample).astype("float32") / 16.0
    _ = np.mean([predict_norm(m, normed, batch_size=256) for m in models_full], axis=0)
    dt = time.time() - t0
    torch.set_num_threads(4)
    return {"n_cutouts": int(len(raw_sample)), "seconds": round(dt, 3), "cutouts_per_sec_one_core_end_to_end": round(len(raw_sample) / dt)}


def check_two_plate_faint_retention(models_dict, thresholds):
    """Check static faint real-object retention on two-plate confirmed sources from Round 0 sim pairs."""
    sim_json = RESULTS_DIR / "audit_round_zero_inventory_and_sim.json"
    if not sim_json.exists():
        return {}
    pairs = json.loads(sim_json.read_text())["simultaneous_physical_audit"]["pairs"]
    rng = np.random.default_rng(20261217)
    all_cuts, all_app = [], []
    # Re-extract the 60 faintest two-plate-confirmed sources per pair (same seed as Round 0!)
    sim_dir = DATA / "round0_sim"
    cache = OUT_ROOT / "faint_two_plate_cuts.npz"
    if cache.exists():
        z = np.load(cache)
        cuts, app = z["cuts"], z["applause"]
    else:
        from audit_simultaneous_and_inventory import cut_selected_patches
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
            all_cuts.append(cut_selected_patches(int(d1["scan"]), d1["x_source"][take], d1["y_source"][take]))
            all_app.append(d1["model_prediction"][take])
        cuts = np.concatenate(all_cuts)
        app = np.concatenate(all_app)
        np.savez_compressed(cache, cuts=cuts, applause=app)

    normed = normalize_patch_i8(cuts).astype("float32") / 16.0
    out = {"n_faint_two_plate_real": int(len(cuts)), "applause_09": round(float(np.mean(app >= 0.9)), 4)}
    for name, mlist in models_dict.items():
        if mlist is None or name not in thresholds:
            continue
        s = np.mean([predict_norm(m, normed) for m in mlist], axis=0)
        out[name] = round(float(np.mean(s >= thresholds[name])), 4)
    # Also score frozen second with legacy normalize for exact apples-to-apples comparison
    from data_set import normalize as legacy_normalize
    from test_round_two import load_models as load_legacy
    from train import predict as legacy_predict
    sec_models = load_legacy("second")
    s_sec = np.mean([legacy_predict(m, legacy_normalize(cuts)) for m in sec_models], axis=0)
    if "frozen_second" in thresholds:
        out["frozen_second_at_dev_expanded_90"] = round(float(np.mean(s_sec >= thresholds["frozen_second"])), 4)
    out["frozen_second_at_0283"] = round(float(np.mean(s_sec >= 0.283095)), 4)
    return out


if __name__ == "__main__":
    torch.set_num_threads(4)
    t0 = time.time()
    models_dict = {
        "phase1_replay": load_phase1_models("replay"),
        "phase1_full": load_phase1_models("full"),
    }
    print("Loaded models:", {k: (v is not None) for k, v in models_dict.items()}, flush=True)

    train_splits = ["legacy_train", "round1_train_add"] if (OUT_ROOT / "fields" / "round1_train_add").exists() else ["legacy_train"]
    print(f"Training tabular baselines on {train_splits}...", flush=True)
    gbdt_raw, gbdt_psf = train_tabular_baselines(train_splits)

    out = {"train_splits_for_gbdt": train_splits}
    dev_items = load_eval_fields("dev_expanded")
    score_eval_items(dev_items, models_dict, gbdt_raw, gbdt_psf)
    out["dev_expanded_iso60"] = summarize_split(dev_items, "iso60")
    out["dev_expanded_iso20"] = summarize_split(dev_items, "iso20")

    if models_dict["phase1_full"] is not None:
        out["center_mask_probe_phase1_full"] = center_mask_probe(dev_items, models_dict["phase1_full"])
        out["speed_one_core"] = benchmark_single_core_speed(models_dict["phase1_full"], 4096)

    # Two-plate faint real-object retention check at dev_expanded exact-90 thresholds
    thrs = {m: v["thr_exact_90"] for m, v in out["dev_expanded_iso60"]["models"].items()}
    out["two_plate_faint_retention"] = check_two_plate_faint_retention(models_dict, thrs)

    # Legacy retired fields (continuity check only)
    legacy_items = load_eval_fields("legacy_eval")
    score_eval_items(legacy_items, models_dict, gbdt_raw, gbdt_psf)
    out["legacy_retired_iso60"] = summarize_split(legacy_items, "iso60")
    out["legacy_retired_iso20"] = summarize_split(legacy_items, "iso20")

    out["elapsed_seconds"] = round(time.time() - t0, 1)
    dest = RESULTS_DIR / "phase1_dev_eval.json"
    dest.write_text(json.dumps(out, indent=1))
    print("\n=== PHASE 1 DEV_EXPANDED (12 FRESH FIELDS, ISO60) ===")
    for m, v in out["dev_expanded_iso60"]["lofo_cv_dev90"].items():
        if "_s" in m and m[-2] == "_":
            continue
        ex = out["dev_expanded_iso60"]["models"].get(m, {})
        print(f"  {m:22s}: LOFO star_keep={v['stars_kept']:.4f} fpr={v['flaw_pass_rate']:.4f} ({v['flaws_passed']:5d}) | exact90={ex.get('fpr_at_exact_90')} exact95={ex.get('fpr_at_exact_95')}")
    print("Paired LOFO ratios (iso60):", json.dumps(out["dev_expanded_iso60"]["paired_ratios_lofo"], indent=2))
    print("By station (iso60):", json.dumps(out["dev_expanded_iso60"]["by_station_lofo"], indent=2))
    print("Seed spread (iso60):", json.dumps(out["dev_expanded_iso60"]["seed_spread"], indent=2))
    print("Center mask probe:", json.dumps(out.get("center_mask_probe_phase1_full"), indent=2))
    print("Two-plate faint retention:", json.dumps(out.get("two_plate_faint_retention"), indent=2))
    print("Speed:", json.dumps(out.get("speed_one_core"), indent=2))
    print(f"Saved -> {dest}", flush=True)

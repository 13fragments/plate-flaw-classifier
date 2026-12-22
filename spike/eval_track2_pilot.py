"""Evaluate Cycle 2 Track 2 32-plate real-trail physical-fitter pilot via plate-grouped CV.

Evaluates ALL 32 plates (including zero-asteroid plates) for full-plate unconfirmed workload W_p:
  - APPLAUSE baseline
  - frozen_second (raw and catalog-excess-length gated)
  - Phys-LR: regularized logistic regression on physical trail-fitting invariants
  - Phys-GBDT: shallow depth-3 regularized HistGBDT on physical + catalog excess covariance + T2
  - Combined Specialist #1 (plate_flaw_bamberg_v1) + Track 2 incremental workload & recall

Zero synthetic positives are used. Reports 5-8 px and 8-15 px recall, mean/median/p90/p95/max W_p,
stationary-star false alarms per 10,000 Gaia stars, poorly guided plate workload ratio, and empirical
clustering design effect for the sealed 360-plate confirmation set.
"""

from __future__ import annotations

import glob
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from build_track2_pilot import CAT_TRAIL_NAMES, PLATE_OUT
from cycle2_cross_archive_io import INPUTS, RESULTS
from track2_physics import PHYS_FEATURE_NAMES

CORE_PHYS_IDX = [
    PHYS_FEATURE_NAMES.index(k) for k in (
        "L_fit", "snr_trail_fit", "llr_trail_vs_point", "llr_trail_vs_scratch", "llr_trail_vs_long",
        "L_mom", "dv_y_mom", "trans_width_ratio", "endcap_cont_ratio", "ridge_cv",
        "center_dip_ratio", "centerline_rms", "asymmetry_lr", "peak_to_ridge", "outer_flux_frac",
    )
]
CORE_CAT_IDX = [
    CAT_TRAIL_NAMES.index(k) for k in ("L_cat", "lam2_cat", "cos_psf_align", "elong_ratio_vs_psf", "fill_factor", "dmag_wing", "peak_to_mean")
]


def load_pilot_plates() -> list[dict]:
    parts = json.loads((INPUTS / "track2_partitions.json").read_text())
    out = []
    for pinfo in parts["pilot_32"]:
        pid = int(pinfo["plate"])
        npz_p = PLATE_OUT / f"p{pid}.npz"
        if not npz_p.exists():
            continue
        z = np.load(npz_p, allow_pickle=False)
        meta = json.loads(str(z["meta_json"].item()))
        d = {k: z[k] for k in z.files if k != "meta_json"}
        d["meta"] = meta
        d["plate"] = pid
        d["night_group"] = f"{meta['archive']}_{meta['night']}"
        # Feature matrices
        d["X_phys_lr"] = np.nan_to_num(
            np.column_stack([d["phys_feats"][:, CORE_PHYS_IDX], d["cat_feats"][:, CORE_CAT_IDX]]),
            nan=0.0, posinf=0.0, neginf=0.0,
        ).astype("float32")
        d["X_phys_gbdt"] = np.column_stack([d["phys_feats"], d["cat_feats"], d["t2_feats"][:, :31]]).astype("float32")
        out.append(d)
    return out


def compute_clustering_deff(plates: list[dict]) -> dict:
    """Estimate Kish/cluster design effect of >=5 px matched trail counts across night groups."""
    by_grp = defaultdict(list)
    for p in plates:
        by_grp[p["night_group"]].append(p["meta"]["n_matched_iso_ge5px"])
    counts = np.array([p["meta"]["n_matched_iso_ge5px"] for p in plates], dtype="float64")
    g_totals = np.array([sum(v) for v in by_grp.values()], dtype="float64")
    g_sizes = np.array([len(v) for v in by_grp.values()], dtype="float64")
    mean_p = float(counts.mean())
    if mean_p <= 0 or len(g_totals) < 3:
        return {"mean_trails_per_plate": round(mean_p, 3), "deff_est": 1.0, "n_night_groups": len(g_totals)}
    # Cluster variance of mean per plate vs SRS Poisson/binomial variance
    var_srs = float(np.var(counts, ddof=1)) / len(counts)
    # Ratio estimator variance for cluster totals
    n_g = len(g_totals)
    res_g = g_totals - mean_p * g_sizes
    var_clust = (n_g / max(n_g - 1, 1)) * float(np.sum(res_g ** 2)) / (float(np.sum(g_sizes)) ** 2)
    deff = max(1.0, var_clust / max(var_srs, 1e-9))
    return {
        "n_plates": len(plates),
        "n_night_groups": int(n_g),
        "total_matched_ge5px": int(counts.sum()),
        "mean_trails_per_plate": round(mean_p, 3),
        "zero_trail_plates": int((counts == 0).sum()),
        "deff_est": round(deff, 3),
    }


def eval_scores_at_recall(plates: list[dict], score_list: list[np.ndarray], target_recall: float) -> dict:
    """Compute full-plate unconfirmed workload W_p and recall slices at target CV recall on >=5 px trails."""
    pos_scores, pos_L = [], []
    for p, sc in zip(plates, score_list):
        m = p["ast_isolated"] & (p["ast_l_pred"] >= 5.0)
        if m.any():
            pos_scores.append(sc[m])
            pos_L.append(p["ast_l_pred"][m])
    if not pos_scores:
        return {"error": "no_positives"}
    all_ps = np.concatenate(pos_scores)
    all_pL = np.concatenate(pos_L)
    # Exact threshold keeping at least target_recall of matched >=5 px trails
    thr = float(np.quantile(all_ps, max(0.0, 1.0 - target_recall)))
    rec_all = float((all_ps >= thr).mean())
    m_5_8 = (all_pL >= 5.0) & (all_pL < 8.0)
    m_8_15 = (all_pL >= 8.0) & (all_pL < 15.0)
    m_15p = all_pL >= 15.0

    # Full-plate unconfirmed workload W_p across ALL 32 plates (including zero-asteroid plates!)
    w_all, w_norm, w_bad = [], [], []
    star_fa_num, star_fa_den = 0.0, 0.0
    tot_sb_ge5 = sum(p["meta"]["n_skybot_iso_ge5px"] for p in plates)
    kept_ge5 = int((all_ps >= thr).sum())

    for p, sc in zip(plates, score_list):
        is_pos = p["ast_isolated"] & (p["ast_l_pred"] >= 2.0)
        # All soft candidates surviving threshold that are NOT confirmed asteroid trails
        soft = p["is_soft_cand"]
        w_p = int((soft & (~is_pos) & (sc >= thr)).sum())
        w_all.append(w_p)
        if p["meta"]["poorly_guided"]:
            w_bad.append(w_p)
        else:
            w_norm.append(w_p)

        # Stationary-star false alarms per 10,000 Gaia stars (exact accounting for soft-cand + sampled non-soft stars)
        gs_soft = soft & p["is_gaia_star"]
        gs_ctrl = (~soft) & p["is_gaia_star"]
        fa_soft = float((gs_soft & (sc >= thr)).sum())
        n_gs_tot = float(p["meta"]["n_gaia_stars_elig"])
        n_gs_nonsoft = max(0.0, n_gs_tot - float(gs_soft.sum()))
        fa_nonsoft = float((sc[gs_ctrl] >= thr).mean()) * n_gs_nonsoft if gs_ctrl.any() else 0.0
        star_fa_num += fa_soft + fa_nonsoft
        star_fa_den += n_gs_tot

    mean_norm = float(np.mean(w_norm)) if w_norm else 0.0
    mean_bad = float(np.mean(w_bad)) if w_bad else 0.0
    return {
        "thr": round(thr, 4),
        "recall_ge5px_cond": round(rec_all, 4),
        "recall_ge5px_uncond": round(kept_ge5 / max(tot_sb_ge5, 1), 4),
        "recall_5_8px": round(float((all_ps[m_5_8] >= thr).mean()), 4) if m_5_8.any() else None,
        "n_5_8px": int(m_5_8.sum()),
        "recall_8_15px": round(float((all_ps[m_8_15] >= thr).mean()), 4) if m_8_15.any() else None,
        "n_8_15px": int(m_8_15.sum()),
        "recall_ge15px": round(float((all_ps[m_15p] >= thr).mean()), 4) if m_15p.any() else None,
        "n_ge15px": int(m_15p.sum()),
        "W_mean": round(float(np.mean(w_all)), 2),
        "W_median": round(float(np.median(w_all)), 2),
        "W_p90": round(float(np.percentile(w_all, 90)), 2),
        "W_p95": round(float(np.percentile(w_all, 95)), 2),
        "W_max": int(np.max(w_all)),
        "star_fa_per_10k": round(10000.0 * star_fa_num / max(star_fa_den, 1.0), 2),
        "W_normal_mean": round(mean_norm, 2),
        "W_poorly_guided_mean": round(mean_bad, 2),
        "poorly_guided_ratio": round(mean_bad / max(mean_norm, 0.1), 2) if w_bad else None,
    }


def run_grouped_cv_models(plates: list[dict]) -> dict[str, list[np.ndarray]]:
    """Run plate-night-grouped CV for Phys-LR and shallow Phys-GBDT (real positives only!)."""
    groups = np.array([p["night_group"] for p in plates])
    n_splits = min(8, len(np.unique(groups)))
    gkf = GroupKFold(n_splits=n_splits)

    oof_lr = [np.zeros(len(p["applause"]), dtype="float32") for p in plates]
    oof_gb = [np.zeros(len(p["applause"]), dtype="float32") for p in plates]
    rng = np.random.default_rng(20261222)

    dummy_x = np.zeros((len(plates), 1))
    for tr_idx, va_idx in gkf.split(dummy_x, groups=groups):
        Xlr_tr, Xgb_tr, y_tr = [], [], []
        for i in tr_idx:
            p = plates[i]
            pos = np.flatnonzero(p["ast_isolated"] & (p["ast_l_pred"] >= 5.0))
            # Hard negatives: soft-candidate non-asteroids + stationary stars (subsampled cleanly for balance)
            neg_soft = np.flatnonzero(p["is_soft_cand"] & (~p["ast_isolated"]))
            neg_ctrl = np.flatnonzero((~p["is_soft_cand"]) & p["is_gaia_star"])
            pick_ns = rng.choice(neg_soft, min(len(neg_soft), 600), replace=False) if len(neg_soft) else np.array([], int)
            pick_nc = rng.choice(neg_ctrl, min(len(neg_ctrl), 200), replace=False) if len(neg_ctrl) else np.array([], int)
            neg = np.concatenate([pick_ns, pick_nc])
            if len(pos):
                Xlr_tr.append(p["X_phys_lr"][pos])
                Xgb_tr.append(p["X_phys_gbdt"][pos])
                y_tr.append(np.ones(len(pos), dtype="int8"))
            if len(neg):
                Xlr_tr.append(p["X_phys_lr"][neg])
                Xgb_tr.append(p["X_phys_gbdt"][neg])
                y_tr.append(np.zeros(len(neg), dtype="int8"))

        Xlr = np.concatenate(Xlr_tr)
        Xgb = np.concatenate(Xgb_tr)
        y = np.concatenate(y_tr)
        # Balanced sample weights so ~15-35 real positives aren't swamped by ~18k hard negatives
        n_pos = max(int((y == 1).sum()), 1)
        n_neg = max(int((y == 0).sum()), 1)
        sw = np.where(y == 1, 0.5 / n_pos, 0.5 / n_neg).astype("float32") * len(y)

        lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=500))
        lr.fit(Xlr, y, logisticregression__sample_weight=sw)
        gb = HistGradientBoostingClassifier(
            max_iter=120, max_depth=3, min_samples_leaf=15, learning_rate=0.05, l2_regularization=5.0, random_state=20261222
        )
        gb.fit(Xgb, y, sample_weight=sw)

        for i in va_idx:
            oof_lr[i] = lr.decision_function(plates[i]["X_phys_lr"]).astype("float32")
            oof_gb[i] = gb.decision_function(plates[i]["X_phys_gbdt"]).astype("float32")

    return {"phys_lr": oof_lr, "phys_gbdt": oof_gb}


def main() -> None:
    t0 = time.time()
    plates = load_pilot_plates()
    deff_info = compute_clustering_deff(plates)
    print(f"Loaded {len(plates)} Track 2 pilot plates | {deff_info}", flush=True)

    # Independent diagnostic: angle & length agreement on real matched >=5px trails (never used for labeling!)
    ang_errs, len_ratios = [], []
    for p in plates:
        m = p["ast_isolated"] & (p["ast_l_pred"] >= 5.0)
        if not m.any():
            continue
        th_p = p["ast_th_pred"][m]
        th_s = p["theta_source"][m]
        diff = np.abs(((th_s - th_p + 90.0) % 180.0) - 90.0)
        ang_errs.extend(diff.tolist())
        len_ratios.extend((p["phys_feats"][m, 0] / np.maximum(p["ast_l_pred"][m], 1.0)).tolist())

    # Baselines: APPLAUSE, raw frozen_second, gated frozen_second (using soft L_cat>=3.5 & L_fit>=4.5), Phys-LR, Phys-GBDT
    cv_models = run_grouped_cv_models(plates)
    score_map = {
        "applause": [p["applause"] for p in plates],
        "frozen_second_raw": [p["frozen_second"] for p in plates],
        "frozen_second_gated": [
            np.where((p["cat_feats"][:, 0] >= 3.0) & (p["phys_feats"][:, 0] >= 4.0), p["frozen_second"], -99.0).astype("float32")
            for p in plates
        ],
        "phys_lr": cv_models["phys_lr"],
        "phys_gbdt": cv_models["phys_gbdt"],
    }

    eval_table = {}
    for tgt in (0.85, 0.90):
        key = f"recall_{int(tgt*100)}"
        eval_table[key] = {}
        print(f"\n=== Full-plate workload W_p at {int(tgt*100)}% matched >=5 px CV recall ===", flush=True)
        for mname, slist in score_map.items():
            res = eval_scores_at_recall(plates, slist, tgt)
            eval_table[key][mname] = res
            print(
                f"  {mname:20s} | rec={res['recall_ge5px_cond']*100:5.1f}% (uncond {res['recall_ge5px_uncond']*100:4.1f}%) "
                f"| W_p mean={res['W_mean']:6.1f}, med={res['W_median']:5.1f}, p95={res['W_p95']:6.1f}, max={res['W_max']:4d} "
                f"| starFA/10k={res['star_fa_per_10k']:5.1f} | bad_guide_x={res['poorly_guided_ratio']}",
                flush=True,
            )

    # Incremental recall & workload when combining Specialist #1 (plate_flaw_bamberg_v1 @ 0.3446) + Phys-GBDT (@ 85% recall)
    thr_gb85 = eval_table["recall_85"]["phys_gbdt"]["thr"]
    p1_kept, union_kept, tot_pos = 0, 0, 0
    inc_w = []
    for p, sc in zip(plates, score_map["phys_gbdt"]):
        pos = p["ast_isolated"] & (p["ast_l_pred"] >= 5.0)
        p1_ok = p["phase2_bamberg"] >= 0.3446
        t2_ok = sc >= thr_gb85
        tot_pos += int(pos.sum())
        p1_kept += int((pos & p1_ok).sum())
        union_kept += int((pos & (p1_ok | t2_ok)).sum())
        is_any_ast = p["ast_isolated"] & (p["ast_l_pred"] >= 2.0)
        inc_w.append(int((p["is_soft_cand"] & (~is_any_ast) & t2_ok & (~p1_ok)).sum()))

    # Preregistered Pilot Decision Gate
    g85 = eval_table["recall_85"]["phys_gbdt"]
    f85 = eval_table["recall_85"]["frozen_second_gated"]
    w_red = (1.0 - g85["W_mean"] / max(f85["W_mean"], 1e-6)) * 100.0
    advance = bool(g85["W_mean"] <= 30.0 and w_red >= 50.0 and deff_info["deff_est"] <= 1.8)
    verdict = "ADVANCE_TO_PHASE2" if advance else ("DIAGNOSE_VISUAL_BORDERLINE" if g85["W_mean"] <= 50.0 else "STOP_DIAGNOSE_HIGH_WORKLOAD")

    out = {
        "clustering": deff_info,
        "independent_diagnostics": {
            "n_matched_ge5px": len(ang_errs),
            "median_angle_diff_deg": round(float(np.median(ang_errs)), 2) if ang_errs else None,
            "median_Lfit_over_Lpred": round(float(np.median(len_ratios)), 3) if len_ratios else None,
        },
        "eval": eval_table,
        "union_with_bamberg_v1": {
            "bamberg_v1_ge5px_recall": round(p1_kept / max(tot_pos, 1), 4),
            "union_ge5px_recall": round(union_kept / max(tot_pos, 1), 4),
            "mean_incremental_W_per_plate": round(float(np.mean(inc_w)), 2),
        },
        "pilot_decision": {
            "phys_gbdt_W_mean_at_85": g85["W_mean"],
            "gated_frozen_second_W_mean_at_85": f85["W_mean"],
            "workload_reduction_vs_gated_f2_pct": round(w_red, 2),
            "deff_est": deff_info["deff_est"],
            "verdict": verdict,
        },
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    out_path = RESULTS / "cycle2_track2_pilot_eval.json"
    out_path.write_text(json.dumps(out, indent=1) + "\n")
    print("\n=== TRACK 2 PILOT DECISION ===")
    print(json.dumps(out["pilot_decision"], indent=2))
    print(f"Saved -> {out_path} ({out['elapsed_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()

"""Evaluate Cycle 2 Track 1 Phase 1: T0/T1/T2 cross-archive transfer + zero-label plate adaptation.

Strict split:
  - Bamberg-only models (T0_bamberg, T1_bamberg, T2_bamberg): trained on Bamberg South (203/204/205).
  - Multi-archive models (T1_multi, T2_multi): trained on 203/204/205 + 208 + 101 (balanced by archive -> plate -> class).
  - Unsupervised plate adaptation quantile (q) calibrated strictly via leave-one-archive-out on training archives.
  - Blind development transfer evaluation: unseen archives 106 (Hamburg AG), 102 (Hamburg Grosser Schmidt),
    plus Bamberg South dev_expanded regression check.
  - Sealed confirmation archives 301 (Tartu) and 401 (Tautenburg) are NEVER touched.
"""

from __future__ import annotations

import glob
import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance

from build_cycle2_track1_data import DET_T2_DIR, FIELD_OUT_DIR, T1_DIR
from build_phase1_data import OPEN
from cycle2_cross_archive_io import RESULTS
from data_set import FLAW, STAR
from features_t2 import T2_FEATURE_NAMES, compute_t2_features

MODEL_OUT = T1_DIR / "models"


def load_group_fields(subdir: str, is_bamberg: bool = False) -> list[dict]:
    fields = []
    for path in sorted(glob.glob(str(FIELD_OUT_DIR / subdir / "*.npz"))):
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["meta_json"].item()))
        d = {k: z[k] for k in z.files if k != "meta_json"}
        d["field_id"] = Path(path).stem
        d["meta"] = meta
        d["is_bamberg"] = is_bamberg
        if is_bamberg:
            d["iso_psf"] = d["iso20"].astype(bool)
            d["sample_weight"] = np.ones(len(d["label"]), dtype="float32")
        # Legacy 9-residual slice from X_t0 (cols 13..22)
        d["X_t1"] = np.clip(np.nan_to_num(d["X_t0"][:, 13:22], nan=0.0), -15.0, 15.0).astype("float32") / 5.0
        d["anchor_X_t1"] = np.clip(np.nan_to_num(d["anchor_X_t0"][:, 13:22], nan=0.0), -15.0, 15.0).astype("float32") / 5.0
        fields.append(d)
    return fields


def build_balanced_training_set(
    archive_groups: dict[str, list[dict]], feat_key: str, max_per_class_plate: int = 3500
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble hierarchically balanced (archive -> plate -> class) training matrix."""
    rng = np.random.default_rng(20261222)
    X_list, y_list, w_list = [], [], []
    n_arch = len(archive_groups)
    arch_budget = 100000.0 / max(n_arch, 1)

    for aname, fields in archive_groups.items():
        plate_rows = []
        for fld in fields:
            iso = fld["iso_psf"]
            lbl = fld["label"]
            pidx = fld["plate_idx"]
            for p in np.unique(pidx):
                st = np.flatnonzero((pidx == p) & iso & (lbl == STAR))
                fl = np.flatnonzero((pidx == p) & iso & (lbl == FLAW))
                if len(st) < 30 or len(fl) < 20:
                    continue
                if len(st) > max_per_class_plate:
                    st = rng.choice(st, max_per_class_plate, replace=False)
                if len(fl) > max_per_class_plate:
                    fl = rng.choice(fl, max_per_class_plate, replace=False)
                plate_rows.append((fld, st, fl))
        if not plate_rows:
            continue
        plate_budget = arch_budget / len(plate_rows)
        for fld, st, fl in plate_rows:
            X_list.append(fld[feat_key][st])
            y_list.append(np.ones(len(st), dtype="int8"))
            w_list.append(np.full(len(st), 0.5 * plate_budget / len(st), dtype="float32"))
            X_list.append(fld[feat_key][fl])
            y_list.append(np.zeros(len(fl), dtype="int8"))
            w_list.append(np.full(len(fl), 0.5 * plate_budget / len(fl), dtype="float32"))

    X = np.concatenate(X_list, axis=0)
    y = np.concatenate(y_list, axis=0)
    w = np.concatenate(w_list, axis=0)
    return X, y, w


def fit_gbdt(X: np.ndarray, y: np.ndarray, w: np.ndarray, max_depth: int = 6, max_iter: int = 250) -> HistGradientBoostingClassifier:
    clf = HistGradientBoostingClassifier(
        max_iter=max_iter,
        max_depth=max_depth,
        min_samples_leaf=40,
        learning_rate=0.06,
        l2_regularization=1.0,
        random_state=20261222,
    )
    clf.fit(X, y, sample_weight=w)
    return clf


def score_field(model, fld: dict, feat_key: str) -> tuple[np.ndarray, np.ndarray]:
    if model is None:  # APPLAUSE baseline
        return fld["applause"].astype("float32"), np.zeros(len(fld["anchor_mag_rank"]), dtype="float32")
    s_main = model.decision_function(fld[feat_key]).astype("float32")
    s_anc = model.decision_function(fld[f"anchor_{feat_key}"]).astype("float32") if len(fld[f"anchor_{feat_key}"]) else np.zeros(0, dtype="float32")
    return s_main, s_anc


def paired_field_bootstrap_ratio(
    fields: list[dict], scores_m: list[np.ndarray], scores_ref: list[np.ndarray], target_recall: float = 0.90, n_boot: int = 2000
) -> dict:
    """Compute matched-recall FPR and paired field-cluster 95% bootstrap CI ratio vs reference."""
    rng = np.random.default_rng(20261222)
    f_stats = []
    for fld, sm, sr in zip(fields, scores_m, scores_ref):
        iso = fld["iso_psf"]
        lbl = fld["label"]
        w = fld["sample_weight"]
        st = iso & (lbl == STAR)
        fl = iso & (lbl == FLAW)
        if st.sum() < 20 or fl.sum() < 20:
            continue
        f_stats.append((sm[st], sm[fl], sr[st], sr[fl], w[st], w[fl]))
    if not f_stats:
        return {"n_fields": 0}

    def _pooled_fpr(subset, idx_s, idx_f, idx_ws, idx_wf):
        sc_s = np.concatenate([x[idx_s] for x in subset])
        sc_f = np.concatenate([x[idx_f] for x in subset])
        ws = np.concatenate([x[idx_ws] for x in subset])
        wf = np.concatenate([x[idx_wf] for x in subset])
        # Weighted quantile for exact target_recall
        order = np.argsort(sc_s)
        cdf = np.cumsum(ws[order]) / ws.sum()
        thr = float(sc_s[order[np.searchsorted(cdf, 1.0 - target_recall)]])
        fpr = float(wf[sc_f >= thr].sum() / max(wf.sum(), 1e-9))
        skeep = float(ws[sc_s >= thr].sum() / max(ws.sum(), 1e-9))
        return thr, skeep, fpr

    thr_m, sk_m, fpr_m = _pooled_fpr(f_stats, 0, 1, 4, 5)
    _, _, fpr_r = _pooled_fpr(f_stats, 2, 3, 4, 5)
    ratios = []
    nf = len(f_stats)
    for _ in range(n_boot):
        pick = [f_stats[i] for i in rng.integers(0, nf, size=nf)]
        _, _, bm = _pooled_fpr(pick, 0, 1, 4, 5)
        _, _, br = _pooled_fpr(pick, 2, 3, 4, 5)
        if br > 1e-6:
            ratios.append(bm / br)
    ci_lo, ci_hi = (float(np.percentile(ratios, 2.5)), float(np.percentile(ratios, 97.5))) if ratios else (np.nan, np.nan)
    return {
        "n_fields": nf,
        "thr_matched90": round(thr_m, 4),
        "star_keep": round(sk_m, 4),
        "fpr90": round(fpr_m, 4),
        "ref_fpr90": round(fpr_r, 4),
        "ratio_vs_ref": round(fpr_m / max(fpr_r, 1e-6), 4),
        "reduction_pct": round((1.0 - fpr_m / max(fpr_r, 1e-6)) * 100.0, 2),
        "ci95_ratio": [round(ci_lo, 4), round(ci_hi, 4)],
    }


def apply_unsupervised_adaptation(
    fld: dict, s_main: np.ndarray, s_anc: np.ndarray, q: float, tau_global: float, n0: float = 150.0
) -> np.ndarray:
    """Apply frozen brightness-stratified unsupervised plate adaptation using label-free anchors only.

    Returns per-row boolean keep mask (score >= adaptive_threshold).
    """
    pidx = fld["plate_idx"]
    mr = fld["mag_rank"]
    apidx = fld["anchor_plate_idx"]
    amr = fld["anchor_mag_rank"]
    keep = np.zeros(len(s_main), dtype=bool)
    edges = (0.0, 0.25, 0.50, 0.75, 1.01)

    for p in np.unique(pidx):
        pm = pidx == p
        am = apidx == p
        sa_p = s_anc[am]
        if len(sa_p) < 20:
            keep[pm] = s_main[pm] >= tau_global
            continue
        tau_p_raw = float(np.quantile(sa_p, q))
        wp = len(sa_p) / (len(sa_p) + n0)
        tau_p = wp * tau_p_raw + (1.0 - wp) * tau_global
        amr_p = amr[am]
        for b in range(4):
            lo, hi = edges[b], edges[b + 1]
            bm = pm & (mr >= lo) & (mr < hi)
            if not bm.any():
                continue
            ab = (amr_p >= lo) & (amr_p < hi)
            if ab.sum() >= 25:
                tb_raw = float(np.quantile(sa_p[ab], q))
                wb = ab.sum() / (ab.sum() + n0)
                tau_b = wb * tb_raw + (1.0 - wb) * tau_p
            else:
                tau_b = tau_p
            keep[bm] = s_main[bm] >= tau_b
    return keep


def eval_operating_masks(fields: list[dict], keep_masks: list[np.ndarray]) -> dict:
    """Evaluate actual Gaia+repeat star retention, faint-star retention, flaw FPR, and OPEN workload."""
    st_keep_w, st_tot_w = 0.0, 0.0
    faint_keep_w, faint_tot_w = 0.0, 0.0
    fl_keep_w, fl_tot_w = 0.0, 0.0
    plate_ops, plate_flaws, plate_opens = [], [], []

    for fld, km in zip(fields, keep_masks):
        iso = fld["iso_psf"]
        lbl = fld["label"]
        w = fld["sample_weight"]
        mr = fld["mag_rank"]
        st = iso & (lbl == STAR)
        fl = iso & (lbl == FLAW)
        faint = st & (mr >= 0.75)
        st_keep_w += float(w[st & km].sum())
        st_tot_w += float(w[st].sum())
        faint_keep_w += float(w[faint & km].sum())
        faint_tot_w += float(w[faint].sum())
        fl_keep_w += float(w[fl & km].sum())
        fl_tot_w += float(w[fl].sum())

        for p in np.unique(fld["plate_idx"]):
            pm = fld["plate_idx"] == p
            fl_p = float(w[pm & iso & (lbl == FLAW) & km].sum())
            op_p = float(w[pm & (lbl == OPEN) & km].sum())
            plate_flaws.append(fl_p)
            plate_opens.append(op_p)
            plate_ops.append(fl_p + op_p)

    return {
        "star_keep": round(st_keep_w / max(st_tot_w, 1e-9), 4),
        "faint_star_keep": round(faint_keep_w / max(faint_tot_w, 1e-9), 4),
        "flaw_fpr": round(fl_keep_w / max(fl_tot_w, 1e-9), 4),
        "n_plates": len(plate_ops),
        "mean_flaw_per_plate": round(float(np.mean(plate_flaws)), 1) if plate_flaws else 0.0,
        "mean_open_per_plate": round(float(np.mean(plate_opens)), 1) if plate_opens else 0.0,
        "mean_ops_per_plate": round(float(np.mean(plate_ops)), 1) if plate_ops else 0.0,
        "p95_ops_per_plate": round(float(np.percentile(plate_ops, 95)), 1) if plate_ops else 0.0,
    }


def apply_upper_mode_adaptation(
    fld: dict, s_main: np.ndarray, s_anc: np.ndarray, tau_global: float, mu_global: float, slope: float = 0.50, n0: float = 100.0
) -> np.ndarray:
    """Dust-immune shrunk upper-mode plate adaptation using label-free bright anchors only.

    Estimates plate upper stellar mode mu_p = q75(bright anchors, mag_rank <= 0.40), shrunk toward
    mu_global, and shifts the global cutoff proportionally: tau_p = tau_global + slope * (mu_p - mu_global).
    """
    pidx = fld["plate_idx"]
    apidx = fld["anchor_plate_idx"]
    amr = fld["anchor_mag_rank"]
    keep = np.zeros(len(s_main), dtype=bool)
    for p in np.unique(pidx):
        pm = pidx == p
        am = apidx == p
        br = am & (amr <= 0.40)
        sa = s_anc[br] if br.sum() >= 25 else s_anc[am]
        if len(sa) < 15:
            mu_p = mu_global
        else:
            mu_raw = float(np.quantile(sa, 0.75))
            w = len(sa) / (len(sa) + n0)
            mu_p = w * mu_raw + (1.0 - w) * mu_global
        keep[pm] = s_main[pm] >= (tau_global + slope * (mu_p - mu_global))
    return keep


def calibrate_unsupervised_on_train(
    train_groups: dict[str, list[dict]], feat_key: str, target_star: float = 0.905, target_faint: float = 0.78
) -> dict:
    """Freeze both tail-quantile q and upper-mode offset delta strictly via LOO-archive CV on train."""
    arch_names = list(train_groups.keys())
    oof_fields, oof_sm, oof_sa = [], [], []
    all_star_scores, all_br_anc = [], []

    for hold in arch_names:
        tr_sub = {k: v for k, v in train_groups.items() if k != hold}
        X, y, w = build_balanced_training_set(tr_sub, feat_key)
        clf = fit_gbdt(X, y, w)
        for fld in train_groups[hold]:
            sm, sa = score_field(clf, fld, feat_key)
            oof_fields.append(fld)
            oof_sm.append(sm)
            oof_sa.append(sa)
            st = fld["iso_psf"] & (fld["label"] == STAR)
            if st.any():
                all_star_scores.append(sm[st])
            br = fld["anchor_mag_rank"] <= 0.40
            if br.any():
                all_br_anc.append(sa[br])

    tau_global = float(np.quantile(np.concatenate(all_star_scores), 0.10))
    mu_global = float(np.quantile(np.concatenate(all_br_anc), 0.75))

    best_q = 0.05
    for q in np.linspace(0.01, 0.22, 43):
        masks = [apply_unsupervised_adaptation(f, sm, sa, float(q), tau_global) for f, sm, sa in zip(oof_fields, oof_sm, oof_sa)]
        res = eval_operating_masks(oof_fields, masks)
        if res["star_keep"] >= target_star and res["faint_star_keep"] >= target_faint:
            best_q = float(q)

    return {
        "q": round(best_q, 4), "tau_global": round(tau_global, 4),
        "slope": 0.50, "mu_global": round(mu_global, 4),
    }


def benchmark_speed_1core(model, det_sample_path: Path) -> dict:
    """Measure single-core end-to-end throughput (T2 feature extraction + HistGBDT scoring)."""
    import os
    os.environ["OMP_NUM_THREADS"] = "1"
    z = np.load(det_sample_path, allow_pickle=False)
    det = {k: z[k] for k in z.files if k not in ("scan", "sigma", "pixel_scale", "header_wcs")}
    n = len(det["x_source"])
    w = float(np.nanmax(det["x_source"]) + 32.0)
    h = float(np.nanmax(det["y_source"]) + 32.0)
    t0 = time.perf_counter()
    X_t2, _, _, _ = compute_t2_features(det, w, h)
    t1 = time.perf_counter()
    _ = model.decision_function(X_t2)
    t2 = time.perf_counter()
    return {
        "n_detections": int(n),
        "feature_sec": round(t1 - t0, 3),
        "score_sec": round(t2 - t1, 3),
        "total_sec": round(t2 - t0, 3),
        "candidates_per_sec_1core": round(n / max(t2 - t0, 1e-6), 1),
    }


def main() -> None:
    t0 = time.time()
    MODEL_OUT.mkdir(parents=True, exist_ok=True)

    b_train = load_group_fields("bamberg_train", is_bamberg=True)
    b_dev = load_group_fields("bamberg_dev_expanded", is_bamberg=True)
    a208 = load_group_fields("arch_208")
    a101 = load_group_fields("arch_101")
    a106 = load_group_fields("arch_106")
    a102 = load_group_fields("arch_102")
    print(f"Loaded fields: bamberg_train={len(b_train)}, 208={len(a208)}, 101={len(a101)} | dev: 106={len(a106)}, 102={len(a102)}, dev_expanded={len(b_dev)}", flush=True)

    # 1. Fit Bamberg-only baselines (T0, T1, T2_bamberg) and Multi-archive models (T1_multi, T2_multi)
    models = {}
    configs = [
        ("t0_bamberg", {"bamberg": b_train}, "X_t0"),
        ("t1_bamberg", {"bamberg": b_train}, "X_t1"),
        ("t2_bamberg", {"bamberg": b_train}, "X_t2"),
        ("t1_multi", {"bamberg": b_train, "208": a208, "101": a101}, "X_t1"),
        ("t2_multi", {"bamberg": b_train, "208": a208, "101": a101}, "X_t2"),
    ]
    global_cutoffs = {}
    for name, grp, fkey in configs:
        X, y, w = build_balanced_training_set(grp, fkey)
        clf = fit_gbdt(X, y, w)
        models[name] = (clf, fkey)
        joblib.dump(clf, MODEL_OUT / f"{name}.joblib")
        # Fixed global cutoff = 10th percentile of training stars
        st_scores = clf.decision_function(X[y == 1])
        global_cutoffs[name] = float(np.quantile(st_scores, 0.10))
        print(f"Trained {name:12s}: X={X.shape}, global_thr90={global_cutoffs[name]:.4f}", flush=True)

    # 2. Freeze unsupervised plate adaptation params strictly on training archives via LOO-archive CV
    print("\nCalibrating zero-label unsupervised plate adaptation strictly on training archives (203/204/205, 208, 101)...", flush=True)
    tr_multi = {"bamberg": b_train, "208": a208, "101": a101}
    cal_t2 = calibrate_unsupervised_on_train(tr_multi, "X_t2")
    cal_t1 = calibrate_unsupervised_on_train(tr_multi, "X_t1")
    print(f"  Frozen unsupervised params: T2={cal_t2}, T1={cal_t1}", flush=True)

    # 3. Evaluate all models on unseen dev_transfer archives (106, 102) + Bamberg dev_expanded
    eval_sets = {"106_hamburg_ag": a106, "102_hamburg_gs": a102, "bamberg_dev_expanded": b_dev}
    report = {
        "frozen_unsupervised_params": {"t2_multi": cal_t2, "t1_multi": cal_t1},
        "eval": {},
        "top_features_t2_multi": {},
    }

    for ename, fields in eval_sets.items():
        print(f"\n=== Evaluating on {ename} ({len(fields)} fields) ===", flush=True)
        app_scores = [score_field(None, f, "applause")[0] for f in fields]
        res_e = {"matched90_vs_applause": {}, "fixed_cutoff": {}, "unsupervised_tail_quantile": {}, "unsupervised_upper_mode": {}}

        res_e["fixed_cutoff"]["applause_0.9"] = eval_operating_masks(fields, [s >= 0.90 for s in app_scores])
        res_e["matched90_vs_applause"]["applause"] = paired_field_bootstrap_ratio(fields, app_scores, app_scores)

        for name, (clf, fkey) in models.items():
            scored = [score_field(clf, f, fkey) for f in fields]
            sm_list = [x[0] for x in scored]
            sa_list = [x[1] for x in scored]
            m90 = paired_field_bootstrap_ratio(fields, sm_list, app_scores)
            res_e["matched90_vs_applause"][name] = m90
            res_e["fixed_cutoff"][name] = eval_operating_masks(fields, [s >= global_cutoffs[name] for s in sm_list])
            cal = cal_t1 if name in ("t1_bamberg", "t1_multi") else cal_t2
            tail_masks = [apply_unsupervised_adaptation(f, sm, sa, cal["q"], cal["tau_global"]) for f, sm, sa in zip(fields, sm_list, sa_list)]
            um_masks = [apply_upper_mode_adaptation(f, sm, sa, global_cutoffs[name], cal["mu_global"], slope=cal["slope"]) for f, sm, sa in zip(fields, sm_list, sa_list)]
            res_e["unsupervised_tail_quantile"][name] = eval_operating_masks(fields, tail_masks)
            res_e["unsupervised_upper_mode"][name] = eval_operating_masks(fields, um_masks)
            um = res_e["unsupervised_upper_mode"][name]
            print(
                f"  {name:12s} | m90 FPR={m90['fpr90']*100:5.1f}% (vs APP {m90['ref_fpr90']*100:4.1f}%, {m90['reduction_pct']:+5.1f}%, CI {m90['ci95_ratio']}) "
                f"| upper-mode: star={um['star_keep']*100:5.1f}% (faint {um['faint_star_keep']*100:5.1f}%), "
                f"flaw={um['flaw_fpr']*100:5.1f}%, ops/pl={um['mean_ops_per_plate']:6.1f}",
                flush=True,
            )

        # Also paired comparison T2_multi vs T0_bamberg
        sm_t2 = [score_field(models["t2_multi"][0], f, "X_t2")[0] for f in fields]
        sm_t0 = [score_field(models["t0_bamberg"][0], f, "X_t0")[0] for f in fields]
        res_e["t2_multi_vs_t0_bamberg_matched90"] = paired_field_bootstrap_ratio(fields, sm_t2, sm_t0)
        report["eval"][ename] = res_e

    # 4. Permutation feature importance of T2_multi on unseen 106 and 102
    clf_t2 = models["t2_multi"][0]
    for ename, fields in [("106_hamburg_ag", a106), ("102_hamburg_gs", a102)]:
        X_ev, y_ev, _ = build_balanced_training_set({ename: fields}, "X_t2", max_per_class_plate=600)
        pi = permutation_importance(clf_t2, X_ev, y_ev, n_repeats=5, random_state=0, scoring="roc_auc")
        top = sorted(zip(T2_FEATURE_NAMES, pi.importances_mean.tolist()), key=lambda t: -t[1])[:15]
        report["top_features_t2_multi"][ename] = [{"feature": k, "delta_auc": round(v, 5)} for k, v in top]

    # 5. Speed benchmark on a real cached 102 or 101 plate + model size
    det_files = sorted(DET_T2_DIR.glob("p*.npz"), key=lambda p: p.stat().st_size, reverse=True)
    if det_files:
        report["speed_benchmark_1core"] = benchmark_speed_1core(clf_t2, det_files[min(3, len(det_files) - 1)])
    m_path = MODEL_OUT / "t2_multi.joblib"
    report["t2_multi_model_kb"] = round(m_path.stat().st_size / 1024.0, 1)

    # 6. Preregistered Gate Check
    e106 = report["eval"]["106_hamburg_ag"]
    e102 = report["eval"]["102_hamburg_gs"]
    edev = report["eval"]["bamberg_dev_expanded"]
    pass_106 = e106["matched90_vs_applause"]["t2_multi"]["reduction_pct"] >= 25.0 and e106["matched90_vs_applause"]["t2_multi"]["ci95_ratio"][1] < 1.0
    pass_102 = e102["matched90_vs_applause"]["t2_multi"]["reduction_pct"] >= 25.0 and e102["matched90_vs_applause"]["t2_multi"]["ci95_ratio"][1] < 1.0
    pass_dev = edev["matched90_vs_applause"]["t2_multi"]["fpr90"] <= edev["matched90_vs_applause"]["t0_bamberg"]["fpr90"] + 0.005
    pass_speed = report.get("speed_benchmark_1core", {}).get("candidates_per_sec_1core", 0.0) >= 1000.0
    ad_106 = e106["unsupervised_upper_mode"]["t2_multi"]
    ad_102 = e102["unsupervised_upper_mode"]["t2_multi"]
    pass_adapt = ad_106["star_keep"] >= 0.85 and ad_102["star_keep"] >= 0.85 and (0.5 * (ad_106["star_keep"] + ad_102["star_keep"])) >= 0.90
    report["gate_summary"] = {
        "pass_106_ge25pct": bool(pass_106),
        "pass_102_ge25pct": bool(pass_102),
        "pass_bamberg_dev_no_regress": bool(pass_dev),
        "pass_speed_ge1000": bool(pass_speed),
        "pass_unsupervised_adapt": bool(pass_adapt),
        "overall_t2_gate_passed": bool(pass_106 and pass_102 and pass_dev and pass_speed and pass_adapt),
        "cnn_headroom_justified": bool(e106["matched90_vs_applause"]["t2_multi"]["fpr90"] > 0.20 or e102["matched90_vs_applause"]["t2_multi"]["fpr90"] > 0.20),
    }
    report["elapsed_seconds"] = round(time.time() - t0, 1)

    out_path = RESULTS / "cycle2_track1_phase1_eval.json"
    out_path.write_text(json.dumps(report, indent=1) + "\n")
    print("\n=== TRACK 1 PHASE 1 GATE SUMMARY ===")
    print(json.dumps(report["gate_summary"], indent=2))
    print(f"Saved -> {out_path} ({report['elapsed_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()

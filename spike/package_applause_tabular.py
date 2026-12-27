"""Export frozen T2_multi to ONNX, verify parity/speed, build worked sample, config, and Pareto visuals.

Outputs:
  - plate_flaw_applause_tabular_v1.onnx (exact ai.onnx.ml TreeEnsembleRegressor, ~481 KB, zero pickle)
  - config_applause_tabular.json (feature contract, locked modes, scope, parity and speed benchmark)
  - examples/applause_catalog_sample.npz (<1 MB full real sealed Tartu 301 plate p50045)
  - eval/pareto_applause_tabular_metrics.csv
  - eval/pareto_cross_archive_flaws.{png,svg}
  - eval/pareto_cross_archive_latency.{png,svg}
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper
from scipy.spatial import cKDTree

from build_cycle2_track1_data import T1_DIR
from build_phase1_data import OPEN
from cycle2_confirm_401_io import DET_CONF_DIR, FIELD_CONF_DIR
from cycle2_cross_archive_io import INPUTS, RESULTS
from data_set import FLAW, STAR
from features_t2 import T2_FEATURE_NAMES, T2_SOURCE_COLS, compute_t2_features

ROOT = Path(__file__).resolve().parent.parent
EXPECTED_JOBLIB_SHA256 = "7c226b29c149957aaca59959a8e77c139cd975c42a66c941a13e6f36419993c1"
TAU_GLOBAL = 0.1959
MU_GLOBAL = 5.1125
ADAPT_SLOPE = 0.50
ADAPT_N0 = 100.0


def export_t2_onnx() -> tuple[Path, dict]:
    """Convert frozen HistGradientBoostingClassifier t2_multi.joblib to exact ONNX TreeEnsembleRegressor."""
    joblib_path = T1_DIR / "models" / "t2_multi.joblib"
    joblib_sha = hashlib.sha256(joblib_path.read_bytes()).hexdigest()
    assert joblib_sha == EXPECTED_JOBLIB_SHA256, f"Frozen t2_multi.joblib SHA-256 mismatch: {joblib_sha}"
    clf = joblib.load(joblib_path)

    n_feat = int(clf.n_features_in_)
    base_val = float(clf._baseline_prediction.ravel()[0])
    t_ids, n_ids, f_ids, vals, modes, true_ids, false_ids, miss_true = [], [], [], [], [], [], [], []
    tgt_tids, tgt_nids, tgt_ids, tgt_w = [], [], [], []

    for tid, pred_arr in enumerate(clf._predictors):
        nodes = pred_arr[0].nodes
        assert not nodes["is_categorical"].any(), "Categorical splits not expected in T2_multi"
        for nid, nd in enumerate(nodes):
            t_ids.append(tid)
            n_ids.append(nid)
            if nd["is_leaf"]:
                f_ids.append(0)
                vals.append(0.0)
                modes.append("LEAF")
                true_ids.append(0)
                false_ids.append(0)
                miss_true.append(0)
                tgt_tids.append(tid)
                tgt_nids.append(nid)
                tgt_ids.append(0)
                tgt_w.append(float(nd["value"]))
            else:
                f_ids.append(int(nd["feature_idx"]))
                # Exact floor in float32 ensures float64(x) <= t64 iff x <= t32 for every float32 x
                t64 = float(nd["num_threshold"])
                t32 = np.float32(t64)
                if float(t32) > t64:
                    t32 = np.nextafter(t32, np.float32(-np.inf))
                vals.append(float(t32))
                modes.append("BRANCH_LEQ")
                true_ids.append(int(nd["left"]))
                false_ids.append(int(nd["right"]))
                miss_true.append(int(nd["missing_go_to_left"]))

    node = helper.make_node(
        "TreeEnsembleRegressor",
        inputs=["features"],
        outputs=["logit"],
        domain="ai.onnx.ml",
        n_targets=1,
        post_transform="NONE",
        base_values=[base_val],
        nodes_treeids=t_ids,
        nodes_nodeids=n_ids,
        nodes_featureids=f_ids,
        nodes_values=vals,
        nodes_modes=modes,
        nodes_truenodeids=true_ids,
        nodes_falsenodeids=false_ids,
        nodes_missing_value_tracks_true=miss_true,
        target_treeids=tgt_tids,
        target_nodeids=tgt_nids,
        target_ids=tgt_ids,
        target_weights=tgt_w,
    )
    graph = helper.make_graph(
        [node],
        "plate_flaw_applause_tabular_v1",
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, ["batch", n_feat])],
        [helper.make_tensor_value_info("logit", TensorProto.FLOAT, ["batch", 1])],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("ai.onnx.ml", 3)],
        ir_version=9,
    )
    model.producer_name = "13fragments/plate-flaw-classifier"
    model.producer_version = "2.0.0"
    onnx.checker.check_model(model)

    onnx_path = ROOT / "plate_flaw_applause_tabular_v1.onnx"
    onnx_path.write_bytes(model.SerializeToString())

    # Verify parity and 1-core CPU speed on full 5-strip Tautenburg plate p71826 (131,275 detections)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])

    z401 = np.load(DET_CONF_DIR / "p71826_full.npz", allow_pickle=False)
    X_401 = z401["X_t2"].astype("float32")
    feat_sec_401 = float(z401["t2_feat_sec"].item())

    t0 = time.perf_counter()
    sk_401 = clf.decision_function(X_401).astype("float64")
    dt_sk = time.perf_counter() - t0

    _ = sess.run(["logit"], {"features": X_401[:32]})
    t0 = time.perf_counter()
    ox_401 = sess.run(["logit"], {"features": X_401})[0].ravel().astype("float64")
    dt_ox = time.perf_counter() - t0

    max_diff = float(np.max(np.abs(sk_401 - ox_401)))
    flips = int(((sk_401 >= TAU_GLOBAL) != (ox_401 >= TAU_GLOBAL)).sum())
    single_out = float(sess.run(["logit"], {"features": X_401[42:43]})[0].ravel()[0])
    singleton_diff = abs(float(ox_401[42]) - single_out)

    # Explicit 15% random NaN stress test
    rng = np.random.default_rng(20261226)
    X_nan = X_401[:4096].copy()
    X_nan[rng.random(X_nan.shape) < 0.15] = np.nan
    nan_diff = float(np.max(np.abs(clf.decision_function(X_nan) - sess.run(["logit"], {"features": X_nan})[0].ravel())))

    assert max_diff < 1e-4 and nan_diff < 1e-4 and flips == 0 and singleton_diff == 0.0, (
        max_diff, nan_diff, flips, singleton_diff
    )

    e2e_sec = feat_sec_401 + dt_ox
    info = {
        "source_joblib_sha256": joblib_sha,
        "onnx_bytes": onnx_path.stat().st_size,
        "onnx_sha256": hashlib.sha256(onnx_path.read_bytes()).hexdigest(),
        "num_trees": int(clf.n_iter_),
        "num_nodes_total": len(t_ids),
        "num_features": n_feat,
        "verify_plate": "401_p71826_5strip",
        "verify_n_detections": int(len(X_401)),
        "max_diff_onnx_vs_sklearn": round(max_diff, 8),
        "max_diff_nan15_stress": round(nan_diff, 8),
        "classification_flips_at_01959": flips,
        "singleton_vs_batch_max_diff": round(singleton_diff, 8),
        "t2_feature_sec_401": round(feat_sec_401, 3),
        "onnx_score_sec_1core_401": round(dt_ox, 3),
        "sklearn_score_sec_1core_401": round(dt_sk, 3),
        "onnx_score_only_candidates_per_sec": round(len(X_401) / dt_ox),
        "onnx_e2e_candidates_per_sec_1core": round(len(X_401) / e2e_sec),
        "onnx_e2e_ms_per_1000_candidates_1core": round(1000.0 * e2e_sec / len(X_401) * 1000.0, 1),
    }
    print("ONNX export + verification:", json.dumps(info, indent=2), flush=True)
    return onnx_path, info


def build_worked_example(onnx_path: Path) -> dict:
    """Build <1 MB full real sealed Tartu 301 plate sample (p50045) for --example zero-install CLI."""
    det_path = T1_DIR / "det_t2" / "p50045_s43820.npz"
    fld_path = FIELD_CONF_DIR / "arch_301" / "c301_f04_native.npz"
    manifest = json.loads((INPUTS / "cycle2_confirm_301_401_manifest.json").read_text())
    pinfo = next(
        p for f in manifest["archives"]["301"]["fields"] if f["field_id"] == "c301_f04_native"
        for p in f["images"] if int(p["plate"]) == 50045
    )
    width, height = float(pinfo["width"]), float(pinfo["height"])

    zdet = np.load(det_path, allow_pickle=False)
    det = {k: zdet[k] for k in zdet.files}
    n_det = len(det["x_source"])
    X_full, anchors, mag_rank, _ = compute_t2_features(det, width, height)

    # Exact-match sealed field labels for p50045 onto all 5,429 detections
    zfld = np.load(fld_path, allow_pickle=False)
    p_slot = int(np.flatnonzero(zfld["plate_ids"] == 50045)[0])
    pm = zfld["plate_idx"] == p_slot
    X_sub = np.nan_to_num(zfld["X_t2"][pm], nan=-999.0)
    lbl_sub = zfld["label"][pm]
    iso_sub = zfld["iso_psf"][pm].astype(bool)

    tree = cKDTree(np.nan_to_num(X_full, nan=-999.0))
    dists, idx = tree.query(X_sub, k=1)
    assert float(dists.max()) < 1e-4 and len(np.unique(idx)) == len(idx), (float(dists.max()), len(idx))

    label = np.full(n_det, OPEN, dtype="int8")
    iso_psf = np.zeros(n_det, dtype="bool")
    label[idx] = lbl_sub
    iso_psf[idx] = iso_sub
    n_st = int(((label == STAR) & iso_psf).sum())
    n_fl = int(((label == FLAW) & iso_psf).sum())
    assert n_st == 631 and n_fl == 557, (n_st, n_fl)

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
    scores = sess.run(["logit"], {"features": X_full.astype("float32")})[0].ravel().astype("float32")

    # Pack exact raw APPLAUSE DR4 source columns (float32, except int64 source_id) + metadata + labels
    bundle = {
        "source_id": det["id"].astype("int64"),
        "width": np.array(width, dtype="float32"),
        "height": np.array(height, dtype="float32"),
        "plate_id": np.array(50045, dtype="int64"),
        "scan_id": np.array(43820, dtype="int64"),
        "archive_id": np.array(301, dtype="int64"),
        "label": label,
        "iso_psf": iso_psf,
        "expected_logit": scores,
    }
    for col in T2_SOURCE_COLS[1:]:
        bundle[col] = det[col].astype("float64" if col in ("x_source", "y_source") else "float32")

    out_path = ROOT / "examples" / "applause_catalog_sample.npz"
    out_path.parent.mkdir(exist_ok=True)
    np.savez_compressed(out_path, **bundle)
    sz = out_path.stat().st_size
    assert sz < 1_000_000, f"Worked example exceeds 1 MB: {sz}"

    # Verify shrunk upper-mode threshold on sample plate
    br = anchors & (mag_rank <= 0.40)
    sa = scores[br] if br.sum() >= 25 else scores[anchors]
    w_s = len(sa) / (len(sa) + ADAPT_N0)
    mu_p = w_s * float(np.quantile(sa, 0.75)) + (1.0 - w_s) * MU_GLOBAL
    tau_p = TAU_GLOBAL + ADAPT_SLOPE * (mu_p - MU_GLOBAL)
    pred_adapt = scores >= tau_p
    pred_fixed = scores >= TAU_GLOBAL
    st_m = (label == STAR) & iso_psf
    fl_m = (label == FLAW) & iso_psf
    summary = {
        "path": str(out_path.relative_to(ROOT)),
        "bytes": sz,
        "plate": "301_p50045_s43820",
        "field": "c301_f04_native",
        "n_detections": n_det,
        "n_labeled_iso_stars": n_st,
        "n_labeled_iso_flaws": n_fl,
        "recall_safe_tau": round(tau_p, 4),
        "recall_safe_stars_kept_pct": round(100.0 * float((st_m & pred_adapt).sum() / n_st), 2),
        "recall_safe_flaws_passed_pct": round(100.0 * float((fl_m & pred_adapt).sum() / n_fl), 2),
        "high_precision_stars_kept_pct": round(100.0 * float((st_m & pred_fixed).sum() / n_st), 2),
        "high_precision_flaws_passed_pct": round(100.0 * float((fl_m & pred_fixed).sum() / n_fl), 2),
    }
    print("Worked example built:", json.dumps(summary, indent=2), flush=True)
    return summary


def build_pareto_visuals(export_info: dict) -> None:
    """Build downloadable CSV, PNG, and SVG cross-archive Pareto plots from dev + sealed 301/401 JSONs."""
    ph1 = json.loads((RESULTS / "cycle2_track1_phase1_eval.json").read_text())
    conf = json.loads((RESULTS / "cycle2_confirm_301_401_eval.json").read_text())
    eval_dir = ROOT / "eval"
    eval_dir.mkdir(exist_ok=True)

    # Extract matched-90% flaw pass rates (%) across all 5 test domains
    domains = [
        ("Bamberg dev\n(203-205, 90 pl)", ph1["eval"]["bamberg_dev_expanded"]["matched90_vs_applause"]),
        ("Hamburg AG 106\n(dev, 8 fld)", ph1["eval"]["106_hamburg_ag"]["matched90_vs_applause"]),
        ("Hamburg Gr. S. 102\n(dev, 8 fld)", ph1["eval"]["102_hamburg_gs"]["matched90_vs_applause"]),
        ("Tartu 301\n(SEALED, 12 fld)", conf["301_tartu"]["all_fields"]["matched90_vs_applause"]),
        ("Tautenburg 401\n(SEALED, 12 fld)", conf["401_tautenburg"]["all_fields"]["matched90_vs_applause"]),
    ]

    csv_lines = [
        "domain,split,applause_fpr90_pct,t0_bamberg_fpr90_pct,t1_multi_fpr90_pct,t2_multi_fpr90_pct,t2_reduction_vs_applause_pct,t2_ci95_ratio_lo,t2_ci95_ratio_hi"
    ]
    dom_names = ["Bamberg dev (203-205)", "Hamburg AG 106", "Hamburg Gr. Schmidt 102", "Tartu 301 (sealed)", "Tautenburg 401 (sealed)"]
    dom_splits = ["dev", "dev", "dev", "sealed", "sealed"]
    for dname, split, (_, m) in zip(dom_names, dom_splits, domains):
        app_v = round(m["applause"]["fpr90"] * 100.0, 2)
        t0_v = round(m["t0_bamberg"]["fpr90"] * 100.0, 2)
        t1_v = round(m["t1_multi"]["fpr90"] * 100.0, 2)
        t2_v = round(m["t2_multi"]["fpr90"] * 100.0, 2)
        red = round(m["t2_multi"]["reduction_pct"], 2)
        c0, c1 = m["t2_multi"]["ci95_ratio"]
        csv_lines.append(f'"{dname}",{split},{app_v},{t0_v},{t1_v},{t2_v},{red},{c0},{c1}')
    (eval_dir / "pareto_applause_tabular_metrics.csv").write_text("\n".join(csv_lines) + "\n")

    # Plot 1: Cross-archive matched-90% flaw pass rate across all 5 dev + sealed domains
    matplotlib.rcParams["svg.hashsalt"] = "plate-flaw-applause-tabular"
    fig, ax = plt.subplots(figsize=(9.0, 4.9), dpi=160)
    x = np.arange(len(domains))
    w = 0.19
    series = [
        ("APPLAUSE DR4", "applause", "#9ca3af"),
        ("T0 Bamberg (raw 22f)", "t0_bamberg", "#f59e0b"),
        ("T1 Multi (9 residuals)", "t1_multi", "#3b82f6"),
        ("T2 (64 features)", "t2_multi", "#059669"),
    ]
    for i, (label, key, color) in enumerate(series):
        vals = [m[key]["fpr90"] * 100.0 for _, m in domains]
        bars = ax.bar(x + (i - 1.5) * w, vals, width=w, label=label, color=color, edgecolor="white", linewidth=0.6)
        if key == "t2_multi":
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2.0, v + 1.1, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#065f46")
    ax.axvline(2.5, linestyle="--", color="#6b7280", lw=1.0, alpha=0.8)
    ax.text(1.0, 66.5, "Development fields", ha="center", fontsize=8.6, color="#4b5563")
    ax.text(3.52, 66.5, "Held-out instruments", ha="center", fontsize=8.6, fontweight="bold", color="#065f46")
    ax.set_xticks(x)
    ax.set_xticklabels([d[0] for d in domains], fontsize=8.5)
    ax.set_ylabel("Proxy flaws passed (%)", fontsize=9.5)
    ax.set_title("Proxy flaws passed at 90% repeat-star retention using archive-specific labels", fontsize=10.5, fontweight="bold", pad=28)
    ax.set_ylim(0, 72)
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, fontsize=7.8, frameon=False)
    fig.tight_layout()
    fig.savefig(eval_dir / "pareto_cross_archive_flaws.png", dpi=160)
    fig.savefig(eval_dir / "pareto_cross_archive_flaws.svg", metadata={"Date": None})
    plt.close(fig)

    # Plot 2: Sealed equal-archive mean (301 + 401) flaw pass rate vs artifact size & 1-core CPU latency
    mean_app = 0.5 * (conf["301_tartu"]["all_fields"]["matched90_vs_applause"]["applause"]["fpr90"]
                      + conf["401_tautenburg"]["all_fields"]["matched90_vs_applause"]["applause"]["fpr90"]) * 100.0
    mean_t0 = 0.5 * (conf["301_tartu"]["all_fields"]["matched90_vs_applause"]["t0_bamberg"]["fpr90"]
                     + conf["401_tautenburg"]["all_fields"]["matched90_vs_applause"]["t0_bamberg"]["fpr90"]) * 100.0
    mean_t1 = 0.5 * (conf["301_tartu"]["all_fields"]["matched90_vs_applause"]["t1_multi"]["fpr90"]
                     + conf["401_tautenburg"]["all_fields"]["matched90_vs_applause"]["t1_multi"]["fpr90"]) * 100.0
    mean_t2 = 0.5 * (conf["301_tartu"]["all_fields"]["matched90_vs_applause"]["t2_multi"]["fpr90"]
                     + conf["401_tautenburg"]["all_fields"]["matched90_vs_applause"]["t2_multi"]["fpr90"]) * 100.0
    mean_t2_fx = 0.5 * (conf["301_tartu"]["all_fields"]["fixed_cutoff"]["t2_multi"]["flaw_fpr"]
                        + conf["401_tautenburg"]["all_fields"]["fixed_cutoff"]["t2_multi"]["flaw_fpr"]) * 100.0
    mean_t2_um = 0.5 * (conf["301_tartu"]["all_fields"]["unsupervised_upper_mode"]["t2_multi"]["flaw_fpr"]
                        + conf["401_tautenburg"]["all_fields"]["unsupervised_upper_mode"]["t2_multi"]["flaw_fpr"]) * 100.0

    ms_e2e = export_info["onnx_e2e_ms_per_1000_candidates_1core"]
    ms_score = round(1000.0 / export_info["onnx_score_only_candidates_per_sec"] * 1000.0, 1)
    ms_sk = round(1000.0 * (export_info["t2_feature_sec_401"] + export_info["sklearn_score_sec_1core_401"])
                  / export_info["verify_n_detections"] * 1000.0, 1)

    fig, ax = plt.subplots(figsize=(8.2, 4.9), dpi=160)
    pts = [
        ("T2 ONNX score-only\n(matched 90%, 159k/s)", ms_score, mean_t2, "#10b981", (14, 4.8)),
        ("T2 features + ONNX\n(matched 90%, 16.7k/s)", ms_e2e, mean_t2, "#059669", (126, 11.0)),
        ("T2 ONNX fixed 0.1959\n(92.3% mean retention)", ms_e2e, mean_t2_fx, "#047857", (126, 16.6)),
        ("T2 adaptive rule\n(95.3% mean retention)", ms_e2e, mean_t2_um, "#065f46", (94, 28.0)),
        ("T2 features + scikit-learn\n(matched 90%, 13.1k/s)", ms_sk, mean_t2, "#6366f1", (126, 4.5)),
    ]
    for lbl, mx, my, col, (tx, ty) in pts:
        ax.scatter(mx, my, s=110, color=col, zorder=4, edgecolors="white", linewidth=0.9)
        ax.annotate(lbl, (mx, my), xytext=(tx, ty), fontsize=7.8, color="#1f2937",
                    arrowprops=dict(arrowstyle="-", color="#9ca3af", lw=0.75, shrinkA=2, shrinkB=5))
    ax.axhline(mean_app, linestyle="--", color="#9ca3af", lw=1.2, label=f"APPLAUSE DR4 matched-90% ({mean_app:.1f}% proxy flaws)")
    ax.axhline(mean_t0, linestyle=":", color="#f59e0b", lw=1.2, label=f"T0 Bamberg 22f matched-90% ({mean_t0:.1f}% flaws)")
    ax.axhline(mean_t1, linestyle="-.", color="#3b82f6", lw=1.2, label=f"T1 Multi 9-residual matched-90% ({mean_t1:.1f}% flaws)")
    ax.axvline(363.2, linestyle=":", color="#dc2626", lw=1.1, label="plate_flaw_bamberg_v1 pixel CNN (363 ms/1k cutouts, Bamberg-only)")
    ax.set_xlabel("Single-core CPU latency (ms per 1,000 candidates, lower is faster)", fontsize=9.5)
    ax.set_ylabel("Mean proxy flaw pass rate (%)", fontsize=9.5)
    ax.set_title("Tartu and Tautenburg mean pass rates vs processing time on one Tautenburg plate", fontsize=10.2, fontweight="bold")
    ax.set_xlim(-5, 410)
    ax.set_ylim(2, 58)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=0.95)
    fig.tight_layout()
    fig.savefig(eval_dir / "pareto_cross_archive_latency.png", dpi=160)
    fig.savefig(eval_dir / "pareto_cross_archive_latency.svg", metadata={"Date": None})
    plt.close(fig)
    for plot in ("pareto_cross_archive_flaws.svg", "pareto_cross_archive_latency.svg"):
        path = eval_dir / plot
        path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    print(f"Saved cross-archive Pareto assets -> {eval_dir}", flush=True)


def main() -> None:
    onnx_path, export_info = export_t2_onnx()
    sample_info = build_worked_example(onnx_path)
    build_pareto_visuals(export_info)

    config = {
        "model_id": "13fragments/plate-flaw-applause-tabular",
        "model_name": "plate_flaw_applause_tabular_v1",
        "version": "1.0.0",
        "repo_release_version": "2.0.0",
        "architecture": "HistGradientBoostingClassifier exported to ONNX ai.onnx.ml TreeEnsembleRegressor (250 trees, max_depth=6, 15,250 nodes)",
        "input_contract": {
            "features": {
                "shape": ["batch", 64],
                "dtype": "float32",
                "names": T2_FEATURE_NAMES,
                "source_columns_required": [c for c in T2_SOURCE_COLS[1:-1] if c not in {"errtheta_source", "annular_bin"}],
                "invariance": "Relative measurements reduce sensitivity to scale. Fixed pixel and area cuts can change anchor selection and neighborhoods.",
            },
            "output": {"name": "logit", "shape": ["batch", 1], "dtype": "float32"},
        },
        "operating_modes": {
            "recall-safe": {
                "description": "Adaptive cutoff using all anchors per CLI file. The evaluation sampled up to 2,500 anchors per physical plate. Recall varies.",
                "formula": "tau_p = tau_global + slope * (mu_p - mu_global); mu_p = w*q75(bright anchors, mag_rank<=0.40) + (1-w)*mu_global; w = n/(n+n0)",
                "tau_global": TAU_GLOBAL,
                "mu_global": MU_GLOBAL,
                "slope": ADAPT_SLOPE,
                "n0": ADAPT_N0,
            },
            "high-precision": {
                "description": "Fixed logit cutoff. Precision depends on the plate and the frequency of real sources.",
                "threshold_logit": TAU_GLOBAL,
            },
        },
        "training_archives": ["203/204/205 (Bamberg South)", "208 (Bamberg North)", "101 (Hamburg Lippert)"],
        "dev_transfer_archives": ["106 (Hamburg AG)", "102 (Hamburg Grosser Schmidt)", "Bamberg dev_expanded"],
        "sealed_confirmation_archives": ["301 (Tartu Old Observatory)", "401 (Tautenburg 2m Schmidt, 5-strip)"],
        "scope": {
            "in_scope": "Ranking detections in APPLAUSE DR4 direct exposures using catalog measurements. Evaluation compares recurring Gaia matches with isolated proxy flaws.",
            "out_of_scope": [
                "Transient completeness and moving-object recovery",
                "Multi-exposure, objective-prism, or grating plates (method_code != 1)",
                "Strong off-axis parabolic coma fields outside central core (e.g. Hamburg 1m-Spiegel archive 103)",
                "Non-SExtractor catalogs lacking APPLAUSE DR4 morphological columns",
            ],
        },
        "license": "CC-BY-NC-4.0",
        "worked_example": sample_info,
        "export_verification": export_info,
    }
    cfg_path = ROOT / "config_applause_tabular.json"
    cfg_path.write_text(json.dumps(config, indent=2) + "\n")
    print("Saved ->", cfg_path, flush=True)


if __name__ == "__main__":
    main()

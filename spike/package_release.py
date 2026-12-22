"""Export Phase 2 plate-aware ensemble to ONNX/PyTorch, build example bundle, review sheet, and Pareto assets.

Outputs:
  - models/third/network_{0,1,2}.pt (404 KB PyTorch weights)
  - plate_flaw_bamberg_v1.onnx (fused 3-seed Conv+BN ONNX ensemble)
  - config.json (model architecture, normalization, threshold, and provenance config)
  - examples/bamberg_sample.npz (<1 MB real Confirmation A worked sample for --example quickstart)
  - spike/results/confirm_a_review_sheet.png + confirm_a_review_key.json (100-cutout blind spot-check)
  - eval/pareto_metrics.csv + eval/pareto_flaws_vs_{size,latency}.{png,svg}
"""
import json
import shutil
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = Path(__file__).resolve().parent / "results"
LOCKED_THR = 0.3446


def export_models_and_benchmark():
    import onnxruntime as ort
    import torch
    from torch import nn
    from eval_phase2 import load_phase2_models
    from preprocessing import normalize_patch_i8
    from train_phase1 import OUT_ROOT

    class FusedEnsemble(nn.Module):
        """Mean logit of the 3 fused Conv+BN seeds in one ONNX graph."""
        def __init__(self, models):
            super().__init__()
            self.m0, self.m1, self.m2 = models

        def forward(self, image_3ch, z9):
            return (self.m0(image_3ch, z9) + self.m1(image_3ch, z9) + self.m2(image_3ch, z9)) / 3.0
    # 1. Copy canonical PyTorch weights to models/third/
    src_dir = OUT_ROOT / "models" / "phase2_plate_aware"
    dst_dir = ROOT / "models" / "third"
    dst_dir.mkdir(parents=True, exist_ok=True)
    for sd in range(3):
        shutil.copy2(src_dir / f"network_{sd}.pt", dst_dir / f"network_{sd}.pt")

    # 2. Export fused 3-seed ensemble to single self-contained ONNX file
    m_fused = load_phase2_models(fuse=True)
    m_raw = load_phase2_models(fuse=False)
    ens = FusedEnsemble([m.to(memory_format=torch.contiguous_format).eval() for m in m_fused]).eval()
    onnx_path = ROOT / "plate_flaw_bamberg_v1.onnx"
    dummy_x = torch.zeros((2, 3, 32, 32), dtype=torch.float32)
    dummy_z = torch.zeros((2, 9), dtype=torch.float32)
    torch.onnx.export(
        ens,
        (dummy_x, dummy_z),
        str(onnx_path),
        input_names=["image_3ch", "z9"],
        output_names=["logit"],
        dynamic_axes={"image_3ch": {0: "batch"}, "z9": {0: "batch"}, "logit": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    # 3. Verify ONNX vs unfused PyTorch parity (batch=64 + singleton)
    rng = np.random.default_rng(20261222)
    tx = rng.standard_normal((64, 3, 32, 32)).astype("float32")
    tz = rng.standard_normal((64, 9)).astype("float32")
    with torch.inference_mode():
        pt_raw = np.mean([m(torch.from_numpy(tx).to(memory_format=torch.channels_last), torch.from_numpy(tz)).numpy() for m in m_raw], axis=0)
        pt_fus = np.mean([m(torch.from_numpy(tx).to(memory_format=torch.channels_last), torch.from_numpy(tz)).numpy() for m in m_fused], axis=0)

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
    ort_out = sess.run(["logit"], {"image_3ch": tx, "z9": tz})[0]
    ort_single = sess.run(["logit"], {"image_3ch": tx[7:8], "z9": tz[7:8]})[0][0]
    max_diff_raw = float(np.max(np.abs(pt_raw - ort_out)))
    max_diff_fus = float(np.max(np.abs(pt_fus - ort_out)))
    singleton_diff = abs(float(ort_out[7]) - float(ort_single))
    assert max_diff_raw < 1e-4 and singleton_diff < 1e-5, (max_diff_raw, singleton_diff)

    # 4. Benchmark 1-core end-to-end ONNX throughput (normalize_patch_i8 + 3-ch prep + ORT forward)
    n_cut = 4096
    raw_u16 = rng.integers(10000, 40000, size=(n_cut, 32, 32), dtype="uint16")
    grid_f = rng.integers(-60, 60, size=(6, 6, 5, 32, 32), dtype="int8").astype("float32") * (1.0 / 16.0)
    gc = np.column_stack([rng.integers(0, 6, n_cut), rng.integers(0, 6, n_cut), rng.integers(0, 5, n_cut)])
    z9_b = rng.standard_normal((n_cut, 9)).astype("float32")
    # Warmup
    _ = sess.run(["logit"], {"image_3ch": tx[:4], "z9": tz[:4]})
    t0 = time.time()
    p_f = normalize_patch_i8(raw_u16).astype("float32") * (1.0 / 16.0)
    buf = np.empty((256, 3, 32, 32), dtype="float32")
    for i in range(0, n_cut, 256):
        j = min(i + 256, n_cut)
        bs = j - i
        sub = buf[:bs]
        ref = grid_f[gc[i:j, 0], gc[i:j, 1], gc[i:j, 2]]
        sub[:, 0] = p_f[i:j]
        sub[:, 1] = ref
        np.subtract(p_f[i:j], ref, out=sub[:, 2])
        _ = sess.run(["logit"], {"image_3ch": sub, "z9": z9_b[i:j]})
    dt_ort = time.time() - t0
    ort_cps = round(n_cut / dt_ort)

    # Measure PyTorch 1-core fused throughput in same process for clean comparison
    torch.set_num_threads(1)
    xb_buf = torch.empty((256, 3, 32, 32), dtype=torch.float32, memory_format=torch.channels_last)
    with torch.inference_mode():
        _ = [m(xb_buf[:4], torch.zeros((4, 9))) for m in m_fused]
    t0 = time.time()
    p_f = normalize_patch_i8(raw_u16).astype("float32") * (1.0 / 16.0)
    with torch.inference_mode():
        for i in range(0, n_cut, 256):
            j = min(i + 256, n_cut)
            bs = j - i
            xb = xb_buf[:bs]
            ct = torch.from_numpy(p_f[i:j])
            rt = torch.from_numpy(grid_f[gc[i:j, 0], gc[i:j, 1], gc[i:j, 2]])
            xb[:, 0].copy_(ct); xb[:, 1].copy_(rt); torch.sub(ct, rt, out=xb[:, 2])
            zb = torch.from_numpy(z9_b[i:j])
            _ = np.mean([m(xb, zb).numpy() for m in m_fused], axis=0)
    dt_pt = time.time() - t0
    pt_cps = round(n_cut / dt_pt)
    torch.set_num_threads(4)

    info = {
        "onnx_bytes": onnx_path.stat().st_size,
        "pytorch_bytes_3seeds": sum((dst_dir / f"network_{sd}.pt").stat().st_size for sd in range(3)),
        "max_diff_onnx_vs_pytorch_unfused": round(max_diff_raw, 7),
        "max_diff_onnx_vs_pytorch_fused": round(max_diff_fus, 7),
        "singleton_vs_batch_max_diff": round(singleton_diff, 8),
        "onnx_one_core_cutouts_per_sec": ort_cps,
        "onnx_ms_per_1000_cutouts_one_core": round(1000.0 / ort_cps * 1000.0, 1),
        "pytorch_fused_one_core_cutouts_per_sec": pt_cps,
        "pytorch_ms_per_1000_cutouts_one_core": round(1000.0 / pt_cps * 1000.0, 1),
    }
    print("ONNX export + parity + 1-core speed:", json.dumps(info, indent=2), flush=True)
    return m_fused, sess, info


def build_example_and_review_sheet(m_fused):
    """Build <1 MB real worked example bundle + 100-cutout blind review sheet from sealed Confirmation A."""
    from PIL import Image, ImageDraw
    from data_set import FLAW, STAR
    from train_phase2 import load_phase2_fields, predict_phase2_field
    fields = load_phase2_fields(["sealed_confirm_a_bamberg"])
    rng = np.random.default_rng(20261222)

    # Pick one representative sealed field with all 3 stations (f_14_m12) for the <1 MB real worked sample
    sample_f = next(f for f in fields if f["name"] == "f_14_m12")
    p2_s = np.mean([predict_phase2_field(m, sample_f) for m in m_fused], axis=0)
    flaw_idx = np.flatnonzero((sample_f["label"] == FLAW) & sample_f["iso20"])
    star_idx = np.flatnonzero((sample_f["label"] == STAR) & sample_f["iso20"])
    pick_f = rng.choice(flaw_idx, 100, replace=False)
    pick_s = rng.choice(star_idx, 100, replace=False)
    pick = np.concatenate([pick_s, pick_f])
    gc = sample_f["grid_cell"][pick]
    pidx = sample_f["plate_idx"][pick]
    refs = sample_f["psf_grids"][pidx, gc[:, 0], gc[:, 1], gc[:, 2]]
    ex_dir = ROOT / "examples"
    ex_dir.mkdir(exist_ok=True)
    ex_path = ex_dir / "bamberg_sample.npz"
    np.savez_compressed(
        ex_path,
        patches_i8=sample_f["patches_i8"][pick],
        local_psf_i8=refs,
        z9=sample_f["z9"][pick],
        label=sample_f["label"][pick],
        mag_auto=sample_f["mag_auto"][pick],
        station=sample_f["stations"][pidx],
        plate_id=sample_f["plate_ids"][pidx],
        expected_logit_p2=p2_s[pick].astype("float32"),
    )
    print(f"Saved worked example -> {ex_path} ({ex_path.stat().st_size / 1e3:.1f} KB, 200 real detections from sealed Confirmation A f_14_m12)", flush=True)

    # Build 100-cutout blind visual review sheet across ALL 11 Confirmation A fields:
    # 50 flaws passed by phase2 (>= 0.3446) + 50 stars rejected by phase2 (< 0.3446), shuffled blindly
    pf_pool, rs_pool = [], []
    for f in fields:
        sc = np.mean([predict_phase2_field(m, f) for m in m_fused], axis=0)
        fm = np.flatnonzero((f["label"] == FLAW) & f["iso20"] & (sc >= LOCKED_THR))
        sm = np.flatnonzero((f["label"] == STAR) & f["iso20"] & (sc < LOCKED_THR))
        for k in fm:
            pf_pool.append((f, int(k), float(sc[k]), "passed_flaw"))
        for k in sm:
            rs_pool.append((f, int(k), float(sc[k]), "rejected_star"))
    pf_pick = [pf_pool[i] for i in rng.choice(len(pf_pool), 50, replace=False)]
    rs_pick = [rs_pool[i] for i in rng.choice(len(rs_pool), 50, replace=False)]
    chosen = pf_pick + rs_pick
    order = rng.permutation(len(chosen))
    chosen = [chosen[i] for i in order]

    # Render 10x10 grid showing [candidate | local_psf] side-by-side in each cell (66x32 scaled 2x -> 132x64)
    cell_w, cell_h, pad = 140, 82, 6
    sheet = Image.new("RGB", (10 * cell_w + pad, 10 * cell_h + pad), (24, 24, 28))
    draw = ImageDraw.Draw(sheet)
    key = []
    for idx, (f, k, sc, cat) in enumerate(chosen):
        r, c = divmod(idx, 10)
        x0, y0 = pad + c * cell_w, pad + r * cell_h
        cut = f["patches_i8"][k].astype("float32")
        gc_k = f["grid_cell"][k]
        ref = f["psf_grids"][f["plate_idx"][k], gc_k[0], gc_k[1], gc_k[2]].astype("float32")

        def to_u8(arr):
            lo, hi = np.percentile(arr, (2, 98))
            if hi - lo < 1e-3:
                return np.full(arr.shape, 128, dtype="uint8")
            return np.clip((arr - lo) / (hi - lo) * 255.0, 0, 255).astype("uint8")

        im_c = Image.fromarray(to_u8(cut), mode="L").resize((64, 64), Image.NEAREST).convert("RGB")
        im_r = Image.fromarray(to_u8(ref), mode="L").resize((64, 64), Image.NEAREST).convert("RGB")
        sheet.paste(im_c, (x0, y0 + 14))
        sheet.paste(im_r, (x0 + 68, y0 + 14))
        draw.text((x0 + 2, y0 + 1), f"#{idx:02d} (cand | psf)", fill=(220, 220, 220))
        key.append({
            "cell": idx, "row": r, "col": c, "category": cat, "field": f["name"],
            "plate": str(f["plate_ids"][f["plate_idx"][k]]),
            "station": int(f["stations"][f["plate_idx"][k]]),
            "mag_auto": round(float(f["mag_auto"][k]), 2),
            "logit_p2": round(sc, 3),
        })

    sheet_path = RESULTS / "confirm_a_review_sheet.png"
    key_path = RESULTS / "confirm_a_review_key.json"
    sheet.save(sheet_path)
    key_path.write_text(json.dumps({"n_passed_flaw": 50, "n_rejected_star": 50, "items": key}, indent=1))
    print(f"Saved 100-cutout blind review sheet -> {sheet_path} + {key_path}", flush=True)


def build_pareto_assets(export_info):
    """Build downloadable CSV, PNG, and SVG Pareto plots from sealed Confirmation A results."""
    ca = json.loads((RESULTS / "phase3_confirm_a_bamberg.json").read_text())
    fx = ca["confirm_a_iso20"]["fixed_dev_thresholds"]
    mx = ca["confirm_a_iso20"]["matched_recall"]

    eval_dir = ROOT / "eval"
    eval_dir.mkdir(exist_ok=True)

    # Measured 1-core speeds (cutouts/s) and parameter sizes
    rows = [
        ("APPLAUSE (0.9)", 370817, None, round(fx["applause_09"]["flaw_pass_rate"] * 100, 2), round(fx["applause_09"]["stars_kept"] * 100, 2), None, "Archive CNN"),
        ("APPLAUSE (matched 90%)", 370817, None, round(mx["applause"]["fpr_at_exact_90"] * 100, 2), 90.00, None, "Archive CNN"),
        ("gbdt_local_psf (0 px)", 0, None, round(fx["gbdt_local_psf_dev90"]["flaw_pass_rate"] * 100, 2), round(fx["gbdt_local_psf_dev90"]["stars_kept"] * 100, 2), None, "Tabular PSF"),
        ("frozen_first (1-cutout)", 78819, 1400, round(fx["frozen_first_dev90"]["flaw_pass_rate"] * 100, 2), round(fx["frozen_first_dev90"]["stars_kept"] * 100, 2), round(1000 / 1.4, 1), "1-cutout CNN"),
        ("frozen_second (1-cutout)", 78819, 1400, round(fx["frozen_second_dev90"]["flaw_pass_rate"] * 100, 2), round(fx["frozen_second_dev90"]["stars_kept"] * 100, 2), round(1000 / 1.4, 1), "1-cutout CNN"),
        ("phase1_full (1-cutout)", 78819, 1865, round(fx["phase1_full_dev90"]["flaw_pass_rate"] * 100, 2), round(fx["phase1_full_dev90"]["stars_kept"] * 100, 2), round(1000 / 1.865, 1), "1-cutout CNN"),
        ("phase2_plate_aware (locked 0.3446, ONNX)", 82707, export_info["onnx_one_core_cutouts_per_sec"], round(fx["phase2_locked_03446"]["flaw_pass_rate"] * 100, 2), round(fx["phase2_locked_03446"]["stars_kept"] * 100, 2), export_info["onnx_ms_per_1000_cutouts_one_core"], "Plate-aware CNN"),
        ("phase2_plate_aware (matched 90%, ONNX)", 82707, export_info["onnx_one_core_cutouts_per_sec"], round(mx["phase2_plate_aware"]["fpr_at_exact_90"] * 100, 2), 90.00, export_info["onnx_ms_per_1000_cutouts_one_core"], "Plate-aware CNN"),
    ]
    # APPLAUSE and tabular GBDT speeds are not benchmarked locally in the CNN cutout harness
    csv_lines = ["model,parameters,one_core_cutouts_per_sec,confirm_a_iso20_flaw_pass_pct,confirm_a_iso20_stars_kept_pct,ms_per_1000_cutouts_one_core,family"]
    for name, params, cps, fpr, keep, ms, fam in rows:
        cps_s = "" if cps is None else str(cps)
        ms_s = "" if ms is None else str(ms)
        csv_lines.append(f'"{name}",{params},{cps_s},{fpr},{keep},{ms_s},"{fam}"')
    (eval_dir / "pareto_metrics.csv").write_text("\n".join(csv_lines) + "\n")

    colors = {"Archive CNN": "#8c8c8c", "Tabular PSF": "#d97706", "1-cutout CNN": "#2563eb", "Plate-aware CNN": "#059669"}

    # Plot 1: Sealed Confirmation A flaw pass rate (lower is better) vs Parameter Count
    fig, ax = plt.subplots(figsize=(7.8, 4.8), dpi=160)
    plot_size = [r for r in rows if r[1] > 0]
    size_pos = {
        "frozen_first": (116, 31.5),
        "frozen_second": (116, 24.8),
        "phase1_full": (116, 18.0),
        "locked 0.3446": (116, 7.8),
        "matched 90%, ONNX": (116, 1.5),
        "APPLAUSE (0.9)": (246, 30.8),
        "APPLAUSE (matched": (246, 49.0),
    }
    for name, params, _, fpr, keep, _, fam in plot_size:
        x_k = params / 1000.0
        ax.scatter(x_k, fpr, s=110 if fam == "Plate-aware CNN" else 75, color=colors[fam], zorder=4, edgecolors="white", linewidth=0.9)
        tx, ty = next(v for k, v in size_pos.items() if k in name)
        lbl = f"{name.replace(', ONNX', '')}\n({fpr:.1f}% flaws, {keep:.1f}% stars)"
        ax.annotate(lbl, (x_k, fpr), xytext=(tx, ty), va="bottom",
                    fontsize=7.7, color="#1f2937",
                    arrowprops=dict(arrowstyle="-", color="#9ca3af", lw=0.75, shrinkA=2, shrinkB=5))
    ax.axhline(mx["gbdt_local_psf_iso20"]["fpr_at_exact_90"] * 100, linestyle="--", color=colors["Tabular PSF"], lw=1.1, alpha=0.85,
               label=f"Zero-pixel GBDT local PSF ({mx['gbdt_local_psf_iso20']['fpr_at_exact_90']*100:.1f}% flaws @ 90% stars)")
    ax.set_xlabel("Model parameters (thousands)", fontsize=10)
    ax.set_ylabel("Surviving flaws on sealed Confirmation A (%, lower is better)", fontsize=10)
    ax.set_title("Bamberg Southern Sky Patrol (11 sealed fields, 100 plates, 76,068 flaws)", fontsize=10.5, fontweight="bold")
    ax.set_xlim(45, 402)
    ax.set_ylim(0, 58)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="upper left", fontsize=8.2, frameon=True)
    fig.tight_layout()
    fig.savefig(eval_dir / "pareto_flaws_vs_size.png", dpi=160)
    fig.savefig(eval_dir / "pareto_flaws_vs_size.svg")
    plt.close(fig)

    # Plot 2: Sealed Confirmation A flaw pass rate vs 1-core CPU latency (ms per 1,000 cutouts)
    fig, ax = plt.subplots(figsize=(7.8, 4.8), dpi=160)
    plot_lat = [r for r in rows if r[5] is not None and r[1] > 0]
    for name, _, cps, fpr, keep, ms, fam in plot_lat:
        ax.scatter(ms, fpr, s=115 if fam == "Plate-aware CNN" else 80, color=colors[fam], zorder=4, edgecolors="white", linewidth=0.9)
        ha, va = "left", "center"
        if "matched 90%" in name:
            tx, ty = ms + 16, 4.6
        elif "locked 0.3446" in name:
            tx, ty = ms + 16, 7.6
        elif "phase1_full" in name:
            tx, ty, ha = ms - 16, 10.2, "right"
        elif "frozen_second" in name:
            tx, ty = ms + 16, 11.4
        else:
            tx, ty = ms + 16, 14.3
        lbl = f"{name.replace(' (1-cutout)', '')}\n({fpr:.1f}% flaws, {keep:.1f}% stars, {cps:,}/s)"
        ax.annotate(lbl, (ms, fpr), xytext=(tx, ty), ha=ha, va=va, fontsize=7.8, color="#1f2937",
                    arrowprops=dict(arrowstyle="-", color="#9ca3af", lw=0.7, shrinkA=2, shrinkB=5))
    ax.axvline(1000.0, linestyle=":", color="#6b7280", lw=1.0, label="1,000 cutouts/s target (1,000 ms / 1k)")
    ax.axhline(fx["gbdt_local_psf_dev90"]["flaw_pass_rate"] * 100, linestyle="--", color=colors["Tabular PSF"], lw=1.1, alpha=0.85,
               label=f"Zero-pixel GBDT local PSF ({fx['gbdt_local_psf_dev90']['flaw_pass_rate']*100:.1f}% flaws)")
    ax.set_xlabel("Single-core CPU latency (ms per 1,000 cutouts, end-to-end incl. normalization)", fontsize=9.8)
    ax.set_ylabel("Surviving flaws on sealed Confirmation A (%, lower is better)", fontsize=10)
    ax.set_title("Accuracy vs local single-core CPU latency (lower-left is better)", fontsize=10.5, fontweight="bold")
    ax.set_xlim(255, 1065)
    ax.set_ylim(2, 17.4)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="upper left", fontsize=8.2, frameon=True)
    fig.tight_layout()
    fig.savefig(eval_dir / "pareto_flaws_vs_latency.png", dpi=160)
    fig.savefig(eval_dir / "pareto_flaws_vs_latency.svg")
    plt.close(fig)
    print(f"Saved Pareto assets -> {eval_dir}", flush=True)


if __name__ == "__main__":
    if "--plots-only" in sys.argv:
        cfg = json.loads((ROOT / "config.json").read_text())
        build_pareto_assets(cfg["export_verification"])
        sys.exit(0)
    import torch
    torch.set_num_threads(4)
    m_fused, sess, info = export_models_and_benchmark()
    build_example_and_review_sheet(m_fused)
    build_pareto_assets(info)

    config = {
        "model_id": "13fragments/plate-flaw-classifier",
        "version": "1.0.0",
        "architecture": "PlateAwareNetwork (3-seed fused Conv2d+BatchNorm2d depthwise-separable CNN + 9->24->24 local-PSF MLP)",
        "parameters_per_seed": 27569,
        "parameters_total": 82707,
        "num_seeds": 3,
        "locked_threshold_logit": LOCKED_THR,
        "threshold_calibration_split": "dev_expanded (12 fresh Bamberg fields, 90 plates, dev-93% weighted iso20 star recall)",
        "input_contract": {
            "image_3ch": {"shape": ["batch", 3, 32, 32], "dtype": "float32", "channels": ["cutout_norm", "local_psf_norm", "cutout_norm - local_psf_norm"]},
            "z9": {"shape": ["batch", 9], "dtype": "float32", "features": ["z_elongation", "z_flux_radius", "z_a_source", "z_b_source", "z_isoarea", "z_flux_max", "z_background", "z_conc", "z_snr_proxy"], "scale": "clipped [-15, 15] / 5.0"},
            "normalization": "per-cutout full-patch arcsinh((x - median) / max(1.4826 * MAD, 1.0)), clipped [-8, 8], quantized int8 * 16 / 16",
            "local_psf_grid": "6x6 spatial x 5 mag_auto bins [8.5, 9.5, 10.5, 11.5] subpixel-registered median of clean detections on same plate",
        },
        "scope": {
            "in_scope": "Static and point-source transients (<5 px trail) on Bamberg Southern Sky Patrol glass plates (APPLAUSE DR4 archives 203, 204, 205)",
            "out_of_scope": ["Trailed moving objects (>=5 px streak)", "Zero-shot transfer to non-Bamberg surveys (failed on Hamburg 110/111)", "Isolated 32x32 cutouts without plate local-PSF context"],
        },
        "license": "CC-BY-NC-4.0",
        "export_verification": info,
    }
    (ROOT / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print("Saved config.json ->", ROOT / "config.json", flush=True)

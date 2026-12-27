"""Standalone Evaluator-to-CLI parity and edge-case verification for rank_applause_candidates.py.

Verifies exact equality at published precision (tau 6dp, mag_comp 4dp, Queue A/B1/B2/B_unverified/C
counts, and top-50 Queue A multi-epoch Gaia star IDs AND rank scores) on BOTH:
  1. The shipped CLI entry point invoked via subprocess (`rank_applause_candidates.py`), AND
  2. Actual per-plate manifest radii and manifest dimensions (`per_plate_radii`, `per_plate_dims`),
plus five explicit edge-case guards recorded individually in `cycle3_cli_parity.json`.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from build_cycle2_track1_data import T1_DIR
from cycle2_cross_archive_io import DET_CACHE, GAIA_DIR, INPUTS, RESULTS
from features_t2 import compute_t2_features
from rank_applause_candidates import (
    FieldAccum,
    _box_from_coords,
    _inside_box,
    chord,
    load_gaia,
    propagate_gaia,
    rank_plates,
    route_plate_detections,
    unit_vecs,
)

TAU_GLOBAL, MU_GLOBAL, ADAPT_SLOPE, ADAPT_N0 = 0.1959, 5.1125, 0.50, 100.0


def compute_tau_rs(scores: np.ndarray, anchors: np.ndarray, mag_rank: np.ndarray) -> float:
    br = anchors & (mag_rank <= 0.40)
    sa = scores[br] if br.sum() >= 25 else scores[anchors]
    if len(sa) < 15:
        mu_p = MU_GLOBAL
    else:
        w = len(sa) / (len(sa) + ADAPT_N0)
        mu_p = w * float(np.quantile(sa, 0.75)) + (1.0 - w) * MU_GLOBAL
    return float(TAU_GLOBAL + ADAPT_SLOPE * (mu_p - MU_GLOBAL))


def resolve_ref_paths(fld: dict) -> list[Path]:
    out, seen = [], set()
    for r in fld["refs"]:
        pid, sid = int(r["plate"]), int(r["scan_id"])
        if pid in seen:
            continue
        c1, c2 = DET_CACHE / f"p{pid}_s{sid}_pos.npz", T1_DIR / "det_pos" / f"p{pid}_s{sid}.npz"
        p = c1 if c1.exists() else (c2 if c2.exists() else None)
        if p is not None:
            seen.add(pid); out.append(p)
        if len(out) >= 12:
            break
    return out


def _manifest_plate_radii(pinfo: dict) -> tuple[float, float, float]:
    pscale = float(pinfo["pixel_scale"])
    sigma = float(pinfo["sigma"]) if math.isfinite(float(pinfo["sigma"])) else pscale
    r_assoc = float(np.clip(max(5.0 * sigma, 2.5 * pscale), 3.0, 30.0))
    r_veto = float(min(40.0, max(r_assoc * 1.5, 4.0 * pscale)))
    r_halo = float(max(25.0, 20.0 * pscale))
    return r_assoc, r_veto, r_halo


def _eval_direct(
    p_paths: list[Path], p_epochs: list[float], p_radii: list[tuple[float, float, float]],
    p_dims: list[tuple[float, float] | None], p_ids: list[str],
    g_file: Path, ref_paths: list[Path], sess_t2: ort.InferenceSession,
) -> tuple[list[dict], list[int], list[float]]:
    gaia = load_gaia(g_file)
    bm = np.isfinite(gaia["g"]) & (gaia["g"] < 11.0)
    ref_trees = []
    for rp in ref_paths:
        with np.load(rp, allow_pickle=False) as zr:
            ra_r, dec_r = zr["ra"], zr["dec"]
        ref_trees.append((cKDTree(unit_vecs(ra_r, dec_r)), _box_from_coords(ra_r, dec_r)))
    acc = FieldAccum(len(gaia["g"]))
    plates_out = []
    for p, ep, (r_a, r_v, r_h), dims, pid_str in zip(p_paths, p_epochs, p_radii, p_dims, p_ids):
        with np.load(p, allow_pickle=False) as zd:
            det = {k: zd[k] for k in zd.files}
        if dims is None:
            w_px, h_px = float(np.nanmax(det["x_source"]) + 32.0), float(np.nanmax(det["y_source"]) + 32.0)
        else:
            w_px, h_px = dims
        X, anc, mr, st = compute_t2_features(det, w_px, h_px)
        sc = sess_t2.run(["logit"], {"features": X})[0].ravel()
        tau = compute_tau_rs(sc, anc, mr)
        keep = (det["dist_edge"] >= float(st["edge_px"])) & np.isfinite(det["mag_auto"]) & (sc >= tau)
        here = unit_vecs(det["ra"], det["dec"])
        c_a, c_v, c_h = chord(r_a), chord(r_v), chord(r_h)
        gra, gdec, _ = propagate_gaia(gaia, ep)
        g_vecs = unit_vecs(gra, gdec)
        gd, gi = cKDTree(g_vecs).query(here, distance_upper_bound=c_v)
        in_h = (cKDTree(g_vecs[bm]).query(here, distance_upper_bound=c_h)[0] < c_h) if bm.any() else np.zeros(len(here), bool)
        cov, rm, rn = np.zeros(len(here), np.int16), np.zeros(len(here), np.int16), np.zeros(len(here), np.int16)
        for rtr, rbox in ref_trees:
            ins = _inside_box(det["ra"], det["dec"], rbox)
            d_o = rtr.query(here, distance_upper_bound=c_v)[0]
            cov += ins; rm += ins & (d_o < c_a); rn += ins & (d_o < c_v)
        rt = route_plate_detections(det["mag_auto"], sc, keep, det["sextractor_flags"], gd, gi, gaia["g"], in_h, c_a, c_v, rm, rn, cov)
        acc.add(gi[rt["qA_idx"]], rt["g_dist_qA"], rt["resid"], rt["z_gaia"], sc[rt["qA_idx"]], rt["sf_qA"], plate_key=pid_str)
        plates_out.append({
            "tau": round(float(tau), 6),
            "mag_comp": None if rt["mag_comp"] is None else round(float(rt["mag_comp"]), 4),
            "queue_A_gaia": len(rt["qA_idx"]),
            "queue_B1_repeaters": len(rt["qB1_idx"]),
            "queue_B2_single_epoch": len(rt["qB2_idx"]),
            "queue_B_unverified_single_plate": len(rt["qB_unverified_idx"]),
            "queue_C_suppressed": len(rt["qC_idx"]),
        })
    fr = acc.compute_field_ranks()
    ev_ord = np.argsort(fr["r_multi"])[:50]
    ev_ids = [int(fr["seen"][pos]) for pos in ev_ord]
    ev_scores = [round(float(fr["sc_multi"][pos]), 4) for pos in ev_ord]
    return plates_out, ev_ids, ev_scores


def _compare_exact(cli_res: dict, ev_plates: list[dict], ev_ids: list[int], ev_scores: list[float], tag: str) -> tuple[list[str], float]:
    mismatches: list[str] = []
    if len(cli_res["plates"]) != len(ev_plates):
        mismatches.append(f"{tag}:plate_count_mismatch: cli={len(cli_res['plates'])} != ev={len(ev_plates)}")
    for cli_p, ev_p in zip(cli_res["plates"], ev_plates):
        for k, v_ev in ev_p.items():
            if cli_p[k] != v_ev:
                mismatches.append(f"{tag}:{cli_p['plate']}.{k}: cli={cli_p[k]} != ev={v_ev}")
    cli_ids = [int(row["gaia_idx"]) for row in cli_res["queue_A_multi_epoch_top"]]
    cli_scores = [float(row["rank_score"]) for row in cli_res["queue_A_multi_epoch_top"]]
    if cli_ids != ev_ids:
        mismatches.append(f"{tag}:top50_ids_mismatch")
    if cli_scores != ev_scores:
        mismatches.append(f"{tag}:top50_scores_not_equal")
    max_diff = max((abs(a - b) for a, b in zip(ev_scores, cli_scores)), default=0.0)
    return mismatches, round(max_diff, 6)


def _run_edge_case_checks(sample_plate: Path, sample_gaia: Path, sample_epoch: float, sample_radii: tuple[float, float, float]) -> dict[str, bool]:
    ra_s, rv_s, rh_s = sample_radii
    model_p = str(ROOT / "plate_flaw_applause_tabular_v1.onnx")

    # 1) Single-plate unverified isolation + full top_n=50 A_single output
    sp = rank_plates([sample_plate], sample_gaia, "recall-safe", model_p, ra_s, rv_s, rh_s, epoch=sample_epoch, top_n=50)
    p0 = sp["plates"][0]
    ok_single = (p0["queue_B2_single_epoch"] == 0) and (p0["isolation_verified"] is False)
    ok_top_n = len(p0["queue_A_single_plate_top"]) == min(50, p0["queue_A_gaia"])

    # 2) Duplicate physical plate_id passed twice must NOT inflate k_epochs > 1
    dup = rank_plates([sample_plate, sample_plate], sample_gaia, "recall-safe", model_p, ra_s, rv_s, rh_s, epochs=f"{sample_epoch},{sample_epoch}", top_n=25)
    ok_dup = not any(row["k_epochs"] > 1 for row in dup["queue_A_multi_epoch_top"])

    # 3) Wrap-safe RA=0 footprint test: ref plate spanning RA 358..2 deg must NOT cover RA=180 deg!
    ref_ra = np.concatenate([np.linspace(358.0, 359.95, 100), np.linspace(0.05, 2.0, 100)])
    ref_dec = np.linspace(-2.0, 2.0, 200)
    wrap_box = _box_from_coords(ref_ra, ref_dec)
    det_ra_180 = np.full(30, 180.0)
    det_dec_0 = np.zeros(30)
    cov_180 = _inside_box(det_ra_180, det_dec_0, wrap_box).astype(np.int16)
    cov_inside = _inside_box(np.array([359.0, 1.0]), np.array([0.0, 0.0]), wrap_box)
    mag_syn = np.concatenate([np.linspace(11.0, 14.0, 25), np.full(5, 12.0)])
    sc_syn, keep_syn, sf_syn = np.full(30, 3.0), np.ones(30, bool), np.zeros(30, dtype=np.int32)
    g_dist_syn = np.concatenate([np.full(25, 1e-6), np.full(5, 1.0)])
    g_idx_syn = np.concatenate([np.arange(25, dtype=np.int64), np.full(5, 25, dtype=np.int64)])
    g_mag_syn = np.linspace(11.0, 15.0, 26)
    rt_wrap = route_plate_detections(
        mag_syn, sc_syn, keep_syn, sf_syn, g_dist_syn, g_idx_syn, g_mag_syn,
        np.zeros(30, bool), chord(3.5), chord(12.0),
        np.zeros(30, np.int16), np.zeros(30, np.int16), cov_180,
    )
    ok_wrap = bool(wrap_box[4] is True and cov_inside.all() and cov_180.sum() == 0 and len(rt_wrap["qB2_idx"]) == 0 and len(rt_wrap["qB_unverified_idx"]) == 5)

    # 4) mag_comp_valid requires >= 20 DISTINCT Gaia stars
    g_idx_dup = np.concatenate([np.arange(25, dtype=np.int64) % 5, np.full(5, 25, dtype=np.int64)])
    rt_few = route_plate_detections(
        mag_syn, sc_syn, keep_syn, sf_syn, g_dist_syn, g_idx_dup, g_mag_syn,
        np.zeros(30, bool), chord(3.5), chord(12.0),
        np.zeros(30, np.int16), np.zeros(30, np.int16), np.ones(30, np.int16),
    )
    ok_distinct = rt_few["mag_comp_valid"] is False
    return {
        "single_plate_unverified": ok_single,
        "a_single_full_top_n": ok_top_n,
        "duplicate_plate_dedup": ok_dup,
        "ra_wrap_0_vs_180_out_of_footprint": ok_wrap,
        "mag_comp_distinct_gaia_stars": ok_distinct,
    }


def run_parity_checks(manifest: dict, sess_t2: ort.InferenceSession) -> dict:
    checks = []
    edge_cases: dict[str, bool] = {}
    for aid, fid in (("106", "t1_a106_f00"), ("102", "t1_a102_f05")):
        fld = next(f for f in manifest["archives"][aid]["fields"] if f["field_id"] == fid)
        g_file = sorted(GAIA_DIR.glob(f"{fid}_g*_crop.npz"))[0]
        ref_paths = resolve_ref_paths(fld)[:-2]
        p_paths, p_epochs, p_radii, p_dims, p_ids = [], [], [], [], []
        for im in fld["images"]:
            p = T1_DIR / "det_t2" / f"p{int(im['plate'])}_s{int(im['scan_id'])}.npz"
            if p.exists():
                p_paths.append(p)
                p_epochs.append(float(im["year_mid"]))
                p_radii.append(_manifest_plate_radii(im))
                p_dims.append((float(im["width"]), float(im["height"])))
                p_ids.append(str(int(im["plate"])))

        # A) Actual shipped CLI subprocess entry point (`rank_applause_candidates.py::main`)
        r_cli = p_radii[0]
        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "cli_out.json"
            cmd = [
                sys.executable, str(ROOT / "rank_applause_candidates.py"),
                *[str(p) for p in p_paths],
                "--gaia", str(g_file),
                "--refs", *[str(rp) for rp in ref_paths],
                "--model", str(ROOT / "plate_flaw_applause_tabular_v1.onnx"),
                "--epochs", ",".join(repr(e) for e in p_epochs),
                "--r-assoc", repr(r_cli[0]), "--r-veto", repr(r_cli[1]), "--r-halo", repr(r_cli[2]),
                "--top", "50", "--out", str(out_json),
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            cli_sub_res = json.loads(out_json.read_text())
        ev_sub_pl, ev_sub_ids, ev_sub_scores = _eval_direct(
            p_paths, p_epochs, [r_cli] * len(p_paths), [None] * len(p_paths), p_ids, g_file, ref_paths, sess_t2,
        )
        mm_sub, diff_sub = _compare_exact(cli_sub_res, ev_sub_pl, ev_sub_ids, ev_sub_scores, "cli_subprocess")

        # B) Per-plate manifest radii & manifest dimensions via shared `rank_plates()`
        cli_man_res = rank_plates(
            p_paths, g_file, "recall-safe", str(ROOT / "plate_flaw_applause_tabular_v1.onnx"),
            r_cli[0], r_cli[1], r_cli[2],
            epochs=",".join(repr(e) for e in p_epochs), ref_paths=ref_paths, top_n=50,
            per_plate_radii=p_radii, per_plate_dims=p_dims,
        )
        ev_man_pl, ev_man_ids, ev_man_scores = _eval_direct(
            p_paths, p_epochs, p_radii, p_dims, p_ids, g_file, ref_paths, sess_t2,
        )
        mm_man, diff_man = _compare_exact(cli_man_res, ev_man_pl, ev_man_ids, ev_man_scores, "manifest_per_plate")

        if aid == "106":
            edge_cases = _run_edge_case_checks(p_paths[0], g_file, p_epochs[0], p_radii[0])
        mismatches = mm_sub + mm_man
        checks.append({
            "field": fid, "archive": int(aid), "n_plates": len(p_paths),
            "cli_subprocess_exact": len(mm_sub) == 0,
            "per_plate_manifest_radii_and_dims_exact": len(mm_man) == 0,
            "top50_ids_exact": (len(mm_sub) == 0 and len(mm_man) == 0),
            "top50_max_score_diff": max(diff_sub, diff_man),
            "exact_parity": len(mismatches) == 0,
            "mismatches": mismatches,
        })
    all_ok = all(c["exact_parity"] for c in checks) and bool(edge_cases) and all(edge_cases.values())
    return {"all_passed": all_ok, "fields": checks, "edge_cases": edge_cases}


def main() -> None:
    manifest = json.loads((INPUTS / "cycle2_track1_manifest.json").read_text())
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(ROOT / "plate_flaw_applause_tabular_v1.onnx"), sess_options=so, providers=["CPUExecutionProvider"])
    res = run_parity_checks(manifest, sess)
    (RESULTS / "cycle3_cli_parity.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
    assert res["all_passed"], f"Parity check failed: {res}"


if __name__ == "__main__":
    main()

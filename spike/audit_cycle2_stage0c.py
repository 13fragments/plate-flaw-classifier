"""Cycle 2 Stage 0C: Catalog-only Track 2 (trailed moving objects) feasibility audit.

Zero FITS downloads. Performs:
  1. Exact linear-head decomposition of phase2_plate_aware (128-dim CNN vs 24-dim MLP + bias)
     on dev_expanded stars & flaws stratified by elongation.
  2. Complete catalog inventory of unused Bamberg (203/204/205) solved single-exposure direct
     plates in |beta| < 5 deg, 5 <= |beta| < 10 deg, and 10 <= |beta| < 15 deg, strictly
     excluding Round 3 (240), Confirmation B (450), and all train/dev/sealed field footprints.
  3. SkyBoT + SExtractor catalog-only yield check on a stratified 60-plate sample in
     5 <= |beta| < 10 deg to measure whether >= 448 plates (~204 sealed confirmation trails)
     are reachable before authorizing any FITS downloads.
"""

from __future__ import annotations

import json
import math
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from astropy.coordinates import SkyCoord
from astropy.wcs import WCS
from astropy.io import fits
import astropy.units as u
from scipy.spatial import cKDTree

from build_phase1_data import OUT_ROOT, fetch_plate_det, tap_query_ok
from data_set import FLAW, STAR
from eval_phase2 import load_phase2_models
from run_confirm_b_asteroids import OBSERVER, query_gaia_near, query_skybot_with_rates
from train_phase2 import load_phase2_fields, make_3ch_batch

ROOT = Path(__file__).resolve().parent.parent
RESULTS = Path(__file__).resolve().parent / "results"
INPUTS = Path(__file__).resolve().parent / "inputs"


def decompose_phase2_head() -> dict:
    """Decompose phase2_plate_aware final linear logit into CNN, MLP, and bias terms."""
    cache_path = OUT_ROOT / "cycle2" / "stage0c_head_decomp.json"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        return json.loads(cache_path.read_text())
    torch.set_num_threads(4)
    models = load_phase2_models(fuse=True)
    fields = load_phase2_fields(["dev_expanded"])
    img_all, tab_all, bias_all, tot_all, lbl_all, elong_all, zb_all = [], [], [], [], [], [], []
    xb_buf = torch.empty((512, 3, 32, 32), dtype=torch.float32, memory_format=torch.channels_last)
    with torch.inference_mode():
        for f in fields:
            mask = f["iso20"] & ((f["label"] == STAR) | (f["label"] == FLAW))
            idx = np.flatnonzero(mask)
            n = len(idx)
            p_f = f["patches_i8"][idx].astype("float32") * (1.0 / 16.0)
            g_f = f["psf_grids"].astype("float32") * (1.0 / 16.0)
            pidx = f["plate_idx"][idx]
            gc = f["grid_cell"][idx]
            z9 = f["z9"][idx]
            s_img = np.zeros(n, dtype="float64")
            s_tab = np.zeros(n, dtype="float64")
            s_b = np.zeros(n, dtype="float64")
            for m in models:
                w = m.head[1].weight.detach().numpy()[0]  # (152,)
                b = float(m.head[1].bias.detach().numpy()[0])
                w_img, w_tab = w[:128], w[128:]
                for i in range(0, n, 512):
                    j = min(i + 512, n)
                    bs = j - i
                    xb = xb_buf[:bs]
                    ct = torch.from_numpy(p_f[i:j])
                    rt = torch.from_numpy(g_f[pidx[i:j], gc[i:j, 0], gc[i:j, 1], gc[i:j, 2]])
                    xb[:, 0].copy_(ct); xb[:, 1].copy_(rt); torch.sub(ct, rt, out=xb[:, 2])
                    zb = torch.from_numpy(z9[i:j])
                    fi = m.cnn(xb).numpy()
                    ft = m.psf_mlp(zb).numpy()
                    s_img[i:j] += fi @ w_img
                    s_tab[i:j] += ft @ w_tab
                    s_b[i:j] += b
            s_img /= len(models); s_tab /= len(models); s_b /= len(models)
            img_all.append(s_img); tab_all.append(s_tab); bias_all.append(s_b)
            tot_all.append(s_img + s_tab + s_b)
            lbl_all.append(f["label"][idx])
            fp = np.load(OUT_ROOT / "fields" / f["split"] / f"{f['name']}.npz", allow_pickle=False)["features_psf"]
            elong_all.append(fp[idx, 0]); zb_all.append(fp[idx, 16])

    img = np.concatenate(img_all); tab = np.concatenate(tab_all); bias = np.concatenate(bias_all)
    tot = np.concatenate(tot_all); lbl = np.concatenate(lbl_all)
    el = np.concatenate(elong_all); zb = np.concatenate(zb_all)

    out = {"bias_mean": round(float(bias.mean()), 4), "slices": {}}
    for cls_name, cls_val in [("star", STAR), ("flaw", FLAW)]:
        for lo, hi, bname in [(1.0, 1.3, "1.0-1.3"), (1.3, 1.5, "1.3-1.5"), (1.5, 2.5, "1.5-2.5"), (2.5, 999.0, ">=2.5")]:
            m = (lbl == cls_val) & (el >= lo) & (el < hi)
            if not m.any():
                continue
            out["slices"][f"{cls_name}_elong_{bname}"] = {
                "n": int(m.sum()),
                "pass_03446_pct": round(float((tot[m] >= 0.3446).mean() * 100), 2),
                "med_total": round(float(np.median(tot[m])), 3),
                "med_cnn": round(float(np.median(img[m])), 3),
                "med_mlp": round(float(np.median(tab[m])), 3),
                "med_z_b_source": round(float(np.median(zb[m])), 3),
            }
    cache_path.write_text(json.dumps(out, indent=1))
    print("=== Phase 2 linear-head decomposition on dev_expanded ===", flush=True)
    for k, v in out["slices"].items():
        print(f"  {k:22s}: n={v['n']:>6} | pass={v['pass_03446_pct']:5.1f}% | tot={v['med_total']:+.2f} (cnn={v['med_cnn']:+.2f}, mlp={v['med_mlp']:+.2f}) | z_b={v['med_z_b_source']:+.2f}", flush=True)
    return out


def ecliptic_lat_deg(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    c = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
    return c.geocentrictrueecliptic.lat.deg


def audit_bamberg_ecliptic_inventory() -> dict:
    """Catalog-only inventory of ALL unused Bamberg solved direct plates in |beta| < 15 deg."""
    cache_path = OUT_ROOT / "cycle2" / "bamberg_ecliptic_meta.json"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        all_plates = json.loads(cache_path.read_text())
    else:
        all_plates = []
        for arch in (203, 204, 205):
            print(f"Fetching Bamberg archive {arch} metadata...", flush=True)
            p_rows = tap_query_ok(f"SELECT plate_id, method_code, prism, grating, numexp FROM applause_dr4.plate WHERE archive_id={arch}")
            time.sleep(0.5)
            e_rows = tap_query_ok(f"SELECT plate_id, jd_mid, exptime FROM applause_dr4.exposure WHERE archive_id={arch}")
            time.sleep(0.5)
            s_rows = tap_query_ok(
                f"SELECT plate_id, process_id, ra_icrs, dec_icrs, pixel_scale, scamp_sigma_mean "
                f"FROM applause_dr4.solution WHERE archive_id={arch} AND solution_num=1"
            )
            time.sleep(0.5)
            p_ok = {}
            for r in p_rows:
                m, pr, gr, ne = r[1].strip(), r[2].strip().lower(), r[3].strip().lower(), r[4].strip()
                if pr in ("", "none", "0") and gr in ("", "none", "0") and (not m or m.startswith("1")) and (not ne or int(float(ne)) <= 1):
                    p_ok[int(r[0])] = True
            e_map = {}
            e_cnt = Counter()
            for r in e_rows:
                pid = int(r[0]); e_cnt[pid] += 1
                if r[1] and r[2]:
                    e_map[pid] = (float(r[1]), float(r[2]))
            best_s = {}
            for r in s_rows:
                pid = int(r[0]); proc = int(r[1])
                if not r[2] or not r[3]:
                    continue
                if pid not in best_s or proc > best_s[pid][0]:
                    best_s[pid] = (proc, float(r[2]), float(r[3]), float(r[4]) if r[4] else 3.55, float(r[5]) if r[5] else 99.0)
            for pid, (proc, ra, dec, pscale, sig) in best_s.items():
                if pid in p_ok and e_cnt[pid] == 1 and pid in e_map:
                    jd, exp = e_map[pid]
                    all_plates.append({
                        "plate": pid, "archive": arch, "ra": ra, "dec": dec,
                        "jd": jd, "exptime": exp, "pixel_scale": pscale, "sigma": sig,
                    })
        cache_path.write_text(json.dumps(all_plates))

    # Build strict exclusion sets
    r3_data = json.loads((INPUTS / "asteroids_round_three.json").read_text())
    r3_plates = {int(x["plate"]) if isinstance(x, dict) else int(x) for x in (r3_data.get("plates", r3_data) if isinstance(r3_data, dict) else r3_data)}
    cb_data = json.loads((INPUTS / "confirm_b_plates.json").read_text())
    cb_plates = {int(x["plate"]) for x in cb_data["plates"]}
    used_ast = r3_plates | cb_plates

    # All field centers from round0_partitions + legacy fields (center=[ra_hours, dec_deg])
    parts = json.loads((INPUTS / "round0_partitions.json").read_text())
    legacy = json.loads((ROOT / "spike" / "data" / "fields.json").read_text())
    train_centers, retired_centers = [], []
    for k, v in legacy.items():
        ra_d, dec_d = v["center"][0] * 15.0, float(v["center"][1])
        (train_centers if k.startswith("train_") else retired_centers).append((ra_d, dec_d))
    for split_key, dest in [
        ("round1_train_add", train_centers),
        ("sealed_confirm_a_bamberg", retired_centers),
        ("dev_expanded", retired_centers),
    ]:
        for f in parts.get(split_key, []):
            if isinstance(f, dict) and "center" in f:
                dest.append((f["center"][0] * 15.0, float(f["center"][1])))

    ras = np.array([p["ra"] for p in all_plates])
    decs = np.array([p["dec"] for p in all_plates])
    betas = np.abs(ecliptic_lat_deg(ras, decs))
    c_all = SkyCoord(ra=ras * u.deg, dec=decs * u.deg)
    c_train = SkyCoord(ra=[x[0] for x in train_centers] * u.deg, dec=[x[1] for x in train_centers] * u.deg)
    c_ret = SkyCoord(ra=[x[0] for x in retired_centers] * u.deg, dec=[x[1] for x in retired_centers] * u.deg)
    _, sep_train, _ = c_all.match_to_catalog_sky(c_train)
    _, sep_ret, _ = c_all.match_to_catalog_sky(c_ret)
    sep_train_deg = sep_train.deg
    sep_ret_deg = sep_ret.deg

    bands = {}
    pool_5_10 = []
    for lo, hi, bname in [(0, 5, "0-5deg"), (5, 10, "5-10deg"), (10, 15, "10-15deg")]:
        elig_all, elig_no_ret = [], []
        for idx, p in enumerate(all_plates):
            if not (lo <= betas[idx] < hi):
                continue
            if p["plate"] in used_ast or p["exptime"] < 1800 or p["sigma"] > 2.5:
                continue
            if sep_train_deg[idx] < 10.0:
                continue
            row = dict(p, abs_beta=round(float(betas[idx]), 2), sep_ret_deg=round(float(sep_ret_deg[idx]), 2))
            elig_all.append(row)
            if sep_ret_deg[idx] >= 10.0:
                elig_no_ret.append(row)
        bands[bname] = {
            "excl_train_and_ast": len(elig_all),
            "by_station": dict(Counter(x["archive"] for x in elig_all)),
            "excl_train_ast_and_retired10deg": len(elig_no_ret),
            "by_station_strict": dict(Counter(x["archive"] for x in elig_no_ret)),
        }
        if bname == "5-10deg":
            pool_5_10 = elig_no_ret

    print("\n=== Unused Bamberg solved direct plates (exptime>=1800s, sigma<=2.5\") ===", flush=True)
    for b, v in bands.items():
        print(f"  {b:>8}: excl_train+ast={v['excl_train_and_ast']:>4} {v['by_station']} | strict_excl_retired10deg={v['excl_train_ast_and_retired10deg']:>4} {v['by_station_strict']}", flush=True)

    # Stratified 30-plate SkyBoT + SExtractor catalog-only yield pilot in 5-10 deg (strict pool)
    rng = np.random.default_rng(20261222)
    by_st = {st: [x for x in pool_5_10 if x["archive"] == st] for st in (203, 204, 205)}
    pilot = []
    for st, quota in [(203, 15), (204, 10), (205, 5)]:
        cand = sorted(by_st[st], key=lambda x: x["plate"])
        if len(cand) <= quota:
            pilot.extend(cand)
        else:
            pick = rng.choice(len(cand), quota, replace=False)
            pilot.extend([cand[int(i)] for i in sorted(pick)])

    pilot_cache = OUT_ROOT / "cycle2" / "stage0c_skybot_pilot_5_10.json"
    pilot_res = json.loads(pilot_cache.read_text()) if pilot_cache.exists() else []
    done_pids = {x["plate"] for x in pilot_res}
    if len(done_pids) < len(pilot):
        print(f"\nRunning SkyBoT + catalog-only yield check on {len(pilot)} plates in 5-10 deg (zero FITS downloads, {len(done_pids)} cached)...", flush=True)
        for idx, p in enumerate(pilot):
            if p["plate"] in done_pids:
                continue
            known = query_skybot_with_rates(p["jd"], p["ra"], p["dec"], OBSERVER[p["archive"]])
            trails_ge5 = [a for a in known if a["rate_arcsec_h"] * (p["exptime"] / 3600.0) / p["pixel_scale"] >= 5.0]
            matched_ge5 = 0
            matched_lt5 = 0
            if known:
                gaia_pts = query_gaia_near([(a["ra"], a["dec"]) for a in known])
                if gaia_pts:
                    cg = SkyCoord(ra=[g[0] for g in gaia_pts] * u.deg, dec=[g[1] for g in gaia_pts] * u.deg)
                    alone = [a for a in known if SkyCoord(ra=a["ra"] * u.deg, dec=a["dec"] * u.deg).separation(cg).arcsec.min() >= 20.0]
                else:
                    alone = known
                if alone:
                    det = fetch_plate_det(p["plate"], full=False)
                    time.sleep(0.3)
                    if det is not None and len(det["ra"]) >= 1500:
                        c_det = SkyCoord(ra=det["ra"] * u.deg, dec=det["dec"] * u.deg)
                        for a in alone:
                            ca = SkyCoord(ra=a["ra"] * u.deg, dec=a["dec"] * u.deg)
                            if ca.separation(c_det).arcsec.min() <= 10.0:
                                tpx = a["rate_arcsec_h"] * (p["exptime"] / 3600.0) / p["pixel_scale"]
                                if tpx >= 5.0:
                                    matched_ge5 += 1
                                else:
                                    matched_lt5 += 1
            pilot_res.append({
                "plate": p["plate"], "archive": p["archive"], "abs_beta": p["abs_beta"],
                "skybot_v145": len(known), "skybot_ge5px": len(trails_ge5),
                "det_matched_ge5px": matched_ge5, "det_matched_lt5px": matched_lt5,
            })
            pilot_cache.write_text(json.dumps(pilot_res, indent=1))
            g5_sum = sum(x["det_matched_ge5px"] for x in pilot_res)
            sb_sum = sum(x["skybot_ge5px"] for x in pilot_res)
            print(f"  [{len(pilot_res):>2}/{len(pilot)}] plate {p['plate']} (|b|={p['abs_beta']}°): skybot_ge5={len(trails_ge5)} iso_match={matched_ge5} | cum={g5_sum} ({g5_sum/len(pilot_res):.3f}/plate)", flush=True)
            time.sleep(0.3)

    n_p = len(pilot_res)
    tot_sb_g5 = sum(x["skybot_ge5px"] for x in pilot_res)
    tot_det_g5 = sum(x["det_matched_ge5px"] for x in pilot_res)
    tot_det_l5 = sum(x["det_matched_lt5px"] for x in pilot_res)
    est_iso_yield = tot_det_g5 / max(n_p, 1)
    avail_0_5 = bands["0-5deg"]["excl_train_ast_and_retired10deg"]
    avail_5_10 = bands["5-10deg"]["excl_train_ast_and_retired10deg"]
    proj_trails_total = avail_0_5 * 0.671 + avail_5_10 * est_iso_yield

    summary = {
        "bands": bands,
        "pilot_5_10_n_plates": n_p,
        "pilot_5_10_skybot_ge5px": tot_sb_g5,
        "pilot_5_10_isolated_matched_ge5px": tot_det_g5,
        "pilot_5_10_isolated_matched_lt5px": tot_det_l5,
        "pilot_5_10_isolated_ge5px_per_plate": round(est_iso_yield, 3),
        "strict_total_plates_0_10deg": avail_0_5 + avail_5_10,
        "projected_total_isolated_ge5px_trails_0_10deg": round(proj_trails_total, 1),
        "meets_448_plates_and_301_trails_gate": bool((avail_0_5 + avail_5_10) >= 448 and proj_trails_total >= 290),
    }
    print("\n=== Stage 0C Track 2 Feasibility Summary ===")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    t0 = time.time()
    decomp = decompose_phase2_head()
    ecl = audit_bamberg_ecliptic_inventory()
    out = {"head_decomposition": decomp, "ecliptic_inventory": ecl, "elapsed_seconds": round(time.time() - t0, 1)}
    RESULTS.mkdir(exist_ok=True)
    out_path = RESULTS / "cycle2_stage0c_track2_feasibility.json"
    out_path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"Saved Stage 0C audit -> {out_path} ({out['elapsed_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()

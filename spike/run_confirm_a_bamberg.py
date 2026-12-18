"""Phase 3 Confirmation A: single-use evaluation on 12 sealed Bamberg South fields.

Builds spike/data/phase1/fields/sealed_confirm_a_bamberg/ from round0_partitions.json
(up to 10 image plates + 30 screened non-overlapping reference plates per field) and
evaluates the locked Phase 2 plate-aware candidate (logit >= 0.3446, dev-93%) against
APPLAUSE (0.9 and dev-90%), GBDT raw/local-PSF, frozen second, and phase1_full.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch

from build_phase1_data import build_new_split
from data_set import FLAW, STAR
from eval_phase1 import RESULTS_DIR, load_eval_fields, load_phase1_models, threshold_for_recall, train_tabular_baselines
from eval_phase2 import attach_all_scores, benchmark_speed_phase2, load_phase2_models
from preprocessing import MAG_EDGES
from train_phase1 import OUT_ROOT
from train_phase2 import load_phase2_fields

LOCKED_P2_THR = 0.3446  # dev_expanded iso20 dev-93% star recall (preregistered 2026-12-18)


def load_dev_thresholds():
    p2 = json.loads((RESULTS_DIR / "phase2_dev_eval.json").read_text())
    thrs = {}
    for iso in ("iso20", "iso60"):
        m = p2[f"dev_expanded_{iso}"]["models"]
        thrs[iso] = {
            "applause_09": 0.9,
            "applause": m["applause"]["thr_exact_90"],
            "gbdt_raw_iso20": m["gbdt_raw_iso20"]["thr_exact_90"],
            "gbdt_local_psf_iso20": m["gbdt_local_psf_iso20"]["thr_exact_90"],
            "frozen_first": m["frozen_first"]["thr_exact_90"],
            "frozen_second": m["frozen_second"]["thr_exact_90"],
            "phase1_full": m["phase1_full"]["thr_exact_90"],
            "phase2_dev90": m["phase2_plate_aware"]["thr_exact_90"],
            "phase2_locked": LOCKED_P2_THR,
        }
    return thrs


def eval_split_fixed_and_matched(items, dev_thrs, iso_key="iso20"):
    w_key = "w60" if iso_key == "iso60" else "w20"
    n_fields = len(items)
    flaw_all = np.concatenate([(f["label"] == FLAW) & f[iso_key] for f in items])
    w_all = np.concatenate([f[w_key] for f in items])
    open_all = np.concatenate([f["label"] == -1 for f in items])
    total_flaws = int(flaw_all.sum())
    total_open = int(open_all.sum())

    # 1. Fixed dev-calibrated cutoffs (NO threshold fitting on sealed Confirmation A!)
    fixed_specs = [
        ("applause_09", "applause", dev_thrs[iso_key]["applause_09"]),
        ("applause_dev90", "applause", dev_thrs[iso_key]["applause"]),
        ("gbdt_raw_dev90", "gbdt_raw_iso20", dev_thrs[iso_key]["gbdt_raw_iso20"]),
        ("gbdt_local_psf_dev90", "gbdt_local_psf_iso20", dev_thrs[iso_key]["gbdt_local_psf_iso20"]),
        ("frozen_first_dev90", "frozen_first", dev_thrs[iso_key]["frozen_first"]),
        ("frozen_second_dev90", "frozen_second", dev_thrs[iso_key]["frozen_second"]),
        ("phase1_full_dev90", "phase1_full", dev_thrs[iso_key]["phase1_full"]),
        ("phase2_dev90_ref", "phase2_plate_aware", dev_thrs[iso_key]["phase2_dev90"]),
        ("phase2_locked_03446", "phase2_plate_aware", dev_thrs[iso_key]["phase2_locked"]),
    ]

    fixed = {}
    per_field_flaws = {}
    per_field_star_num = {}
    per_field_star_den = np.array([float(f[w_key].sum()) for f in items], dtype="float64")
    for label_name, score_key, thr in fixed_specs:
        pf_f, pf_s = [], []
        open_p = 0
        for f in items:
            s = f["scores"][score_key]
            fm = (f["label"] == FLAW) & f[iso_key]
            pf_f.append(int((fm & (s >= thr)).sum()))
            pf_s.append(float((f[w_key] * (s >= thr)).sum()))
            open_p += int(((f["label"] == -1) & (s >= thr)).sum())
        pf_f_arr = np.array(pf_f, dtype="float64")
        pf_s_arr = np.array(pf_s, dtype="float64")
        per_field_flaws[label_name] = pf_f_arr
        per_field_star_num[label_name] = pf_s_arr
        fixed[label_name] = {
            "threshold": round(float(thr), 5),
            "stars_kept": round(float(pf_s_arr.sum() / max(per_field_star_den.sum(), 1e-6)), 4),
            "flaws_passed": int(pf_f_arr.sum()),
            "flaw_pass_rate": round(float(pf_f_arr.sum() / max(total_flaws, 1)), 4),
            "open_passed_rate": round(float(open_p / max(total_open, 1)), 4) if total_open else None,
            "per_field_passed": pf_f,
        }

    # 2. Matched exact 90% and 95% star-recall curves on Confirmation A
    matched = {}
    matched90_pf = {}
    for m in ("applause", "gbdt_raw_iso20", "gbdt_local_psf_iso20", "frozen_first", "frozen_second",
              "frozen_second_s0", "frozen_second_s1", "frozen_second_s2",
              "phase1_full", "phase1_full_s0", "phase1_full_s1", "phase1_full_s2",
              "phase2_plate_aware", "phase2_plate_aware_s0", "phase2_plate_aware_s1", "phase2_plate_aware_s2"):
        s_all = np.concatenate([f["scores"][m] for f in items])
        t90 = threshold_for_recall(w_all, s_all, 0.90)
        t95 = threshold_for_recall(w_all, s_all, 0.95)
        matched[m] = {
            "fpr_at_exact_90": round(float((flaw_all & (s_all >= t90)).sum() / max(total_flaws, 1)), 4),
            "fpr_at_exact_95": round(float((flaw_all & (s_all >= t95)).sum() / max(total_flaws, 1)), 4),
            "thr_exact_90": round(t90, 5),
            "flaws_passed_exact_90": int((flaw_all & (s_all >= t90)).sum()),
        }
        matched90_pf[m] = np.array([int((((f["label"] == FLAW) & f[iso_key]) & (f["scores"][m] >= t90)).sum()) for f in items], dtype="float64")

    # 3. Paired field-clustered 95% bootstrap CIs (5,000 draws across the 12 sealed fields)
    rng = np.random.default_rng(0)
    draws = rng.integers(0, n_fields, (5000, n_fields))

    def boot_ratio(a, b):
        ratios = a[draws].sum(axis=1) / np.maximum(b[draws].sum(axis=1), 1.0)
        r = float(a.sum() / max(b.sum(), 1.0))
        return {
            "ratio": round(r, 4),
            "rel_reduction_pct": round(100.0 * (1.0 - r), 2),
            "ci95_by_field": [round(float(x), 4) for x in np.percentile(ratios, (2.5, 97.5))],
        }

    def boot_star_diff_pp(sa, sb):
        den = np.maximum(per_field_star_den[draws].sum(axis=1), 1e-6)
        diffs = 100.0 * (sa[draws].sum(axis=1) - sb[draws].sum(axis=1)) / den
        d0 = 100.0 * float((sa.sum() - sb.sum()) / max(per_field_star_den.sum(), 1e-6))
        return {
            "diff_pp": round(d0, 2),
            "ci95_by_field_pp": [round(float(x), 2) for x in np.percentile(diffs, (2.5, 97.5))],
            "lower_95_onesided_pp": round(float(np.percentile(diffs, 5.0)), 2),
        }

    paired_fixed = {}
    for ref in ("frozen_second_dev90", "phase1_full_dev90", "gbdt_local_psf_dev90", "applause_dev90", "applause_09"):
        paired_fixed[f"phase2_locked_over_{ref}"] = boot_ratio(per_field_flaws["phase2_locked_03446"], per_field_flaws[ref])
        paired_fixed[f"phase2_locked_star_diff_vs_{ref}"] = boot_star_diff_pp(per_field_star_num["phase2_locked_03446"], per_field_star_num[ref])
    paired_fixed["phase2_dev90_ref_over_frozen_second_dev90"] = boot_ratio(per_field_flaws["phase2_dev90_ref"], per_field_flaws["frozen_second_dev90"])

    paired_matched90 = {}
    for ref in ("frozen_second", "phase1_full", "gbdt_local_psf_iso20", "applause"):
        paired_matched90[f"phase2_over_{ref}_exact90"] = boot_ratio(matched90_pf["phase2_plate_aware"], matched90_pf[ref])

    # 4. Per-station, per-density, and per-mag-bin at fixed cutoffs (locked 0.3446 vs second dev-90%)
    t_p2 = dev_thrs[iso_key]["phase2_locked"]
    t_sec = dev_thrs[iso_key]["frozen_second"]
    t_p1 = dev_thrs[iso_key]["phase1_full"]
    by_station = {}
    for st_id in (203, 204, 205):
        tf, fp2, fp1, fsec, ws, kp2, ksec = 0, 0, 0, 0, 0.0, 0.0, 0.0
        for f in items:
            ms = f["stations"][f["plate_idx"]] == st_id
            fm = ms & (f["label"] == FLAW) & f[iso_key]
            wm = f[w_key] * ms
            tf += int(fm.sum())
            fp2 += int((fm & (f["scores"]["phase2_plate_aware"] >= t_p2)).sum())
            fp1 += int((fm & (f["scores"]["phase1_full"] >= t_p1)).sum())
            fsec += int((fm & (f["scores"]["frozen_second"] >= t_sec)).sum())
            ws += float(wm.sum())
            kp2 += float((wm * (f["scores"]["phase2_plate_aware"] >= t_p2)).sum())
            ksec += float((wm * (f["scores"]["frozen_second"] >= t_sec)).sum())
        if tf:
            by_station[str(st_id)] = {
                "flaws": tf,
                "second_fpr": round(fsec / tf, 4),
                "phase1_fpr": round(fp1 / tf, 4),
                "phase2_locked_fpr": round(fp2 / tf, 4),
                "phase2_over_second": round(fp2 / max(fsec, 1), 4),
                "second_star_keep": round(ksec / max(ws, 1e-6), 4),
                "phase2_locked_star_keep": round(kp2 / max(ws, 1e-6), 4),
            }

    by_density = {}
    for dname, cond in (("dense", lambda gb: abs(gb) < 20.0), ("sparse", lambda gb: abs(gb) >= 20.0)):
        sub = [f for f in items if cond(f["meta"]["gal_b"])]
        tf = sum(int(((f["label"] == FLAW) & f[iso_key]).sum()) for f in sub)
        fp2 = sum(int(((f["label"] == FLAW) & f[iso_key] & (f["scores"]["phase2_plate_aware"] >= t_p2)).sum()) for f in sub)
        fsec = sum(int(((f["label"] == FLAW) & f[iso_key] & (f["scores"]["frozen_second"] >= t_sec)).sum()) for f in sub)
        ws = sum(float(f[w_key].sum()) for f in sub)
        kp2 = sum(float((f[w_key] * (f["scores"]["phase2_plate_aware"] >= t_p2)).sum()) for f in sub)
        by_density[dname] = {
            "fields": len(sub), "flaws": tf,
            "second_fpr": round(fsec / max(tf, 1), 4),
            "phase2_locked_fpr": round(fp2 / max(tf, 1), 4),
            "phase2_over_second": round(fp2 / max(fsec, 1), 4),
            "phase2_locked_star_keep": round(kp2 / max(ws, 1e-6), 4),
        }

    all_mag = np.concatenate([f["mag_auto"] for f in items])
    all_p2 = np.concatenate([f["scores"]["phase2_plate_aware"] for f in items])
    all_sec = np.concatenate([f["scores"]["frozen_second"] for f in items])
    mb = np.digitize(np.nan_to_num(all_mag, nan=99.0), MAG_EDGES)
    by_mag = {}
    for b, lbl in enumerate(("<8.5", "8.5-9.5", "9.5-10.5", "10.5-11.5", ">=11.5")):
        m = mb == b
        ws = float(w_all[m].sum())
        nf = int((flaw_all & m).sum())
        if nf > 0 and ws > 0:
            by_mag[lbl] = {
                "flaws": nf,
                "second_fpr": round(float((flaw_all & m & (all_sec >= t_sec)).sum() / nf), 4),
                "phase2_locked_fpr": round(float((flaw_all & m & (all_p2 >= t_p2)).sum() / nf), 4),
                "second_star_keep": round(float((w_all[m] * (all_sec[m] >= t_sec)).sum() / ws), 4),
                "phase2_locked_star_keep": round(float((w_all[m] * (all_p2[m] >= t_p2)).sum() / ws), 4),
            }

    # 5. Seed spread
    seed_spread = {}
    for base in ("frozen_second", "phase1_full", "phase2_plate_aware"):
        vals = [matched[f"{base}_s{i}"]["fpr_at_exact_90"] for i in range(3)]
        seed_spread[base] = {
            "seed_fprs_exact90": vals,
            "rel_spread": round((max(vals) - min(vals)) / max(float(np.mean(vals)), 1e-6), 4),
            "ensemble_fpr_exact90": matched[base]["fpr_at_exact_90"],
        }

    # Per-field detail table
    fields_table = []
    for i, f in enumerate(items):
        fm = (f["label"] == FLAW) & f[iso_key]
        fields_table.append({
            "field": f["name"],
            "gal_b": f["meta"]["gal_b"],
            "plates": int(len(f["plate_ids"])),
            "flaws": int(fm.sum()),
            "applause_09": int(per_field_flaws["applause_09"][i]),
            "applause_dev90": int(per_field_flaws["applause_dev90"][i]),
            "frozen_second_dev90": int(per_field_flaws["frozen_second_dev90"][i]),
            "phase1_full_dev90": int(per_field_flaws["phase1_full_dev90"][i]),
            "phase2_locked_03446": int(per_field_flaws["phase2_locked_03446"][i]),
            "phase2_star_keep": round(float(per_field_star_num["phase2_locked_03446"][i] / max(per_field_star_den[i], 1e-6)), 4),
        })

    return {
        "n_fields": n_fields,
        "n_plates": int(sum(len(f["plate_ids"]) for f in items)),
        "total_flaws": total_flaws,
        "total_open_sample": total_open,
        "fixed_dev_thresholds": fixed,
        "matched_recall": matched,
        "paired_fixed_ci": paired_fixed,
        "paired_matched90_ci": paired_matched90,
        "by_station_fixed": by_station,
        "by_density_fixed": by_density,
        "by_mag_fixed": by_mag,
        "seed_spread": seed_spread,
        "per_field": fields_table,
    }


if __name__ == "__main__":
    torch.set_num_threads(4)
    t0 = time.time()
    manifest = json.loads((Path(__file__).parent / "inputs" / "round0_partitions.json").read_text())

    # Step 1: Build sealed Confirmation A dataset (12 fresh Bamberg fields, up to 10 image plates each)
    build_new_split("sealed_confirm_a_bamberg", manifest["sealed_confirm_a_bamberg"], is_eval=True, max_img_plates=10)

    # Step 2: Load locked models & dev-calibrated baselines
    m_p1 = load_phase1_models("full")
    m_p2 = load_phase2_models(fuse=True)
    gbdt_raw, gbdt_psf = train_tabular_baselines(["legacy_train", "round1_train_add"])
    dev_thrs = load_dev_thresholds()

    # Step 3: Score all 12 sealed Confirmation A fields once
    eval1 = load_eval_fields("sealed_confirm_a_bamberg")
    eval2 = load_phase2_fields(["sealed_confirm_a_bamberg"])
    attach_all_scores(eval1, eval2, m_p1, m_p2, gbdt_raw, gbdt_psf)

    iso20 = eval_split_fixed_and_matched(eval1, dev_thrs, "iso20")
    iso60 = eval_split_fixed_and_matched(eval1, dev_thrs, "iso60")
    speed = benchmark_speed_phase2(m_p2, 4096)

    # Evaluate preregistered Confirmation A decision rule
    pf = iso20["paired_fixed_ci"]
    fx = iso20["fixed_dev_thresholds"]
    checks = {
        "cut_vs_applause_09_ge_50pct": pf["phase2_locked_over_applause_09"]["rel_reduction_pct"] >= 50.0,
        "cut_vs_applause_dev90_ge_50pct": pf["phase2_locked_over_applause_dev90"]["rel_reduction_pct"] >= 50.0,
        "cut_vs_second_ge_20pct": pf["phase2_locked_over_frozen_second_dev90"]["rel_reduction_pct"] >= 20.0,
        "upper_ci_vs_second_lt_080": pf["phase2_locked_over_frozen_second_dev90"]["ci95_by_field"][1] < 0.80,
        "star_keep_ge_90pct": fx["phase2_locked_03446"]["stars_kept"] >= 0.90,
        "star_diff_vs_second_gt_minus3pp": pf["phase2_locked_star_diff_vs_frozen_second_dev90"]["lower_95_onesided_pp"] > -3.0,
        "speed_ge_1000_per_sec": speed["cutouts_per_sec_one_core_end_to_end"] >= 1000,
    }

    out = {
        "locked_candidate": "phase2_plate_aware",
        "locked_threshold": LOCKED_P2_THR,
        "parameters_total": 82707,
        "confirm_a_iso20": iso20,
        "confirm_a_iso60": iso60,
        "speed_one_core_fused": speed,
        "preregistered_checks": checks,
        "confirm_a_passed": all(checks.values()),
        "elapsed_seconds": round(time.time() - t0, 1),
    }

    dest = RESULTS_DIR / "phase3_confirm_a_bamberg.json"
    dest.write_text(json.dumps(out, indent=1))

    for tag in ("confirm_a_iso20", "confirm_a_iso60"):
        s = out[tag]
        print(f"\n=== CONFIRMATION A {tag.upper()} ({s['n_fields']} fields, {s['n_plates']} plates, {s['total_flaws']} flaws) ===")
        for k, v in s["fixed_dev_thresholds"].items():
            print(f"  {k:24s} (thr={v['threshold']:7.4f}): keep={v['stars_kept']:.4f} fpr={v['flaw_pass_rate']:.4f} ({v['flaws_passed']:5d}) open={v['open_passed_rate']}")
        print("  Paired fixed CIs:", json.dumps(s["paired_fixed_ci"], indent=2))
        print("  Paired matched90 CIs:", json.dumps(s["paired_matched90_ci"], indent=2))
        print("  By station:", json.dumps(s["by_station_fixed"], indent=2))
    print("\nSpeed:", speed)
    print("Preregistered checks:", json.dumps(checks, indent=2), "-> PASSED=" + str(out["confirm_a_passed"]))
    print(f"Saved -> {dest}", flush=True)

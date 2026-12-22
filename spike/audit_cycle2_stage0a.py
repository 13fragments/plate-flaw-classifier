"""Cycle 2 Stage 0A: APPLAUSE DR4 cross-archive metadata, depth, and strip-multiplicity audit.

Queries metadata tables only (plate, exposure, solution, phot_calib, scan) using one serial
TAP connection. Inspects Track 1 training/dev candidates (208, 101, 103, 106, 102) and
structure-only metadata for sealed confirmation archives (301 Tartu, 401 Tautenburg) without
downloading any scans or source tables.
"""

from __future__ import annotations

import json
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

from build_phase1_data import OUT_ROOT, tap_query_ok

RESULTS = Path(__file__).resolve().parent / "results"
META_DIR = OUT_ROOT / "cycle2" / "meta"

ARCHIVES = [
    (208, "Bamberg Northern Sky Patrol", "train_candidate"),
    (101, "Hamburg Lippert-Astrograph", "train_candidate"),
    (103, "Hamburg 1m-Spiegelteleskop", "train_candidate"),
    (106, "Hamburg AG-Teleskop", "dev_transfer"),
    (102, "Hamburg Grosser Schmidt", "dev_transfer"),
    (301, "Tartu Old Observatory", "sealed_confirm_metadata_only"),
    (401, "Tautenburg 2m Schmidt", "sealed_confirm_metadata_only"),
]


def safe_float(val: str) -> float | None:
    if val in ("", None, "None", "nan", "NaN"):
        return None
    try:
        return float(val)
    except ValueError:
        return None


def qstats(vals: list[float]) -> dict:
    clean = sorted(v for v in vals if v is not None)
    if not clean:
        return {"n": 0}
    n = len(clean)
    return {
        "n": n,
        "p10": round(clean[int(0.10 * (n - 1))], 3),
        "p50": round(statistics.median(clean), 3),
        "p90": round(clean[int(0.90 * (n - 1))], 3),
        "min": round(clean[0], 3),
        "max": round(clean[-1], 3),
    }


def is_direct_single_exp(plate_row: dict, n_exp_rows: int) -> tuple[bool, str]:
    """Conservative check for single-exposure direct photography across APPLAUSE archives."""
    prism = (plate_row["prism"] or "").strip().lower()
    grating = (plate_row["grating"] or "").strip().lower()
    method = (plate_row["method_code"] or "").strip()
    numexp = plate_row["numexp"]
    if prism not in ("", "none", "0"):
        return False, "prism"
    if grating not in ("", "none", "0"):
        return False, "grating"
    # WFPDB method_code: 1 = direct photograph, 2 = objective prism, 3 = multi-exp, etc.
    # Blank method_code is common in Bamberg; reject explicit non-1 codes.
    if method and not method.startswith("1"):
        return False, f"method_{method}"
    if numexp is not None and numexp > 1:
        return False, "numexp_gt1"
    if n_exp_rows > 1:
        return False, "multi_exposure_rows"
    return True, "ok"


def audit_archive(arch_id: int, name: str, role: str) -> dict:
    META_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = META_DIR / f"arch_{arch_id}_raw.json"
    if cache_path.exists():
        raw = json.loads(cache_path.read_text())
    else:
        print(f"Fetching metadata for archive {arch_id} ({name})...", flush=True)
        p_rows = tap_query_ok(
            f"SELECT plate_id, plate_num, method_code, prism, grating, numexp, telescope, emulsion, filter, date_orig "
            f"FROM applause_dr4.plate WHERE archive_id={arch_id}"
        )
        time.sleep(0.5)
        e_rows = tap_query_ok(
            f"SELECT plate_id, exposure_num, exptime, jd_mid, year_mid, ra_icrs, dec_icrs, method_code "
            f"FROM applause_dr4.exposure WHERE archive_id={arch_id}"
        )
        time.sleep(0.5)
        s_rows = tap_query_ok(
            f"SELECT plate_id, process_id, scan_id, solution_num, ra_icrs, dec_icrs, fov1, fov2, "
            f"pixel_scale, source_density, scamp_sigma_mean, num_xmatch, num_gaia_edr3 "
            f"FROM applause_dr4.solution WHERE archive_id={arch_id} AND solution_num=1"
        )
        time.sleep(0.5)
        c_rows = tap_query_ok(
            f"SELECT plate_id, process_id, scan_id, bright_limit, faint_limit, plate_mag_lim, "
            f"plate_mag_brightest, plate_mag_maxden, color_term, num_calib_stars, rmse_median "
            f"FROM applause_dr4.phot_calib WHERE archive_id={arch_id} AND solution_num=1"
        )
        time.sleep(0.5)
        sc_rows = tap_query_ok(
            f"SELECT scan_id, plate_id, naxis1, naxis2, minval, maxval, scanner, pixel_size1, file_size "
            f"FROM applause_dr4.scan WHERE archive_id={arch_id}"
        )
        time.sleep(0.5)
        raw = {"plate": p_rows, "exposure": e_rows, "solution": s_rows, "phot_calib": c_rows, "scan": sc_rows}
        cache_path.write_text(json.dumps(raw))

    plates = {}
    method_counts = Counter()
    prism_counts = Counter()
    telescopes = Counter()
    for r in raw["plate"]:
        pid = int(r[0])
        mcode = r[2].strip()
        prism = r[3].strip()
        method_counts[mcode or "(blank)"] += 1
        if prism:
            prism_counts[prism] += 1
        telescopes[r[6].strip() or "(blank)"] += 1
        plates[pid] = {
            "plate_num": r[1].strip(),
            "method_code": mcode,
            "prism": prism,
            "grating": r[4].strip(),
            "numexp": int(float(r[5])) if safe_float(r[5]) is not None else None,
            "telescope": r[6].strip(),
            "emulsion": r[7].strip(),
            "filter": r[8].strip(),
        }

    exp_by_plate = defaultdict(list)
    for r in raw["exposure"]:
        exp_by_plate[int(r[0])].append({
            "exptime": safe_float(r[2]),
            "jd_mid": safe_float(r[3]),
            "year_mid": safe_float(r[4]),
            "exp_method": r[7].strip(),
        })

    sol_by_plate = defaultdict(list)
    for r in raw["solution"]:
        sol_by_plate[int(r[0])].append({
            "process_id": int(r[1]),
            "scan_id": int(r[2]),
            "ra": safe_float(r[4]),
            "dec": safe_float(r[5]),
            "fov1": safe_float(r[6]),
            "fov2": safe_float(r[7]),
            "pixel_scale": safe_float(r[8]),
            "source_density": safe_float(r[9]),
            "scamp_sigma_mean": safe_float(r[10]),
            "num_xmatch": safe_float(r[11]),
            "num_gaia_edr3": safe_float(r[12]),
        })

    calib_by_proc = {}
    for r in raw["phot_calib"]:
        calib_by_proc[(int(r[0]), int(r[1]))] = {
            "bright_limit": safe_float(r[3]),
            "faint_limit": safe_float(r[4]),
            "plate_mag_lim": safe_float(r[5]),
            "color_term": safe_float(r[8]),
            "num_calib_stars": safe_float(r[9]),
            "rmse_median": safe_float(r[10]),
        }

    scans_by_plate = defaultdict(list)
    scan_dims = []
    file_sizes_mb = []
    scanners = Counter()
    for r in raw["scan"]:
        sid, pid = int(r[0]), int(r[1])
        n1, n2 = safe_float(r[2]), safe_float(r[3])
        fsz = safe_float(r[8])
        scanners[r[6].strip() or "(blank)"] += 1
        scans_by_plate[pid].append({"scan_id": sid, "naxis1": n1, "naxis2": n2, "minval": safe_float(r[4]), "maxval": safe_float(r[5])})
        if n1 and n2:
            scan_dims.append((int(n1), int(n2)))
        if fsz:
            file_sizes_mb.append(fsz / (1024 * 1024))

    reject_reasons = Counter()
    eligible_pids = []
    scans_per_sol_plate = Counter()
    procs_per_sol_plate = Counter()
    scales, fov1s, fov2s, sigmas, densities, exptimes = [], [], [], [], [], []
    faint_lims, plate_mag_lims, color_terms, years = [], [], [], []

    for pid, sols in sol_by_plate.items():
        prow = plates.get(pid)
        if not prow:
            reject_reasons["missing_plate_row"] += 1
            continue
        ok, reason = is_direct_single_exp(prow, len(exp_by_plate[pid]))
        if not ok:
            reject_reasons[reason] += 1
            continue
        eligible_pids.append(pid)
        distinct_scans = len({s["scan_id"] for s in sols})
        distinct_procs = len({s["process_id"] for s in sols})
        scans_per_sol_plate[distinct_scans] += 1
        procs_per_sol_plate[distinct_procs] += 1
        best = max(sols, key=lambda x: x["process_id"])
        scales.append(best["pixel_scale"])
        fov1s.append(best["fov1"])
        fov2s.append(best["fov2"])
        sigmas.append(best["scamp_sigma_mean"])
        densities.append(best["source_density"])
        if exp_by_plate[pid]:
            exptimes.append(exp_by_plate[pid][0]["exptime"])
            years.append(exp_by_plate[pid][0]["year_mid"])
        cal = calib_by_proc.get((pid, best["process_id"]))
        if cal:
            faint_lims.append(cal["faint_limit"])
            plate_mag_lims.append(cal["plate_mag_lim"])
            color_terms.append(cal["color_term"])

    summary = {
        "archive_id": arch_id,
        "name": name,
        "role": role,
        "total_plates": len(plates),
        "solved_plates_any": len(sol_by_plate),
        "eligible_direct_single_exp_solved": len(eligible_pids),
        "reject_reasons_among_solved": dict(reject_reasons.most_common(10)),
        "method_codes_all": dict(method_counts.most_common(8)),
        "prism_values_all": dict(prism_counts.most_common(6)),
        "telescopes": dict(telescopes.most_common(5)),
        "scanners": dict(scanners.most_common(5)),
        "distinct_solved_scans_per_plate": {str(k): v for k, v in sorted(scans_per_sol_plate.items())},
        "distinct_solved_procs_per_plate": {str(k): v for k, v in sorted(procs_per_sol_plate.items())},
        "scan_naxis_top5": [{"dim": f"{d[0]}x{d[1]}", "count": c} for d, c in Counter(scan_dims).most_common(5)],
        "scan_file_mb": qstats(file_sizes_mb),
        "pixel_scale_arcsec": qstats(scales),
        "fov1_deg": qstats(fov1s),
        "fov2_deg": qstats(fov2s),
        "scamp_sigma_mean_arcsec": qstats(sigmas),
        "source_density_deg2": qstats(densities),
        "exptime_sec": qstats(exptimes),
        "year_mid": qstats(years),
        "phot_faint_limit_mag": qstats(faint_lims),
        "phot_plate_mag_lim": qstats(plate_mag_lims),
        "phot_color_term": qstats(color_terms),
    }
    print(
        f"  arch {arch_id:>3} ({role:15s}): solved={len(sol_by_plate):>5} -> eligible_direct={len(eligible_pids):>5} | "
        f"scale={summary['pixel_scale_arcsec'].get('p50')} \"/px | fov={summary['fov1_deg'].get('p50')}x{summary['fov2_deg'].get('p50')}° | "
        f"faint_lim={summary['phot_faint_limit_mag'].get('p50')} (p90={summary['phot_faint_limit_mag'].get('p90')}) | "
        f"scans/plate={summary['distinct_solved_scans_per_plate']} | mb_p50={summary['scan_file_mb'].get('p50')}",
        flush=True,
    )
    return summary


def main() -> None:
    t0 = time.time()
    out = {"archives": [], "elapsed_seconds": 0.0}
    for aid, nm, role in ARCHIVES:
        out["archives"].append(audit_archive(aid, nm, role))
    out["elapsed_seconds"] = round(time.time() - t0, 1)
    RESULTS.mkdir(exist_ok=True)
    out_path = RESULTS / "cycle2_stage0a_metadata.json"
    out_path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"\nSaved Stage 0A audit -> {out_path} ({out['elapsed_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()

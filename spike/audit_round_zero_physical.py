"""Round 0 physical audit (part 1): deep Gaia DR3 (G < 21) with proper motion propagated to plate epoch.

Queries Gaia DR3 around a stratified sample of frozen second's passed flaws, rejected flaws,
and lost stars across development, test_cen, test_dense, and test_sparse, with +/-60" shifted controls.
"""
import csv
import gzip
import io
import json
import time
import urllib.parse
import urllib.request
from math import cos, hypot, radians
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from archive import query as applause_query
from audit_test import isolated
from data_set import DATA, FLAW, fields, load_plate, star_weights
from label_detections import vectors

GAIA = "https://gea.esac.esa.int/tap-server/tap/sync"

EVAL_FIELDS = ("development", "test_cen", "test_dense", "test_sparse")
JD_GAIA = 2457388.5  # J2016.0
SEARCH_ARCSEC = 35.0


def fetch_plate_jds(plate_ids):
    ids = ",".join(str(p) for p in sorted(set(plate_ids)))
    rows, status = applause_query(f"SELECT plate_id, jd_mid FROM applause_dr4.exposure WHERE plate_id IN ({ids})")
    assert status == "OK", status
    out = {}
    for p, jd in rows:
        if jd:
            out[str(p)] = float(jd)
    return out


def query_gaia_batch(centers, radius_arcsec=SEARCH_ARCSEC):
    """Query Gaia DR3 (all magnitudes, with proper motions) around a batch of (ra, dec) points."""
    rad_deg = radius_arcsec / 3600.0
    cond = " OR ".join(f"1=CONTAINS(POINT(ra,dec),CIRCLE({ra:.6f},{dec:.6f},{rad_deg:.6f}))" for ra, dec in centers)
    text = f"SELECT ra, dec, pmra, pmdec, phot_g_mean_mag, bp_rp FROM gaiadr3.gaia_source WHERE ({cond})"
    body = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": text}).encode()
    for attempt in range(6):
        try:
            req = urllib.request.Request(GAIA, body, {"User-Agent": "research-client"})
            with urllib.request.urlopen(req, timeout=180) as reply:
                raw = reply.read()
            break
        except OSError as err:
            if attempt == 5:
                raise RuntimeError(err) from err
            time.sleep(8 * (attempt + 1))
    raw = gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw
    rows = []
    for r in list(csv.reader(io.StringIO(raw.decode("utf-8", "replace"))))[1:]:
        if len(r) < 6 or not r[0] or not r[1]:
            continue
        rows.append((
            float(r[0]), float(r[1]),
            float(r[2]) if r[2] else 0.0,
            float(r[3]) if r[3] else 0.0,
            float(r[4]) if r[4] else 99.0,
            float(r[5]) if r[5] else np.nan,
        ))
    return rows


def match_at_epoch(ra, dec, jd_mid, gaia_rows):
    """Propagate Gaia rows from J2016.0 to jd_mid and return nearest matches in magnitude strata."""
    dt_yr = (jd_mid - JD_GAIA) / 365.25
    cosd = cos(radians(dec))
    out = {
        "bright_lt155_12": None,       # High-PM star moved >20" since plate epoch
        "bright_lt155_35": None,       # Locally astrometrically shifted bright star
        "faint_155_175_8": None,       # Faint star just below 15.5 cutoff
        "veryfaint_175_21_8": None,    # Very faint star
        "best_match_8": None,
    }
    best = {}
    for gra, gdec, pmra, pmdec, gmag, bprp in gaia_rows:
        # Epoch position
        dec_ep = gdec + (pmdec / 3600000.0) * dt_yr
        ra_ep = gra + (pmra / 3600000.0) * dt_yr / max(abs(cos(radians(gdec))), 1e-4)
        d_ep = hypot((ra_ep - ra) * cosd, dec_ep - dec) * 3600.0
        d_2016 = hypot((gra - ra) * cosd, gdec - dec) * 3600.0
        item = (d_ep, gmag, d_2016, hypot(pmra, pmdec), None if np.isnan(bprp) else round(bprp, 2))
        if gmag < 15.5 and d_ep < 12.0 and ("bright_lt155_12" not in best or d_ep < best["bright_lt155_12"][0]):
            best["bright_lt155_12"] = item
        if gmag < 15.5 and 12.0 <= d_ep < 35.0 and ("bright_lt155_35" not in best or d_ep < best["bright_lt155_35"][0]):
            best["bright_lt155_35"] = item
        if 15.5 <= gmag < 17.5 and d_ep < 8.0 and ("faint_155_175_8" not in best or d_ep < best["faint_155_175_8"][0]):
            best["faint_155_175_8"] = item
        if 17.5 <= gmag < 21.0 and d_ep < 8.0 and ("veryfaint_175_21_8" not in best or d_ep < best["veryfaint_175_21_8"][0]):
            best["veryfaint_175_21_8"] = item
        if d_ep < 8.0 and ("best_match_8" not in best or gmag < best["best_match_8"][1]):
            best["best_match_8"] = item
    for k, v in best.items():
        out[k] = {"d_ep": round(v[0], 2), "g": round(v[1], 2), "d_2016": round(v[2], 2), "pm_mas_yr": round(v[3], 1), "bp_rp": v[4]}
    return out


if __name__ == "__main__":
    t0 = time.time()
    rng = np.random.default_rng(20261217)
    limit = json.loads((Path(__file__).parent / "results" / "limits.json").read_text())["limits"]["second"]

    all_plates = [p for n in EVAL_FIELDS for p in fields()[n]["images"]]
    jds = fetch_plate_jds(all_plates)

    # Build stratified sample: 50 passed flaws, 25 rejected flaws, 25 lost stars per field
    records = []
    for name in EVAL_FIELDS:
        gaia = np.load(DATA / f"gaia_{name}.npz")
        saved = np.load(DATA / "scores" / f"{name}.npz")
        tree = cKDTree(vectors(gaia["ra"], gaia["dec"]))
        pools = {"passed_flaw": [], "rejected_flaw": [], "lost_star": []}
        for plate in fields()[name]["images"]:
            if plate not in jds:
                continue
            p = load_plate(plate, images=False)
            p["label"] = np.where(isolated(p, tree), p["label"], -1)
            weight, usable = star_weights(p)
            if not usable.any():
                continue
            s = saved[f"second_{plate}"]
            good = s >= limit
            for k in np.flatnonzero(usable & good):
                pools["passed_flaw"].append((name, plate, int(k), float(p["ra"][k]), float(p["dec"][k]), float(p["brightness"][k]), float(s[k]), float(p["score"][k])))
            for k in np.flatnonzero(usable & ~good):
                pools["rejected_flaw"].append((name, plate, int(k), float(p["ra"][k]), float(p["dec"][k]), float(p["brightness"][k]), float(s[k]), float(p["score"][k])))
            for k in np.flatnonzero((weight > 0) & ~good):
                pools["lost_star"].append((name, plate, int(k), float(p["ra"][k]), float(p["dec"][k]), float(p["brightness"][k]), float(s[k]), float(p["score"][k])))
        for group, quota in (("passed_flaw", 50), ("rejected_flaw", 25), ("lost_star", 25)):
            pool = pools[group]
            take = rng.choice(len(pool), min(quota, len(pool)), replace=False)
            for i in take:
                rec = pool[i]
                records.append({"group": group, "field": rec[0], "plate": rec[1], "index": rec[2], "ra": rec[3], "dec": rec[4], "mag_auto": round(rec[5], 2), "second": round(rec[6], 3), "applause": round(rec[7], 3), "jd_mid": jds[rec[1]]})

    print(f"Querying Gaia DR3 (G<21, with PM) for {len(records)} objects + 2x shifted controls...", flush=True)
    # Batch queries: 20 objects -> 60 circles per query (20 real + 40 shifted)
    batch_size = 20
    for i in range(0, len(records), batch_size):
        chunk = records[i:i + batch_size]
        centers = []
        for r in chunk:
            centers.append((r["ra"], r["dec"]))
            centers.append((r["ra"], r["dec"] + 60.0 / 3600.0))
            centers.append((r["ra"], r["dec"] - 60.0 / 3600.0))
        grows = query_gaia_batch(centers, SEARCH_ARCSEC)
        for r in chunk:
            r["here"] = match_at_epoch(r["ra"], r["dec"], r["jd_mid"], grows)
            r["shift_plus"] = match_at_epoch(r["ra"], r["dec"] + 60.0 / 3600.0, r["jd_mid"], grows)
            r["shift_minus"] = match_at_epoch(r["ra"], r["dec"] - 60.0 / 3600.0, r["jd_mid"], grows)
        if (i // batch_size) % 5 == 0 or i + batch_size >= len(records):
            print(f"  completed {min(i + batch_size, len(records))}/{len(records)} ({round(time.time() - t0)}s)", flush=True)

    # Summarize by group and field
    summary = {}
    keys = ("bright_lt155_12", "bright_lt155_35", "faint_155_175_8", "veryfaint_175_21_8")
    for group in ("passed_flaw", "rejected_flaw", "lost_star"):
        sub = [r for r in records if r["group"] == group]
        s = {"n": len(sub)}
        for k in keys:
            here_rate = float(np.mean([r["here"][k] is not None for r in sub]))
            ctrl_rate = float(np.mean([r[c][k] is not None for r in sub for c in ("shift_plus", "shift_minus")]))
            s[k] = {"here": round(here_rate, 4), "control": round(ctrl_rate, 4), "excess": round(here_rate - ctrl_rate, 4)}
        # Combined catalog-explained rate: high-PM bright OR faint 15.5-17.5 OR shifted bright 12-35"
        any_here = float(np.mean([any(r["here"][k] is not None for k in keys[:3]) for r in sub]))
        any_ctrl = float(np.mean([any(r[c][k] is not None for k in keys[:3]) for r in sub for c in ("shift_plus", "shift_minus")]))
        s["any_bright_pm_shift_or_faint175"] = {"here": round(any_here, 4), "control": round(any_ctrl, 4), "excess": round(any_here - any_ctrl, 4)}
        # Per-field breakdown for passed_flaw
        if group == "passed_flaw":
            s["by_field"] = {}
            for name in EVAL_FIELDS:
                fsub = [r for r in sub if r["field"] == name]
                s["by_field"][name] = {
                    "n": len(fsub),
                    **{k: round(float(np.mean([r["here"][k] is not None for r in fsub])) - float(np.mean([r[c][k] is not None for r in fsub for c in ("shift_plus", "shift_minus")])), 4) for k in keys[:3]},
                }
        summary[group] = s

    out = {"summary": summary, "elapsed_seconds": round(time.time() - t0, 1), "records": records}
    dest = Path(__file__).parent / "results" / "audit_round_zero_gaia.json"
    dest.write_text(json.dumps(out, indent=1))
    print("\n=== GAIA DEEP PROPER-MOTION PHYSICAL AUDIT SUMMARY ===")
    print(json.dumps(summary, indent=2), flush=True)

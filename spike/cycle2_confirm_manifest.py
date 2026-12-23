"""Build and freeze the single-use Cycle 2 sealed confirmation manifest for 301 (Tartu) and 401 (Tautenburg).

Uses ONLY Stage 0A metadata already cached in spike/data/phase1/cycle2/meta/ (zero source/scan fetches):
  - 301 (Tartu Old Observatory): 12 footprint-disjoint fields x 4 physical plates (5 native same-archive
    Tartu fields + 7 sky-disjoint Tartu fields supplemented with non-overlapping 101/208 sky-repeat refs).
  - 401 (Tautenburg 2m Schmidt): 12 footprint-disjoint native 5-strip fields x 4 physical plates
    (+ 16 candidate independent physical reference plates per field, strictly disjoint by physical plate_id).
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from scipy.spatial import cKDTree

from cycle2_cross_archive_io import INPUTS, META_DIR, chord, safe_float, unit_vecs
from cycle2_track1_manifest import _load_retired_coords, _parse_archive_plates

N_FIELDS = 12
N_IMG = 4
N_REF = 16


def _parse_401_physical_plates() -> list[dict]:
    """Group all solved 401 strips strictly by physical plate_id."""
    raw = json.loads((META_DIR / "arch_401_raw.json").read_text())
    p_ok = {}
    for r in raw["plate"]:
        pid = int(r[0])
        m = r[2].strip()
        pr, gr = r[3].strip().lower(), r[4].strip().lower()
        ne = safe_float(r[5])
        if pr in ("", "none", "0") and gr in ("", "none", "0") and m in ("", "1") and (ne is None or ne <= 1):
            p_ok[pid] = True

    exp_cnt = Counter()
    exp_map = {}
    for r in raw["exposure"]:
        pid = int(r[0])
        exp_cnt[pid] += 1
        exp_map[pid] = {"exptime": safe_float(r[2]), "year_mid": safe_float(r[4]) or 1970.0}

    cal_map = {(int(r[0]), int(r[1])): safe_float(r[4]) for r in raw["phot_calib"]}
    scan_wh = {
        int(r[0]): (int(round(safe_float(r[2]))), int(round(safe_float(r[3]))))
        for r in raw["scan"]
        if safe_float(r[2]) and safe_float(r[3])
    }

    by_plate = defaultdict(list)
    for r in raw["solution"]:
        pid, proc, sid = int(r[0]), int(r[1]), int(r[2])
        if pid not in p_ok or exp_cnt[pid] != 1 or sid not in scan_wh:
            continue
        ra, dec = safe_float(r[4]), safe_float(r[5])
        f1, f2 = safe_float(r[6]), safe_float(r[7])
        sc, dens, sig = safe_float(r[8]), safe_float(r[9]), safe_float(r[10])
        if None in (ra, dec, f1, f2, sc, dens):
            continue
        by_plate[pid].append({
            "scan_id": sid, "process_id": proc, "ra": ra, "dec": dec,
            "fov1": f1, "fov2": f2, "width": scan_wh[sid][0], "height": scan_wh[sid][1],
            "pixel_scale": sc, "density": dens, "sigma": sig if sig is not None else 9.9,
            "faint_limit": cal_map.get((pid, proc)),
        })

    plates = []
    for pid, rows in by_plate.items():
        best_s = {}
        for x in rows:
            if x["scan_id"] not in best_s or x["process_id"] > best_s[x["scan_id"]]["process_id"]:
                best_s[x["scan_id"]] = x
        strips = [x for x in best_s.values() if x["faint_limit"] is not None]
        if not strips:
            continue
        strips.sort(key=lambda x: x["scan_id"])
        uv = unit_vecs(np.array([x["ra"] for x in strips]), np.array([x["dec"] for x in strips])).mean(0)
        uv /= max(float(np.linalg.norm(uv)), 1e-9)
        plates.append({
            "plate": pid, "archive": 401, "n_strips": len(strips),
            "ra": math.degrees(math.atan2(uv[1], uv[0])) % 360.0,
            "dec": math.degrees(math.asin(float(np.clip(uv[2], -1.0, 1.0)))),
            "pixel_scale": float(np.median([x["pixel_scale"] for x in strips])),
            "density": float(np.median([x["density"] for x in strips])),
            "sigma": float(np.median([x["sigma"] for x in strips])),
            "faint_limit": float(np.median([x["faint_limit"] for x in strips])),
            "min_strip_flim": float(min(x["faint_limit"] for x in strips)),
            "year_mid": exp_map[pid]["year_mid"],
            "exptime": exp_map[pid]["exptime"],
            "strips": strips,
        })
    return plates


def _build_301_fields(c_ret: SkyCoord, used_train_imgs: set[int]) -> list[dict]:
    plist = _parse_archive_plates(301)
    c_p = SkyCoord(ra=[p["ra"] for p in plist] * u.deg, dec=[p["dec"] for p in plist] * u.deg)
    _, sep_r, _ = c_p.match_to_catalog_sky(c_ret)
    plist = [p for p, s in zip(plist, sep_r.deg) if s >= 6.0]

    supp = [
        p for a in (101, 208) for p in _parse_archive_plates(a)
        if p["plate"] not in used_train_imgs and p["faint_limit"] >= 14.5 and p["sigma"] <= 6.0
    ]
    supp_tree = cKDTree(unit_vecs(np.array([p["ra"] for p in supp]), np.array([p["dec"] for p in supp])))

    vecs = unit_vecs(np.array([p["ra"] for p in plist]), np.array([p["dec"] for p in plist]))
    tree = cKDTree(vecs)
    sig_cut = float(np.percentile([p["sigma"] for p in plist], 85))
    flim_cut = float(np.percentile([p["faint_limit"] for p in plist], 20))

    chosen = []
    used_imgs: set[int] = set()

    # Pass 1: All native same-archive Tartu fields (>= 16 overlapping 301 plates within 2.5 deg)
    nbs_nat = tree.query_ball_point(vecs, chord(2.5 * 3600.0))
    nat_order = sorted([i for i, x in enumerate(nbs_nat) if len(x) >= 16], key=lambda i: -len(nbs_nat[i]))
    for idx in nat_order:
        ci = SkyCoord(ra=plist[idx]["ra"] * u.deg, dec=plist[idx]["dec"] * u.deg)
        if any(ci.separation(SkyCoord(ra=f["ra"] * u.deg, dec=f["dec"] * u.deg)).deg < 6.0 for f in chosen):
            continue
        members = [plist[j] for j in nbs_nat[idx]]
        good = [m for m in members if m["plate"] not in used_imgs and m["sigma"] <= sig_cut and m["faint_limit"] >= flim_cut]
        if len(good) < N_IMG:
            continue
        imgs = sorted(good, key=lambda m: (m["sigma"], -m["faint_limit"]))[:N_IMG]
        img_ids = {m["plate"] for m in imgs}
        used_imgs |= img_ids
        refs = sorted([m for m in members if m["plate"] not in img_ids and m["plate"] not in used_imgs], key=lambda m: (-m["faint_limit"], m["sigma"]))[:N_REF]
        chosen.append({
            "field_id": f"c301_f{len(chosen):02d}_native",
            "archive": 301, "native_refs": True,
            "ra": round(plist[idx]["ra"], 4), "dec": round(plist[idx]["dec"], 4),
            "med_density": round(float(np.median([m["density"] for m in members])), 1),
            "med_faint_limit": round(float(np.median([m["faint_limit"] for m in members])), 2),
            "images": imgs, "refs": refs,
        })

    # Pass 2: Additional sky-disjoint Tartu fields (sep >= 7 deg) with >= 4 Tartu plates + >= 14 northern 101/208 sky refs
    nbs_wide = tree.query_ball_point(vecs, chord(4.0 * 3600.0))
    extra_cands = []
    for idx, nbs in enumerate(nbs_wide):
        members = [plist[j] for j in nbs]
        good = [m for m in members if m["plate"] not in used_imgs and m["sigma"] <= sig_cut and m["faint_limit"] >= flim_cut]
        if len(good) < N_IMG:
            continue
        sn = supp_tree.query_ball_point(vecs[idx], chord(3.5 * 3600.0))
        if len(sn) < 14:
            continue
        extra_cands.append((idx, members, good, [supp[j] for j in sn]))
    extra_cands.sort(key=lambda t: (-len(t[1]), -len(t[3])))

    for idx, members, good, ext in extra_cands:
        if len(chosen) >= N_FIELDS:
            break
        ci = SkyCoord(ra=plist[idx]["ra"] * u.deg, dec=plist[idx]["dec"] * u.deg)
        if any(ci.separation(SkyCoord(ra=f["ra"] * u.deg, dec=f["dec"] * u.deg)).deg < 7.0 for f in chosen):
            continue
        avail = [m for m in good if m["plate"] not in used_imgs]
        if len(avail) < N_IMG:
            continue
        imgs = sorted(avail, key=lambda m: (m["sigma"], -m["faint_limit"]))[:N_IMG]
        img_ids = {m["plate"] for m in imgs}
        used_imgs |= img_ids
        same_r = sorted([m for m in members if m["plate"] not in img_ids and m["plate"] not in used_imgs], key=lambda m: (-m["faint_limit"], m["sigma"]))
        ext_r = sorted(ext, key=lambda m: (0 if m["archive"] == 101 else 1, -m["faint_limit"], m["sigma"]))
        refs = (same_r + ext_r)[:N_REF]
        chosen.append({
            "field_id": f"c301_f{len(chosen):02d}_xref",
            "archive": 301, "native_refs": False,
            "ra": round(plist[idx]["ra"], 4), "dec": round(plist[idx]["dec"], 4),
            "med_density": round(float(np.median([m["density"] for m in members])), 1),
            "med_faint_limit": round(float(np.median([m["faint_limit"] for m in members])), 2),
            "images": imgs, "refs": refs,
        })
    return chosen


def _build_401_fields(c_ret: SkyCoord) -> list[dict]:
    plist = _parse_401_physical_plates()
    c_p = SkyCoord(ra=[p["ra"] for p in plist] * u.deg, dec=[p["dec"] for p in plist] * u.deg)
    _, sep_r, _ = c_p.match_to_catalog_sky(c_ret)
    plist = [p for p, s in zip(plist, sep_r.deg) if s >= 4.0]

    vecs = unit_vecs(np.array([p["ra"] for p in plist]), np.array([p["dec"] for p in plist]))
    tree = cKDTree(vecs)
    nbs_all = tree.query_ball_point(vecs, chord(0.9 * 3600.0))
    sig_cut = float(np.percentile([p["sigma"] for p in plist], 85))
    flim_cut = float(np.percentile([p["faint_limit"] for p in plist], 30))

    cands = []
    for idx, nbs in enumerate(nbs_all):
        members = [plist[j] for j in nbs]
        if len(members) < N_IMG + 12:
            continue
        # Prefer complete 5-strip target plates with good astrometry & depth
        good5 = [m for m in members if m["n_strips"] == 5 and m["sigma"] <= sig_cut and m["faint_limit"] >= flim_cut and m["min_strip_flim"] >= 14.5]
        if len(good5) < N_IMG:
            continue
        # Ensure at least 12 independent refs (4+ strips preferred)
        ref_pool = [m for m in members if m["n_strips"] >= 4]
        if len(ref_pool) < N_IMG + 12:
            continue
        cands.append({
            "ra": plist[idx]["ra"], "dec": plist[idx]["dec"],
            "n_total": len(members),
            "med_density": float(np.median([m["density"] for m in members])),
            "med_faint_limit": float(np.median([m["faint_limit"] for m in members])),
            "members": members, "good5": good5,
        })

    cands.sort(key=lambda c: c["med_density"])
    chosen = []
    used_imgs: set[int] = set()
    for band_i in range(N_FIELDS):
        lo = int(len(cands) * band_i / N_FIELDS)
        hi = max(lo + 1, int(len(cands) * (band_i + 1) / N_FIELDS))
        band = sorted(cands[lo:hi], key=lambda x: (-x["med_faint_limit"], -min(x["n_total"], 40)))
        picked = None
        for pool in (band, cands):
            for cand in pool:
                cc = SkyCoord(ra=cand["ra"] * u.deg, dec=cand["dec"] * u.deg)
                if any(cc.separation(SkyCoord(ra=f["ra"] * u.deg, dec=f["dec"] * u.deg)).deg < 3.8 for f in chosen):
                    continue
                avail = [m for m in cand["good5"] if m["plate"] not in used_imgs]
                if len(avail) >= N_IMG:
                    picked = (cand, avail)
                    break
            if picked is not None:
                break
        if picked is None:
            break
        cand, avail = picked
        imgs = sorted(avail, key=lambda m: (-m["faint_limit"], m["sigma"]))[:N_IMG]
        img_ids = {m["plate"] for m in imgs}
        used_imgs |= img_ids
        refs = sorted(
            [m for m in cand["members"] if m["plate"] not in img_ids and m["plate"] not in used_imgs],
            key=lambda m: (-m["n_strips"], -m["faint_limit"], m["sigma"]),
        )[:N_REF]
        chosen.append({
            "field_id": f"c401_f{len(chosen):02d}",
            "archive": 401, "native_refs": True,
            "ra": round(cand["ra"], 4), "dec": round(cand["dec"], 4),
            "med_density": round(cand["med_density"], 1),
            "med_faint_limit": round(cand["med_faint_limit"], 2),
            "images": imgs, "refs": refs,
        })
    return chosen


def build_confirm_manifest(force: bool = False) -> dict:
    out_path = INPUTS / "cycle2_confirm_301_401_manifest.json"
    if out_path.exists() and not force:
        return json.loads(out_path.read_text())

    c_ret = _load_retired_coords()
    m_t1 = json.loads((INPUTS / "cycle2_track1_manifest.json").read_text())
    used_train_imgs = {p["plate"] for aid in ("208", "101") for f in m_t1["archives"][aid]["fields"] for p in f["images"]}

    f301 = _build_301_fields(c_ret, used_train_imgs)
    f401 = _build_401_fields(c_ret)

    out = {
        "created": "2026-12-23",
        "frozen_model": "spike/data/phase1/cycle2/t1_phase1/models/t2_multi.joblib",
        "frozen_model_sha256": "7c226b29c149957aaca59959a8e77c139cd975c42a66c941a13e6f36419993c1",
        "frozen_params": {"tau_global": 0.1959, "mu_global": 5.1125, "slope": 0.50, "n0": 100.0},
        "archives": {
            "301": {"name": "Tartu Old Observatory", "n_fields": len(f301), "fields": f301},
            "401": {"name": "Tautenburg 2m Schmidt", "n_fields": len(f401), "fields": f401},
        },
    }
    out_path.write_text(json.dumps(out, indent=1) + "\n")
    for aid, info in out["archives"].items():
        fl = info["fields"]
        nat = sum(1 for x in fl if x["native_refs"])
        print(
            f"Archive {aid} ({info['name']}): {len(fl)} fields ({nat} native), "
            f"{sum(len(x['images']) for x in fl)} physical target plates, "
            f"dens={min(x['med_density'] for x in fl):.0f}..{max(x['med_density'] for x in fl):.0f}/deg^2, "
            f"flim={min(x['med_faint_limit'] for x in fl):.1f}..{max(x['med_faint_limit'] for x in fl):.1f}",
            flush=True,
        )
    print(f"Saved -> {out_path}")
    return out


if __name__ == "__main__":
    build_confirm_manifest(force=True)

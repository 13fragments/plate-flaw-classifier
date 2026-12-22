"""Build and freeze the Cycle 2 Track 1 Phase 1 cross-archive catalog manifest.

Selects:
  - Training archives: 208 (Bamberg North) and 101 (Hamburg Lippert), 8 footprint-disjoint fields x 4 plates
  - Development transfer archives: 106 (Hamburg AG) and 102 (Hamburg Grosser Schmidt), 8 fields x 4 plates
  - Existing Bamberg South (203/204/205): up to 3 plates/field across all 22 training fields + all 90 dev_expanded plates
  - Strictly excludes retired sets (test_*, sealed_confirm_a_bamberg, confirm_c_hamburg_fields)
  - Never touches sealed confirmation archives 301 (Tartu) and 401 (Tautenburg)
"""

from __future__ import annotations

import glob
import json
import math
from collections import Counter
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from scipy.spatial import cKDTree

from build_phase1_data import OUT_ROOT
from cycle2_cross_archive_io import INPUTS, META_DIR, ROOT, chord, safe_float, unit_vecs

TRACK1_ARCHIVES = [
    (208, "Bamberg North", "train", False),
    (101, "Hamburg Lippert", "train", False),
    (106, "Hamburg AG", "dev_transfer", False),
    (102, "Hamburg Grosser Schmidt", "dev_transfer", True),
]
N_FIELDS_PER_ARCHIVE = 8
N_IMG_PER_FIELD = 4
N_REF_PER_FIELD = 16  # fetch up to 12 usable (10 primary + 2 audit)


def _load_retired_coords() -> SkyCoord:
    retired = []
    hb_c = json.loads((INPUTS / "confirm_c_hamburg_fields.json").read_text())
    for f in hb_c.get("fields", []):
        retired.append((float(f["ra"]), float(f["dec"])))
    legacy = json.loads((ROOT / "spike" / "data" / "fields.json").read_text())
    for k, v in legacy.items():
        if k.startswith("test_"):
            retired.append((float(v["center"][0]) * 15.0, float(v["center"][1])))
    parts = json.loads((INPUTS / "round0_partitions.json").read_text())
    for f in parts.get("sealed_confirm_a_bamberg", []):
        if isinstance(f, dict) and "center" in f:
            retired.append((float(f["center"][0]) * 15.0, float(f["center"][1])))
    return SkyCoord(ra=[x[0] for x in retired] * u.deg, dec=[x[1] for x in retired] * u.deg)


def _parse_archive_plates(aid: int) -> list[dict]:
    raw = json.loads((META_DIR / f"arch_{aid}_raw.json").read_text())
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
        exp_map[pid] = {"exptime": safe_float(r[2]), "year_mid": safe_float(r[4]) or 1950.0}

    cal_map = {(int(r[0]), int(r[1])): safe_float(r[4]) for r in raw["phot_calib"]}
    scan_wh = {}
    for r in raw["scan"]:
        sid = int(r[0])
        w = safe_float(r[2])
        h = safe_float(r[3])
        if w and h:
            scan_wh[sid] = (int(round(w)), int(round(h)))

    best_sol = {}
    for r in raw["solution"]:
        pid, proc, sid = int(r[0]), int(r[1]), int(r[2])
        if pid not in p_ok or exp_cnt[pid] != 1:
            continue
        ra, dec = safe_float(r[4]), safe_float(r[5])
        f1, f2 = safe_float(r[6]), safe_float(r[7])
        sc, dens, sig = safe_float(r[8]), safe_float(r[9]), safe_float(r[10])
        if None in (ra, dec, f1, f2, sc, dens) or f1 < 1.0 or f2 < 1.0:
            continue
        wh = scan_wh.get(sid)
        if wh is None:
            continue
        if pid not in best_sol or proc > best_sol[pid]["process_id"]:
            best_sol[pid] = {
                "plate": pid, "archive": aid, "process_id": proc, "scan_id": sid,
                "ra": ra, "dec": dec, "fov1": f1, "fov2": f2,
                "width": wh[0], "height": wh[1],
                "pixel_scale": sc, "density": dens, "sigma": sig if sig is not None else 9.9,
                "year_mid": exp_map[pid]["year_mid"], "exptime": exp_map[pid]["exptime"],
                "faint_limit": cal_map.get((pid, proc)),
            }
    return [p for p in best_sol.values() if p["faint_limit"] is not None]


def _select_bamberg_plates() -> dict:
    """Select Bamberg South plates from existing labeled Phase 1 .npz fields."""
    out = {"train": [], "dev_expanded": []}
    for split, max_per_field, target_key in [
        ("legacy_train", 3, "train"),
        ("round1_train_add", 3, "train"),
        ("dev_expanded", 99, "dev_expanded"),
    ]:
        for path in sorted(glob.glob(str(OUT_ROOT / "fields" / split / "*.npz"))):
            z = np.load(path, allow_pickle=False)
            pids = [int(p) for p in z["plate_ids"]]
            stns = [int(s) for s in z["stations"]] if "stations" in z.files else [203] * len(pids)
            whs = z["plate_wh"].tolist() if "plate_wh" in z.files else [[10000, 10000]] * len(pids)
            pidx = z["plate_idx"]
            lbl = z["label"]
            # Prefer plates with most labeled flaws for training subset, keep ALL for dev_expanded
            order = sorted(
                range(len(pids)),
                key=lambda i: -int(((pidx == i) & (lbl == 0)).sum()),
            )[:max_per_field]
            chosen = [
                {"plate": pids[i], "station": stns[i], "width": int(whs[i][0]), "height": int(whs[i][1])}
                for i in sorted(order)
            ]
            out[target_key].append({
                "field_id": Path(path).stem,
                "split": split,
                "npz_path": path,
                "plates": chosen,
            })
    return out


def build_track1_manifest(force: bool = False) -> dict:
    out_path = INPUTS / "cycle2_track1_manifest.json"
    if out_path.exists() and not force:
        return json.loads(out_path.read_text())

    c_ret = _load_retired_coords()
    arch_plates = {aid: _parse_archive_plates(aid) for aid, _, _, _ in TRACK1_ARCHIVES}

    # Supplementary wider-FOV deeper northern pool for tiled 106 (excluding any 101/208 training image plates later)
    supp_pool = [
        p for a in (101, 208) for p in arch_plates[a]
        if p["faint_limit"] >= 13.5 and p["sigma"] <= 8.0
    ]
    supp_tree = cKDTree(unit_vecs(np.array([p["ra"] for p in supp_pool]), np.array([p["dec"] for p in supp_pool])))

    manifest = {
        "created": "2026-12-22",
        "sealed_untouched": [301, 401],
        "excluded_coma": [103],
        "bamberg_south": _select_bamberg_plates(),
        "archives": {},
    }

    used_img_ids: set[int] = set()
    used_train_centers: list[tuple[float, float]] = []

    # Select training archives (208, 101) BEFORE dev_transfer (106, 102) so 106's supp refs exclude all training image plates
    for aid, name, role, prefer_deep in TRACK1_ARCHIVES:
        plist = list(arch_plates[aid])
        med_fov = float(np.median([min(p["fov1"], p["fov2"]) for p in plist]))
        med_scale = float(np.median([p["pixel_scale"] for p in plist]))
        plist = [p for p in plist if 0.5 * med_scale <= p["pixel_scale"] <= 1.8 * med_scale]

        c_p = SkyCoord(ra=[p["ra"] for p in plist] * u.deg, dec=[p["dec"] for p in plist] * u.deg)
        _, sep_ret, _ = c_p.match_to_catalog_sky(c_ret)
        min_ret_sep = 6.0 if med_fov < 6.0 else 10.0
        plist = [p for p, s in zip(plist, sep_ret.deg) if s >= min_ret_sep]

        r_clust = min(max(0.28 * med_fov, 0.7), 4.0)
        vecs = unit_vecs(np.array([p["ra"] for p in plist]), np.array([p["dec"] for p in plist]))
        tree = cKDTree(vecs)
        nb_lists = tree.query_ball_point(vecs, chord(r_clust * 3600.0))

        faint_vals = [p["faint_limit"] for p in plist]
        deep_cut = float(np.percentile(faint_vals, 50)) if prefer_deep else float(np.percentile(faint_vals, 20))
        sig_cut = float(np.percentile([p["sigma"] for p in plist], 85))

        candidates = []
        used_cross = False
        for allow_cross in (False, True):
            cur_nb = nb_lists if not allow_cross else tree.query_ball_point(vecs, chord(max(r_clust, 0.65 * med_fov) * 3600.0))
            for idx, nbs in enumerate(cur_nb):
                members = [plist[j] for j in nbs]
                if not allow_cross and len(members) < (N_IMG_PER_FIELD + 12):
                    continue
                if allow_cross and len(members) < N_IMG_PER_FIELD:
                    continue
                good_img = [m for m in members if m["sigma"] <= sig_cut and m["faint_limit"] >= deep_cut]
                if len(good_img) < N_IMG_PER_FIELD:
                    continue
                if allow_cross:
                    # For tiled 106 blocks (radius ~4.3 deg), prefer wide 33-deg 208 refs + 9-deg 101 refs covering the block
                    c_i = SkyCoord(ra=plist[idx]["ra"] * u.deg, dec=plist[idx]["dec"] * u.deg)
                    snbs = [
                        j for j in supp_tree.query_ball_point(vecs[idx], chord(9.0 * 3600.0))
                        if supp_pool[j]["archive"] == 208
                        or c_i.separation(SkyCoord(ra=supp_pool[j]["ra"] * u.deg, dec=supp_pool[j]["dec"] * u.deg)).deg <= 3.5
                    ]
                    ext_refs = [supp_pool[j] for j in snbs if supp_pool[j]["plate"] not in used_img_ids]
                    if len(ext_refs) < 16:
                        continue
                else:
                    ext_refs = []
                med_dens = float(np.median([m["density"] for m in members]))
                med_flim = float(np.median([m["faint_limit"] for m in members]))
                candidates.append({
                    "ra": plist[idx]["ra"], "dec": plist[idx]["dec"],
                    "n_total": len(members) + len(ext_refs),
                    "med_density": med_dens, "med_faint_limit": med_flim,
                    "members": members, "good_img": good_img, "ext_refs": ext_refs, "cross_ref": allow_cross,
                })
            if len(candidates) >= N_FIELDS_PER_ARCHIVE:
                used_cross = allow_cross
                break

        # Greedily select N_FIELDS_PER_ARCHIVE footprint-disjoint fields spanning density strata
        candidates.sort(key=lambda c: c["med_density"])
        min_sep = max(1.6 * med_fov, 6.0) if aid != 208 else 22.0
        chosen = []
        used_local_imgs: set[int] = set()

        # Divide sorted density spectrum into N_FIELDS_PER_ARCHIVE quantile bands
        for band_i in range(N_FIELDS_PER_ARCHIVE):
            lo = int(len(candidates) * band_i / N_FIELDS_PER_ARCHIVE)
            hi = max(lo + 1, int(len(candidates) * (band_i + 1) / N_FIELDS_PER_ARCHIVE))
            band = candidates[lo:hi]
            # Sort within band by depth (for deep archives) & plate count
            band.sort(key=lambda x: (-(x["med_faint_limit"] if prefer_deep else 0.0), -min(x["n_total"], 30)))
            picked = None
            for sep_scale in (1.0, 0.75, 0.5):
                req_sep = min_sep * sep_scale
                for cand in band:
                    cc = SkyCoord(ra=cand["ra"] * u.deg, dec=cand["dec"] * u.deg)
                    if any(cc.separation(SkyCoord(ra=p["ra"] * u.deg, dec=p["dec"] * u.deg)).deg < req_sep for p in chosen):
                        continue
                    avail_imgs = [m for m in cand["good_img"] if m["plate"] not in used_local_imgs and m["plate"] not in used_img_ids]
                    if len(avail_imgs) < N_IMG_PER_FIELD:
                        continue
                    picked = (cand, avail_imgs)
                    break
                if picked is not None:
                    break
            if picked is None:
                # Fall back to any remaining disjoint candidate across the full list
                for sep_scale in (1.0, 0.65, 0.4):
                    req_sep = min_sep * sep_scale
                    for cand in candidates:
                        cc = SkyCoord(ra=cand["ra"] * u.deg, dec=cand["dec"] * u.deg)
                        if any(cc.separation(SkyCoord(ra=p["ra"] * u.deg, dec=p["dec"] * u.deg)).deg < req_sep for p in chosen):
                            continue
                        avail_imgs = [m for m in cand["good_img"] if m["plate"] not in used_local_imgs and m["plate"] not in used_img_ids]
                        if len(avail_imgs) >= N_IMG_PER_FIELD:
                            picked = (cand, avail_imgs)
                            break
                    if picked is not None:
                        break
            if picked is None:
                break
            cand, avail_imgs = picked
            imgs = sorted(avail_imgs, key=lambda m: (-(m["faint_limit"] if prefer_deep else 0.0), m["sigma"]))[:N_IMG_PER_FIELD]
            img_ids = {m["plate"] for m in imgs}
            used_local_imgs |= img_ids
            used_img_ids |= img_ids
            same_refs = [m for m in cand["members"] if m["plate"] not in img_ids and m["plate"] not in used_img_ids]
            ext_refs = [m for m in cand["ext_refs"] if m["plate"] not in img_ids and m["plate"] not in used_img_ids]
            same_refs.sort(key=lambda m: (-m["faint_limit"], m["sigma"]))
            ext_refs.sort(key=lambda m: (0 if m["archive"] == 101 else 1, -m["faint_limit"], m["sigma"]))
            refs = (same_refs + ext_refs)[:N_REF_PER_FIELD]
            chosen.append({
                "field_id": f"t1_a{aid}_f{len(chosen):02d}",
                "archive": aid, "archive_name": name, "role": role,
                "cross_archive_refs_used": cand["cross_ref"],
                "ra": round(cand["ra"], 4), "dec": round(cand["dec"], 4),
                "fov_med_deg": round(med_fov, 2),
                "med_density": round(cand["med_density"], 1),
                "med_faint_limit": round(cand["med_faint_limit"], 2),
                "images": imgs, "refs": refs,
            })
            if role == "train":
                used_train_centers.append((cand["ra"], cand["dec"]))

        manifest["archives"][str(aid)] = {
            "name": name, "role": role, "cross_refs": used_cross,
            "n_fields": len(chosen), "fields": chosen,
        }
        dens_range = (min(f["med_density"] for f in chosen), max(f["med_density"] for f in chosen))
        flim_range = (min(f["med_faint_limit"] for f in chosen), max(f["med_faint_limit"] for f in chosen))
        print(
            f"Archive {aid} ({name}, {role}): {len(chosen)} fields, "
            f"{sum(len(f['images']) for f in chosen)} img plates, "
            f"dens={dens_range[0]:.0f}..{dens_range[1]:.0f}/deg^2, flim={flim_range[0]:.1f}..{flim_range[1]:.1f}",
            flush=True,
        )

    b_tr = sum(len(f["plates"]) for f in manifest["bamberg_south"]["train"])
    b_dv = sum(len(f["plates"]) for f in manifest["bamberg_south"]["dev_expanded"])
    print(f"Bamberg South: {len(manifest['bamberg_south']['train'])} train fields ({b_tr} plates), {len(manifest['bamberg_south']['dev_expanded'])} dev_expanded fields ({b_dv} plates)")
    out_path.write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"Saved -> {out_path}")
    return manifest


if __name__ == "__main__":
    build_track1_manifest(force=True)

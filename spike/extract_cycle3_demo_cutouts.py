"""Extract WCS-aligned multi-epoch historical glass-plate cutouts for the Blink Comparator Space and blog.

Streams ONE APPLAUSE DR4 FITS scan at a time to reusable /mnt/data scratch file (immediately cleared),
reprojects each epoch onto an identical North-up, East-left tangent-plane sky grid (240x240 px) so
background stars stay sub-pixel locked while blinking, saves 8-bit PNGs + full catalog/model overlay
JSON in space/data/. Strictly uses authorized development archives (102, 106, Bamberg dev_expanded).
"""
from __future__ import annotations

import gc
import json
import math
import re
import time
import urllib.request
from pathlib import Path

import numpy as np
import onnxruntime as ort
from astropy.io import fits
from astropy.wcs import WCS
from PIL import Image
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from build_cycle2_track1_data import T1_DIR
from cycle2_cross_archive_io import GAIA_DIR, chord, propagate_gaia, tap_query_ok, unit_vecs
from features_t2 import compute_t2_features

ROOT = Path(__file__).resolve().parent.parent
SPACE_DATA = ROOT / "space" / "data"
CUTOUT_DIR = SPACE_DATA / "cutouts"
SCAN_META_PATH = ROOT / "spike" / "data" / "phase1" / "cycle2" / "demo_scan_meta.json"
VSX_CACHE = T1_DIR / "cycle3_vsx_cache.json"

TAU_GLOBAL, MU_GLOBAL, ADAPT_SLOPE, ADAPT_N0 = 0.1959, 5.1125, 0.50, 100.0
OUT_SIZE = 240  # 240x240 px sky-aligned cutout


def compute_tau_rs(scores: np.ndarray, anchors: np.ndarray, mag_rank: np.ndarray) -> float:
    br = anchors & (mag_rank <= 0.40)
    sa = scores[br] if br.sum() >= 25 else scores[anchors]
    if len(sa) < 15:
        mu_p = MU_GLOBAL
    else:
        w = len(sa) / (len(sa) + ADAPT_N0)
        mu_p = w * float(np.quantile(sa, 0.75)) + (1.0 - w) * MU_GLOBAL
    return float(TAU_GLOBAL + ADAPT_SLOPE * (mu_p - MU_GLOBAL))


def make_tan_wcs(ra_c: float, dec_c: float, scale_as: float, size: int = OUT_SIZE) -> WCS:
    """Create a clean North-up, East-left tangent-plane WCS centered on (ra_c, dec_c)."""
    w = WCS(naxis=2)
    w.wcs.crpix = [(size + 1) / 2.0, (size + 1) / 2.0]
    w.wcs.crval = [ra_c, dec_c]
    w.wcs.cdelt = [-scale_as / 3600.0, scale_as / 3600.0]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return w


def _http_range(url: str, start: int, end: int) -> bytes:
    """Fetch exact inclusive byte range [start, end] with polite retries."""
    for attempt in range(4):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "plate-flaw-classifier/cycle3-cutouts", "Range": f"bytes={start}-{end}"},
            )
            with urllib.request.urlopen(req, timeout=90) as resp:
                if resp.status not in (200, 206):
                    raise OSError(f"HTTP {resp.status}")
                return resp.read()
        except OSError:
            time.sleep(4 * (attempt + 1))
    raise RuntimeError(f"HTTP Range failed: {url} [{start}-{end}]")


def fetch_fits_layout(url: str) -> dict:
    """Read primary FITS header via 57.6 KB Range GET and return geometry/dtype/offset."""
    hdr_bytes = _http_range(url, 0, 57599)
    header = hdr_bytes.decode("ascii", "replace")
    end = next(i for i in range(0, len(header), 80) if header[i:i + 80].strip() == "END")
    cards = "\n".join(header[i:i + 80] for i in range(0, end, 80))
    bitpix = int(re.search(r"^BITPIX\s*=\s*(-?\d+)", cards, re.M)[1])
    w = int(re.search(r"^NAXIS1\s*=\s*(\d+)", cards, re.M)[1])
    h = int(re.search(r"^NAXIS2\s*=\s*(\d+)", cards, re.M)[1])
    bz_m = re.search(r"^BZERO\s*=\s*([0-9.+\-Ee]+)", cards, re.M)
    bzero = float(bz_m[1]) if bz_m else 0.0
    offset = ((end // 2880) + 1) * 2880
    dtype_map = {8: np.dtype("u1"), 16: np.dtype(">i2"), 32: np.dtype(">i4"), -32: np.dtype(">f4")}
    return {"url": url, "H": h, "W": w, "bzero": bzero, "offset": offset, "dtype": dtype_map[bitpix], "bps": abs(bitpix) // 8}


def reproject_cutout(
    layout: dict, plate_wcs: WCS,
    ra_c: float, dec_c: float, scale_as: float, star_xy: tuple[np.ndarray, np.ndarray],
) -> tuple[np.ndarray, WCS]:
    """Reproject a 240x240 sky grid via HTTP Range row-strip GET onto North-up/East-left uint8 image."""
    H, W, bzero = layout["H"], layout["W"], layout["bzero"]
    out_wcs = make_tan_wcs(ra_c, dec_c, scale_as, OUT_SIZE)
    gy, gx = np.mgrid[0:OUT_SIZE, 0:OUT_SIZE]
    sky_ra, sky_dec = out_wcs.all_pix2world(gx + 1.0, (OUT_SIZE - 1 - gy) + 1.0, 1)
    px, py = plate_wcs.all_world2pix(sky_ra, sky_dec, 1)
    x0, y0 = px - 1.0, py - 1.0

    xmin = max(0, int(math.floor(float(np.nanmin(x0)))) - 4)
    xmax = min(W, int(math.ceil(float(np.nanmax(x0)))) + 5)
    ymin = max(0, int(math.floor(float(np.nanmin(y0)))) - 4)
    ymax = min(H, int(math.ceil(float(np.nanmax(y0)))) + 5)
    if xmax <= xmin + 4 or ymax <= ymin + 4:
        raise RuntimeError(f"Cutout outside scan bounds: x=[{xmin},{xmax}] y=[{ymin},{ymax}]")

    row_bytes = W * layout["bps"]
    b_start = layout["offset"] + ymin * row_bytes
    b_end = layout["offset"] + ymax * row_bytes - 1
    raw = _http_range(layout["url"], b_start, b_end)
    strip = np.frombuffer(raw, dtype=layout["dtype"]).reshape(ymax - ymin, W)
    sub = strip[:, xmin:xmax].astype(np.float32)
    if bzero:
        sub = sub + float(bzero)

    med = float(np.median(sub))
    raw_mad = 1.4826 * float(np.median(np.abs(sub - med)))
    # Clipped flat-background scans (e.g. Hamburg AG 106, med=65535, mad=0.0) fall back to std
    mad = raw_mad if raw_mad > 1.5 else max(float(np.std(sub)), 50.0)
    sx, sy = star_xy
    in_sub = (sx >= xmin + 2) & (sx < xmax - 2) & (sy >= ymin + 2) & (sy < ymax - 2)
    if in_sub.sum() >= 3:
        vals = sub[np.round(sy[in_sub]).astype(int) - ymin, np.round(sx[in_sub]).astype(int) - xmin]
        neg_plate = float(np.median(vals)) < med
    else:
        neg_plate = True

    sampled = map_coordinates(sub, [y0 - ymin, x0 - xmin], order=1, mode="nearest")
    z = ((med - sampled) / mad) if neg_plate else ((sampled - med) / mad)
    stretched = np.arcsinh(z / 3.0)
    lo, hi = math.asinh(-2.0 / 3.0), math.asinh(22.0 / 3.0)
    u8 = np.clip((stretched - lo) / (hi - lo) * 255.0, 0.0, 255.0).astype(np.uint8)
    return u8, out_wcs


def world_to_png_xy(out_wcs: WCS, ra: np.ndarray, dec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    px, py = out_wcs.all_world2pix(ra, dec, 1)
    return px - 1.0, (OUT_SIZE - 1.0) - (py - 1.0)


def load_plate_det(pid: int, sid: int, aid: int) -> dict | None:
    if aid in (203, 204, 205):
        files = sorted((T1_DIR / "det_t2").glob(f"p{pid}_*.npz"))
        p = files[0] if files else None
    else:
        p = T1_DIR / "det_t2" / f"p{pid}_s{sid}.npz"
        if not p.exists():
            p = None
    if p is None:
        return None
    z = np.load(p, allow_pickle=False)
    det = {k: z[k] for k in z.files}
    z.close()
    return det


def select_flaw_examples(sess: ort.InferenceSession) -> dict[str, dict]:
    """Pick 1 real flaw that fooled T2 and 1 flaw caught by T2 (missed by APPLAUSE) on p13257 vs p13244/p12985/p13733."""
    p_main = T1_DIR / "det_t2" / "p13257_s15970.npz"
    zd = np.load(p_main, allow_pickle=False)
    det = {k: zd[k] for k in zd.files}; zd.close()
    zg = np.load(GAIA_DIR / "t1_a102_f05_g19.5_crop.npz", allow_pickle=False)
    gaia = {k: zg[k] for k in zg.files}; zg.close()

    w_px, h_px = float(np.nanmax(det["x_source"]) + 32.0), float(np.nanmax(det["y_source"]) + 32.0)
    X_t2, anc, mr, st = compute_t2_features(det, w_px, h_px)
    sc = sess.run(["logit"], {"features": X_t2})[0].ravel()
    tau = compute_tau_rs(sc, anc, mr)
    app = np.nan_to_num(det["model_prediction"], nan=-1.0)
    here = unit_vecs(det["ra"], det["dec"])
    gra, gdec = propagate_gaia(gaia, 1972.71)
    gd = cKDTree(unit_vecs(gra, gdec)).query(here, distance_upper_bound=chord(12.0))[0]

    # Check absence on the other 3 t1_a102_f05 plates (100% isolated to p13257!)
    near_oth = np.zeros(len(here), dtype=bool)
    for opid, osid in [(13244, 15956), (12985, 15649), (13733, 16690)]:
        zo = np.load(T1_DIR / "det_t2" / f"p{opid}_s{osid}.npz", allow_pickle=False)
        otr = cKDTree(unit_vecs(zo["ra"], zo["dec"]))
        zo.close()
        near_oth |= (otr.query(here, distance_upper_bound=chord(12.0))[0] < chord(12.0))

    sf = np.nan_to_num(det["sextractor_flags"], nan=0.0).astype(int)
    mag_comp = float(np.nanpercentile(det["mag_auto"][gd < chord(3.5)], 95))
    # Clear isolated mid-bright flaw (not near plate edge, absent on all 3 other plates + Gaia)
    base = (
        (det["dist_edge"] >= 800.0) & (gd >= chord(12.0)) & (~near_oth)
        & (det["mag_auto"] <= mag_comp - 1.0) & (det["mag_auto"] >= 9.0) & (sf == 0)
    )

    # 1) Honest failure: flaw that fooled T2 (highest T2 logit among clear isolated single-plate flaws)
    cand_fp = np.flatnonzero(base & (sc >= tau + 1.5))
    fp_idx = int(cand_fp[np.argsort(-sc[cand_fp])[0]])
    # 2) Clear T2 win over APPLAUSE: flaw that APPLAUSE scored >= 0.99 while T2 firmly rejected (< -2.0)
    cand_win = np.flatnonzero(base & (app >= 0.99) & (sc <= -2.0))
    # Pick a prominent medium-bright flaw so it is unmistakably visible on the scan!
    win_idx = int(cand_win[np.argsort(det["mag_auto"][cand_win])[min(3, len(cand_win) - 1)]])

    def _pack(idx: int, cid: str, title: str) -> dict:
        return {
            "id": cid, "name": title, "ra": float(det["ra"][idx]), "dec": float(det["dec"][idx]),
            "mag_auto": round(float(det["mag_auto"][idx]), 2), "t2_logit": round(float(sc[idx]), 3),
            "tau_rs": round(tau, 3), "applause": round(float(app[idx]), 4),
            "plate": 13257, "scan_id": 15970,
        }

    return {
        "flaw_fooled_t2": _pack(fp_idx, "flaw-fooled-t2", "Plate GS05117 Pinhole Flaw (False Positive)"),
        "flaw_caught_t2": _pack(win_idx, "flaw-caught-t2", "Plate GS05117 Dust Flaw (Caught by T2)"),
    }


def main() -> None:
    t0 = time.time()
    CUTOUT_DIR.mkdir(parents=True, exist_ok=True)
    scan_meta = {int(r["scan_id"]): r for r in json.loads(SCAN_META_PATH.read_text())}
    vsx = json.loads(VSX_CACHE.read_text())
    vsx_lookup = {t["name"]: t for fld_list in vsx.values() for t in fld_list}

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(ROOT / "plate_flaw_applause_tabular_v1.onnx"), sess_options=so, providers=["CPUExecutionProvider"])

    print("Selecting concrete flaw examples on GS05117 (p13257)...", flush=True)
    flaws = select_flaw_examples(sess)
    for k, v in flaws.items():
        print(" ", k, v, flush=True)

    # Define curated cases (strictly authorized dev fields; deterministic non-zero offsets for real blink quiz!)
    cases_spec = [
        {
            "id": "rs-hyi", "name": "RS Hyi", "category": "variable", "quiz": True,
            "archive": "Bamberg Southern Sky Patrol (203/204/205)", "field": "f_01_m77",
            "ra": vsx_lookup["RS Hyi"]["ra"], "dec": vsx_lookup["RS Hyi"]["dec"],
            "vsx_type": "Mira (M)", "vsx_range": "9.3–14.6 mag", "rank_note": "#58 / 22,306 stars",
            "scale_as": 2.6, "off_px": (34, -28), "scans": [55360, 56990, 59296, 51520],
            "blink_pair": [55360, 59296],  # 1966 max vs 1969 min (4.3 mag swing!)
            "blurb": "Long-period Mira variable near the Small Magellanic Cloud. Swings 4.3 instrumental magnitudes across 1966–1969 Bamberg patrol plates and vanishes below the 1963 plate limit.",
        },
        {
            "id": "u-tuc", "name": "U Tuc", "category": "variable", "quiz": True,
            "archive": "Bamberg Southern Sky Patrol (203/204/205)", "field": "f_01_m77",
            "ra": vsx_lookup["U Tuc"]["ra"], "dec": vsx_lookup["U Tuc"]["dec"],
            "vsx_type": "Mira (M)", "vsx_range": "8.0–14.8 mag", "rank_note": "#36 / 22,306 stars",
            "scale_as": 2.6, "off_px": (-38, 22), "scans": [55360, 56990, 59296, 51520],
            "blink_pair": [55360, 51520],  # 1966 bright max vs 1963 vanished!
            "blurb": "Classic southern Mira variable jumping 4.5+ magnitudes between South Africa (1966) and Argentina (1969), completely invisible on the 1963 Perutz-Astro plate.",
        },
        {
            "id": "hd-5980", "name": "HD 5980", "category": "eruptive", "quiz": True,
            "archive": "Bamberg Southern Sky Patrol (203/204/205)", "field": "f_01_m77",
            "ra": vsx_lookup["HD 5980"]["ra"], "dec": vsx_lookup["HD 5980"]["dec"],
            "vsx_type": "LBV / Wolf-Rayet Eruptive Binary", "vsx_range": "8.8–11.9 mag", "rank_note": "#31 / 22,306 stars",
            "scale_as": 2.6, "off_px": (26, 36), "scans": [51520, 59296, 56990],
            "blink_pair": [51520, 56990],  # 1963 bright vs 1968 faint (APPLAUSE=0.00, T2 kept!)
            "blurb": "Massive luminous blue variable / Wolf-Rayet triple system in the Small Magellanic Cloud. On the 1968 New Zealand plate (1103), APPLAUSE DR4 scored it 0.000 (rejected as flaw) while T2 kept all 6/6 epochs.",
        },
        {
            "id": "kx-cas", "name": "KX Cas", "category": "variable", "quiz": True,
            "archive": "Hamburg Grosser Schmidt (102)", "field": "t1_a102_f05",
            "ra": vsx_lookup["KX Cas"]["ra"], "dec": vsx_lookup["KX Cas"]["dec"],
            "vsx_type": "Mira (M)", "vsx_range": "14.5–16.5 mag", "rank_note": "#197 / 205,272 stars (top 0.1%)",
            "scale_as": 1.05, "off_px": (-32, -30), "scans": [15649, 15956, 15970, 16690],
            "blink_pair": [15956, 15970],  # 1972-09-04 vs 1972-09-15 (and 1971 vs 1974!)
            "blurb": "Crowded Galactic-plane Mira variable in Cassiopeia. APPLAUSE DR4 scored two clean 1972 detections 0.000 (discarded), while T2 kept all 4/4 epochs and the zero-pixel ranker placed it in the top 0.1% of 205,272 field stars.",
        },
        {
            "id": "v0570-cas", "name": "V0570 Cas", "category": "eruptive", "quiz": True,
            "archive": "Hamburg Grosser Schmidt (102)", "field": "t1_a102_f05",
            "ra": vsx_lookup["V0570 Cas"]["ra"], "dec": vsx_lookup["V0570 Cas"]["dec"],
            "vsx_type": "Dwarf Nova (UGZ/IW)", "vsx_range": "14.1–15.9 mag", "rank_note": "4/4 T2 vs 3/4 APPLAUSE",
            "scale_as": 1.05, "off_px": (40, -18), "scans": [15649, 15956, 15970, 16690],
            "blink_pair": [15970, 16690],
            "blurb": "Z Camelopardalis-type cataclysmic dwarf nova captured across 1971–1974 Kodak 103a-O and IIa-O Schmidt plates. Kept 4/4 by T2 vs 3/4 by APPLAUSE (0.811 on GS05117).",
        },
        {
            "id": "v0397-cas", "name": "V0397 Cas", "category": "variable", "quiz": True,
            "archive": "Hamburg Grosser Schmidt (102)", "field": "t1_a102_f05",
            "ra": vsx_lookup["V0397 Cas"]["ra"], "dec": vsx_lookup["V0397 Cas"]["dec"],
            "vsx_type": "Mira (M)", "vsx_range": "13.0–17.0 mag", "rank_note": "4/4 T2 vs 2/4 APPLAUSE",
            "scale_as": 1.05, "off_px": (-24, 38), "scans": [15649, 15956, 15970, 16690],
            "blink_pair": [15956, 15970],
            "blurb": "Faint Cassiopeia Mira rescued twice by T2 after APPLAUSE DR4 rejected both 1971 (0.000) and 1972 (0.0003) faint epochs.",
        },
        {
            "id": "nsv-6878", "name": "NSV 6878", "category": "variable", "quiz": True,
            "archive": "Hamburg AG Astrograph (106)", "field": "t1_a106_f00",
            "ra": vsx_lookup["NSV 6878"]["ra"], "dec": vsx_lookup["NSV 6878"]["dec"],
            "vsx_type": "Suspected High-Amp Variable", "vsx_range": "8.5–13.0 mag", "rank_note": "#44 / 2,391 stars (3/3 T2 vs 1/3 APPLAUSE)",
            "scale_as": 2.2, "off_px": (30, -34), "scans": [66469, 66471, 66495],
            "blink_pair": [66469, 66495],
            "blurb": "Dust-heavy 1957 Hamburg AG plates defeated pixel CNNs (flat background clipping) and APPLAUSE (0.06 on two epochs). T2's zero-pixel adaptive threshold kept all 3/3 epochs cleanly.",
        },
        {
            "id": "flaw-caught-t2", "name": "GS05117 Dust Flaw (Not a Star)", "category": "flaw_caught", "quiz": True,
            "archive": "Hamburg Grosser Schmidt (102)", "field": "t1_a102_f05",
            "ra": flaws["flaw_caught_t2"]["ra"], "dec": flaws["flaw_caught_t2"]["dec"],
            "vsx_type": "Emulsion Dust / Artifact", "vsx_range": "Single-plate only", "rank_note": "APPLAUSE 0.99+ (fooled) vs T2 rejected",
            "scale_as": 1.05, "off_px": (-36, 26), "scans": [15970, 15956],
            "blink_pair": [15970, 15956],  # Present on 1972-09-15, absent 11 days earlier!
            "blurb": "A trick case for the blink comparator: a crisp spot appears on 1972-09-15 and vanishes 11 days earlier (1972-09-04). APPLAUSE scored it >= 0.99 as a star; T2 rejected it cleanly using dimensionless profile shape.",
        },
        {
            "id": "v1111-cep", "name": "V1111 Cep (T2 Failure: Missed Star)", "category": "failure_fn", "quiz": False,
            "archive": "Hamburg Grosser Schmidt (102)", "field": "t1_a102_f05",
            "ra": vsx_lookup["V1111 Cep"]["ra"], "dec": vsx_lookup["V1111 Cep"]["dec"],
            "vsx_type": "Eclipsing / Nova-like (EA+NL)", "vsx_range": "14.29–18.33 mag", "rank_note": "0/4 T2 (MISS) vs 4/4 APPLAUSE",
            "scale_as": 1.05, "off_px": (0, 0), "scans": [15649, 15956, 15970, 16690],
            "blink_pair": [15970, 16690],
            "blurb": "Honest Failure Gallery (False Negative): V1111 Cep accounts for 4 of T2's 7 total VSX misses across 158 epochs. Bright neighbor blending shifts its centroid 1.9\"–3.3\" and distorts its SExtractor profile, causing T2 to score -1.2 to -5.3 while APPLAUSE keeps 4/4.",
        },
        {
            "id": "flaw-fooled-t2", "name": "GS05117 Pinhole (T2 Failure: Passed Flaw)", "category": "failure_fp", "quiz": False,
            "archive": "Hamburg Grosser Schmidt (102)", "field": "t1_a102_f05",
            "ra": flaws["flaw_fooled_t2"]["ra"], "dec": flaws["flaw_fooled_t2"]["dec"],
            "vsx_type": "Star-like Emulsion Flaw", "vsx_range": "Single-plate only", "rank_note": f"T2 logit +{flaws['flaw_fooled_t2']['t2_logit']:.2f} (FOOLED)",
            "scale_as": 1.05, "off_px": (0, 0), "scans": [15970, 15956],
            "blink_pair": [15970, 15956],
            "blurb": "Honest Failure Gallery (False Positive): A compact, symmetric emulsion defect on GS05117 (1972-09-15) that is absent 11 days earlier and absent in Gaia DR3. Because its radial profile mimics a real star's PSF, single-plate morphology alone cannot reject it—requiring multi-epoch blink confirmation.",
        },
        {
            "id": "v1515-cyg", "name": "V1515 Cyg (1960 vs 1972 FUor)", "category": "eruptive", "quiz": False,
            "archive": "Hamburg Grosser Schmidt (102)", "field": "t1_a102_f01",
            "ra": vsx_lookup["V1515 Cyg"]["ra"], "dec": vsx_lookup["V1515 Cyg"]["dec"],
            "vsx_type": "FU Orionis Eruptive Young Star", "vsx_range": "13.51–17.7 mag", "rank_note": "4/4 T2 (1960) + 1972 ref",
            "scale_as": 1.05, "off_px": (0, 0), "scans": [13209, 15965],
            "blink_pair": [13209, 15965],
            "blurb": "Famous FU Orionis pre-main-sequence outburst captured 12 years apart on Hamburg Schmidt plates (1960-09-25 Kodak IIa-O blue vs 1972-09-15 Kodak 103a-D yellow; emulsion bandpass differs, so brightness jump combines eruption and color).",
        },
    ]

    # Collect unique scans needed and process ONE scan at a time
    needed_scans = sorted({sid for c in cases_spec for sid in c["scans"]})
    print(f"Will stream {len(needed_scans)} unique scans one-by-one (zero raw FITS kept).", flush=True)

    # Fetch header_wcs for p13254 (s15965) since it's a ref plate not in det_t2
    extra_wcs = {}
    for sid in needed_scans:
        m = scan_meta[sid]
        if load_plate_det(m["plate_id"], sid, m["archive_id"]) is None:
            rows = tap_query_ok(f"SELECT header_wcs FROM applause_dr4.solution WHERE scan_id={sid} AND solution_num=1")
            extra_wcs[sid] = rows[0][0]
            time.sleep(1.5)

    # Precompute sky-grid centers (with non-zero quiz offset!) for every case
    case_out: dict[str, dict] = {}
    for c in cases_spec:
        ox, oy = c["off_px"]
        cos_d = max(0.1, math.cos(math.radians(c["dec"])))
        # Shift grid center so target sits at (120 + ox, 120 + oy) in PNG coords (East left -> +px is -RA, +py is -Dec)
        ra_grid = (c["ra"] + (ox * c["scale_as"] / 3600.0) / cos_d) % 360.0
        dec_grid = c["dec"] + (oy * c["scale_as"] / 3600.0)
        case_out[c["id"]] = {
            **{k: v for k, v in c.items() if k not in ("scans", "off_px")},
            "ra_grid": ra_grid, "dec_grid": dec_grid,
            "target_xy": [round(OUT_SIZE / 2.0 - 0.5 + ox, 1), round(OUT_SIZE / 2.0 - 0.5 + oy, 1)],
            "epochs": [],
        }

    for i_s, sid in enumerate(needed_scans, start=1):
        meta = scan_meta[sid]
        pid, aid = int(meta["plate_id"]), int(meta["archive_id"])
        det = load_plate_det(pid, sid, aid)

        # Score det once with frozen T2 if available
        sc, tau_rs, app_arr, det_ra, det_dec = None, None, None, None, None
        if det is not None:
            w_px = float(np.nanmax(det["x_source"]) + 32.0)
            h_px = float(np.nanmax(det["y_source"]) + 32.0)
            X_t2, anc, mr, _ = compute_t2_features(det, w_px, h_px)
            sc = sess.run(["logit"], {"features": X_t2})[0].ravel()
            del X_t2
            tau_rs = compute_tau_rs(sc, anc, mr)
            app_arr = np.nan_to_num(det["model_prediction"], nan=-1.0)
            det_ra, det_dec = det["ra"], det["dec"]
            hdr_str = str(det["header_wcs"].item())
            star_xy = (det["x_source"], det["y_source"])
        else:
            hdr_str = extra_wcs[sid]
            star_xy = (np.zeros(0), np.zeros(0))

        plate_wcs = WCS(fits.Header.fromstring(hdr_str.replace("\\n", "\n"), sep="\n"))
        cases_on_scan = [c for c in cases_spec if sid in c["scans"]]
        missing_png = any(not (ROOT / "space" / f"data/cutouts/{c['id']}_p{pid}.png").exists() for c in cases_on_scan)
        layout = None
        if missing_png:
            print(f"[{i_s}/{len(needed_scans)}] HTTP Range cropping p{pid} s{sid} ({meta['plate_num']}, {meta['date_orig']})...", flush=True)
            layout = fetch_fits_layout(meta["filename_scan"])
        else:
            print(f"[{i_s}/{len(needed_scans)}] Reusing cached cutouts for p{pid} s{sid} ({meta['plate_num']})...", flush=True)

        for c in cases_on_scan:
            co = case_out[c["id"]]
            rel_img = f"data/cutouts/{c['id']}_p{pid}.png"
            png_path = ROOT / "space" / rel_img
            if png_path.exists():
                out_wcs = make_tan_wcs(co["ra_grid"], co["dec_grid"], c["scale_as"], OUT_SIZE)
            else:
                u8, out_wcs = reproject_cutout(layout, plate_wcs, co["ra_grid"], co["dec_grid"], c["scale_as"], star_xy)
                time.sleep(0.15)
                Image.fromarray(u8, mode="L").save(png_path, optimize=True)

            # Exact target pixel coords on this reprojected grid
            tx_a, ty_a = world_to_png_xy(out_wcs, np.array([c["ra"]]), np.array([c["dec"]]))
            tx, ty = round(float(tx_a[0]), 1), round(float(ty_a[0]), 1)
            co["target_xy"] = [tx, ty]

            # Gather nearby catalog detections + target measurement on this plate
            overlays = []
            target_obs = None
            if det is not None:
                ox_a, oy_a = world_to_png_xy(out_wcs, det_ra, det_dec)
                in_box = np.flatnonzero((ox_a >= 4) & (ox_a <= OUT_SIZE - 5) & (oy_a >= 4) & (oy_a <= OUT_SIZE - 5))
                r_match_px = max(3.5 / c["scale_as"], 3.5) if aid in (102, 106) else max(10.0 / c["scale_as"], 4.0)
                best_d, best_di = 1e9, -1
                for di in in_box:
                    d_px = math.hypot(float(ox_a[di]) - tx, float(oy_a[di]) - ty)
                    if d_px < best_d and d_px <= r_match_px:
                        best_d, best_di = d_px, int(di)
                for di in in_box:
                    kt2 = bool(sc[di] >= tau_rs)
                    kapp = bool(app_arr[di] >= 0.90)
                    rec = {
                        "x": round(float(ox_a[di]), 1), "y": round(float(oy_a[di]), 1),
                        "mag": round(float(det["mag_auto"][di]), 2),
                        "t2": round(float(sc[di]), 2), "app": round(float(app_arr[di]), 3),
                        "keep_t2": kt2, "keep_app": kapp, "is_target": int(di) == best_di,
                    }
                    overlays.append(rec)
                    if int(di) == best_di:
                        target_obs = rec

            co["epochs"].append({
                "plate_id": pid, "scan_id": sid, "archive_id": aid,
                "plate_num": meta["plate_num"], "date": meta["date_orig"],
                "year": round(float(meta["year_mid"]), 2) if meta["year_mid"] else None,
                "exptime_s": int(meta["exptime"]) if meta["exptime"] else None,
                "emulsion": meta["emulsion"] or "unspecified",
                "telescope": meta["telescope"],
                "image": rel_img,
                "tau_rs": None if tau_rs is None else round(float(tau_rs), 3),
                "ref_only": det is None,
                "target_obs": target_obs,
                "overlays": overlays,
            })

        del det, sc
        gc.collect()

    # Sort each case's epochs chronologically and compute default blink indices
    final_cases = []
    for c in cases_spec:
        co = case_out[c["id"]]
        co["epochs"].sort(key=lambda e: (e["year"] or 0.0, e["plate_id"]))
        bp = c["blink_pair"]
        idx_a = next((i for i, e in enumerate(co["epochs"]) if e["scan_id"] == bp[0]), 0)
        idx_b = next((i for i, e in enumerate(co["epochs"]) if e["scan_id"] == bp[1]), min(1, len(co["epochs"]) - 1))
        co["default_pair"] = [idx_a, idx_b]
        # Auto-pick best blink pair for KX Cas & V0397 Cas (max mag swing!) if better
        if c["id"] in ("kx-cas", "v0397-cas", "v0570-cas"):
            det_eps = [(i, e["target_obs"]["mag"]) for i, e in enumerate(co["epochs"]) if e["target_obs"] is not None]
            if len(det_eps) >= 2:
                det_eps.sort(key=lambda x: x[1])
                co["default_pair"] = [det_eps[0][0], det_eps[-1][0]]
        final_cases.append(co)

    payload = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cutout_px": OUT_SIZE,
        "cases": final_cases,
    }
    SPACE_DATA.mkdir(parents=True, exist_ok=True)
    out_json = SPACE_DATA / "cases.json"
    out_json.write_text(json.dumps(payload, indent=1) + "\n")
    print(f"\nDONE: extracted {len(final_cases)} cases ({sum(len(c['epochs']) for c in final_cases)} PNG cutouts) in {round(time.time()-t0,1)}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()

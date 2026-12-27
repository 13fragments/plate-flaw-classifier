"""Build all 7 Ledger-palette inline SVGs for the 13fragments glass-plate research post.

Figures combine saved result files with explanatory labels. Palette matches 13fweb/dist/assets/site.css.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "spike" / "results"

# 13fragments Ledger palette tokens (from 13fweb/dist/assets/site.css)
SURFACE = "#fdfdfb"
SURFACE_ALT = "#e9ebe3"
INK = "#141815"
INK_SOFT = "#39403a"
MUTED = "#5b635c"
RULE = "#dde0d6"
FRAME = "#cdd1c5"
# Use the bookcloth accent for this article's model series and graphite for APPLAUSE.
ACCENT = "#25604c"
ACCENT_TEXT = "#1d4d3d"
ACCENT_TINT = "#e4ede7"
SAGE = "#a3b9ab"
GRAPHITE = "#515950"
OCHRE = "#a67a35"
UMBER = "#805135"
MARK = "#f1ecb8"
SANS = '"IBM Plex Sans", "Helvetica Neue", Arial, sans-serif'
MONO = '"IBM Plex Mono", ui-monospace, Menlo, monospace'


def _svg_open(w: int, h: int, tid: str, title: str, desc: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="-8 -8 {w + 16} {h + 16}" font-family=\'{MONO}\' role="img" aria-labelledby="{tid}-t {tid}-d">',
        f'<title id="{tid}-t">{title}</title>',
        f'<desc id="{tid}-d">{desc}</desc>',
    ]


def build_svg_bamberg_ab() -> str:
    """Figure 4: Sealed Bamberg 11-field Confirmation A (left) + Confirmation B asteroid trail curve (right)."""
    ca = json.loads((RES / "phase3_confirm_a_bamberg.json").read_text())["confirm_a_iso20"]
    cb_rows = json.loads((RES / "phase3_confirm_b_asteroids.json").read_text())["rows"]
    fields = sorted(ca["per_field"], key=lambda r: r["phase2_locked_03446"] / r["flaws"])

    W, H = 800, 345
    parts = _svg_open(
        W, H, "f1",
        "Sealed Bamberg Confirmation A across 11 fields and Confirmation B asteroid retention by trail length",
        "Left panel shows flaw pass rate on all 11 sealed Bamberg fields: plate-aware CNN beats both APPLAUSE and the single-cutout CNN on every field. Right panel shows asteroid retention across four trail-length bins: retention holds near 92 percent below 5 pixels and drops to 78 percent and 60 percent on longer streaks.",
    )
    # Left panel: 11 fields
    lx0, lx1 = 88, 395
    x_l = lambda v: lx0 + (v / 44.0) * (lx1 - lx0)
    parts.append(f'<text x="0" y="14" font-size="12.5" font-weight="600" fill="{INK}" font-family=\'{SANS}\'>A. 11 sealed Bamberg fields (flaws passed)</text>')
    parts.append(f'<circle cx="6" cy="32" r="4.5" fill="{ACCENT}"/><text x="15" y="36" font-size="10.5" fill="{INK}" font-weight="600" font-family=\'{SANS}\'>Plate-aware CNN</text>')
    parts.append(f'<circle cx="132" cy="32" r="4.5" fill="#92998e"/><text x="141" y="36" font-size="10.5" fill="{INK_SOFT}" font-family=\'{SANS}\'>Single-cutout CNN</text>')
    parts.append(f'<circle cx="268" cy="32" r="4.5" fill="{GRAPHITE}"/><text x="277" y="36" font-size="10.5" fill="{INK_SOFT}" font-family=\'{SANS}\'>APPLAUSE ≥ 0.90</text>')

    for tk in (0, 10, 20, 30, 40):
        tx = x_l(tk)
        parts.append(f'<line x1="{tx:.1f}" y1="48" x2="{tx:.1f}" y2="310" stroke="{RULE}" stroke-width="1"/>')
        parts.append(f'<text x="{tx:.1f}" y="326" font-size="10.5" fill="{MUTED}" text-anchor="middle">{tk}%</text>')
    parts.append(f'<text x="{(lx0+lx1)/2:.1f}" y="342" font-size="10.5" fill="{MUTED}" text-anchor="middle" font-family=\'{SANS}\'>Proxy flaws passed</text>')

    for i, f in enumerate(fields):
        y = 60 + i * 23.5
        n_fl = f["flaws"]
        p_app = 100.0 * f["applause_09"] / n_fl
        p_s2 = 100.0 * f["frozen_second_dev90"] / n_fl
        p_p2 = 100.0 * f["phase2_locked_03446"] / n_fl
        parts.append(f'<text x="{lx0 - 8}" y="{y + 3.5:.1f}" font-size="10.5" fill="{INK_SOFT}" text-anchor="end">{f["field"]}</text>')
        parts.append(f'<line x1="{x_l(p_p2):.1f}" y1="{y:.1f}" x2="{x_l(p_app):.1f}" y2="{y:.1f}" stroke="{FRAME}" stroke-width="2.5"/>')
        parts.append(f'<circle cx="{x_l(p_app):.1f}" cy="{y:.1f}" r="4.2" fill="{GRAPHITE}"/>')
        parts.append(f'<circle cx="{x_l(p_s2):.1f}" cy="{y:.1f}" r="4.0" fill="#92998e"/>')
        parts.append(f'<circle cx="{x_l(p_p2):.1f}" cy="{y:.1f}" r="4.8" fill="{ACCENT}" stroke="{SURFACE}" stroke-width="1"/>')

    # Right panel: Confirmation B trail-length retention curve
    rx0, rx1, ry0, ry1 = 468, 785, 298, 66
    y_r = lambda pct: ry0 - ((pct - 50.0) / 52.0) * (ry0 - ry1)
    parts.append(f'<text x="440" y="14" font-size="12.5" font-weight="600" fill="{INK}" font-family=\'{SANS}\'>B. 473 asteroid observations (194 asteroids)</text>')
    parts.append(f'<rect x="442" y="24" width="340" height="22" rx="4" fill="{MARK}"/>')
    parts.append(f'<text x="450" y="38.5" font-size="10.5" fill="{INK}" font-family=\'{SANS}\'>Below 1.5 px, the lower bound was −10.26 points (required −3)</text>')

    for yt in (60, 70, 80, 90, 100):
        yy = y_r(yt)
        parts.append(f'<line x1="{rx0}" y1="{yy:.1f}" x2="{rx1}" y2="{yy:.1f}" stroke="{RULE}" stroke-width="1"/>')
        parts.append(f'<text x="{rx0 - 7}" y="{yy + 3.5:.1f}" font-size="10.5" fill="{MUTED}" text-anchor="end">{yt}%</text>')

    bins = [(0, 1.5, "&lt;1.5 px", "n=40"), (1.5, 5.0, "1.5–5 px", "n=131"), (5.0, 8.0, "5–8 px", "n=156"), (8.0, 999.0, "≥8 px", "n=146")]
    xs = [rx0 + 36 + i * 82 for i in range(4)]
    p2_pts, f2_pts, ap_pts = [], [], []
    for i, (lo, hi, lbl, nlbl) in enumerate(bins):
        sub = [r for r in cb_rows if lo <= r["trail_px"] < hi]
        p2 = 100.0 * sum(r["phase2_plate_aware"] >= 0.3446 for r in sub) / len(sub)
        f2 = 100.0 * sum(r["frozen_second"] >= 0.30764 for r in sub) / len(sub)
        ap = 100.0 * sum(r["applause"] >= 0.90 for r in sub) / len(sub)
        p2_pts.append((xs[i], y_r(p2), p2)); f2_pts.append((xs[i], y_r(f2), f2)); ap_pts.append((xs[i], y_r(ap), ap))
        parts.append(f'<text x="{xs[i]:.1f}" y="{ry0 + 16}" font-size="10.5" fill="{INK}" text-anchor="middle" font-family=\'{SANS}\'>{lbl}</text>')
        parts.append(f'<text x="{xs[i]:.1f}" y="{ry0 + 29}" font-size="9.5" fill="{MUTED}" text-anchor="middle">{nlbl}</text>')

    # Shaded point-source vs streak boundary at x midpoint between bin 1 and bin 2
    x_mid = (xs[1] + xs[2]) / 2.0
    parts.append(f'<line x1="{x_mid:.1f}" y1="{ry1}" x2="{x_mid:.1f}" y2="{ry0}" stroke="{UMBER}" stroke-width="1.2" stroke-dasharray="4 3"/>')
    parts.append(f'<text x="{x_mid + 5:.1f}" y="{ry0 - 8}" font-size="10" fill="{UMBER}" font-family=\'{SANS}\'>streaks →</text>')

    for pts, col, dash, lw in ((f2_pts, "#92998e", "4 3", 1.8), (ap_pts, GRAPHITE, "2 2", 1.6), (p2_pts, ACCENT, None, 2.4)):
        d_str = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts)
        ds = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<polyline fill="none" stroke="{col}" stroke-width="{lw}"{ds} points="{d_str}"/>')
        for x, y, val in pts:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{col}" stroke="{SURFACE}" stroke-width="1"/>')
    # Clean value labels on plate-aware curve (placed clear of dots and dashed lines)
    lbl_pos = [(0, 17, "middle"), (12, 16, "start"), (-10, 18, "middle"), (0, 17, "middle")]
    for i, (x, y, val) in enumerate(p2_pts):
        dx, dy, anc = lbl_pos[i]
        parts.append(f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" font-size="10.5" font-weight="600" fill="{ACCENT}" text-anchor="{anc}" paint-order="stroke" stroke="{SURFACE}" stroke-width="3">{val:.1f}%</text>')
    parts.append(f'<text x="{rx1}" y="{f2_pts[-1][1] - 8:.1f}" font-size="10" fill="{MUTED}" text-anchor="end" font-family=\'{SANS}\'>Single-cutout ({f2_pts[-1][2]:.1f}%)</text>')
    parts.append(f'<text x="{(rx0+rx1)/2:.1f}" y="342" font-size="10.5" fill="{MUTED}" text-anchor="middle" font-family=\'{SANS}\'>Predicted asteroid motion during exposure</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def build_svg_pipeline() -> str:
    """Figure 3: Zero-pixel tabular classifier pipeline diagram (house style of the-fourth-man Fig 5)."""
    W, H = 800, 178
    parts = _svg_open(
        W, H, "f2",
        "How the zero-pixel tabular classifier scores a plate without FITS images",
        "Five steps: read APPLAUSE DR4 SExtractor catalog columns, locate clean interior star anchors without labels, compute 64 catalog features, score with the 481 KiB 250-tree ONNX model on one CPU core, and apply either adaptive recall-safe or fixed high-precision thresholding.",
    )
    parts.append('<defs><marker id="arr2" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L8 4L0 8z" fill="#5b635c"/></marker></defs>')
    boxes = [
        (0, 34, 134, 96, SURFACE, GRAPHITE, "1. Catalog table", ["APPLAUSE DR4", "35 SExtractor cols", "Zero FITS pixels"]),
        (160, 34, 140, 96, ACCENT_TINT, ACCENT_TEXT, "2. Star anchors", ["Unsupervised filter", "Likely stars", "No labels or Gaia"]),
        (326, 34, 146, 96, SURFACE, ACCENT, "3. 64 features", ["Shape &amp; flux ratios", "Local-sky z-scores", "Brightness ranks"]),
        (498, 34, 136, 96, SURFACE, ACCENT, "4. ONNX GBDT", ["250 trees, 481 KiB", "Depth up to 6", "One logit per row"]),
        (660, 14, 140, 62, ACCENT_TINT, ACCENT_TEXT, "recall-safe", ["Adaptive cutoff", "Uses anchor scores"]),
        (660, 94, 140, 62, SURFACE_ALT, GRAPHITE, "high-precision", ["Fixed cutoff", "Logit ≥ 0.1959"]),
    ]
    for x, y, w, h, fill, stroke, head, lines in boxes:
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{fill}" stroke="{stroke}" stroke-width="1.6"/>')
        parts.append(f'<text x="{x + w/2:.1f}" y="{y + 23}" font-size="12.5" font-weight="600" fill="{INK}" text-anchor="middle" font-family=\'{SANS}\'>{head}</text>')
        for j, ln in enumerate(lines):
            parts.append(f'<text x="{x + w/2:.1f}" y="{y + 42 + j * 16}" font-size="11" fill="{INK_SOFT}" text-anchor="middle" font-family=\'{SANS}\'>{ln}</text>')
    for x1, y1, x2, y2 in ((134, 82, 159, 82), (300, 82, 325, 82), (472, 82, 497, 82)):
        parts.append(f'<path d="M{x1} {y1}L{x2} {y2}" fill="none" stroke="{MUTED}" stroke-width="1.4" marker-end="url(#arr2)"/>')
    parts.append(f'<path d="M634 68H648V45H659" fill="none" stroke="{MUTED}" stroke-width="1.4" marker-end="url(#arr2)"/>')
    parts.append(f'<path d="M634 96H648V125H659" fill="none" stroke="{MUTED}" stroke-width="1.4" marker-end="url(#arr2)"/>')
    parts.append(f'<text x="0" y="168" font-size="11" fill="{MUTED}" font-family=\'{SANS}\'>Trained on Bamberg South (203–205), Bamberg North (208), and Hamburg Lippert (101). Held out Tartu (301) and Tautenburg (401).</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def build_svg_observatories() -> str:
    """Figure 5: Matched-90% flaw pass rate across all observatory splits (dev transfer + sealed unseen)."""
    ca = json.loads((RES / "phase3_confirm_a_bamberg.json").read_text())["confirm_a_iso20"]["matched_recall"]
    cc = json.loads((RES / "phase3_confirm_c_hamburg.json").read_text())["confirm_c_iso20"]["matched_recall"]
    c2_dev = json.loads((RES / "cycle2_track1_phase1_eval.json").read_text())["eval"]
    c2_s = json.loads((RES / "cycle2_confirm_301_401_eval.json").read_text())

    rows = [
        # (label, applause%, pixel_cnn%, tabular%, tag)
        ("Bamberg Confirm A (sealed, 11 fields)", 100 * ca["applause"]["fpr_at_exact_90"], 100 * ca["phase2_plate_aware"]["fpr_at_exact_90"], 100 * ca["gbdt_local_psf_iso20"]["fpr_at_exact_90"], "sealed"),
        ("Hamburg 110/111 Confirm C (sealed, 7 fields)", 100 * cc["applause"]["fpr_at_exact_90"], 100 * cc["phase2_plate_aware"]["fpr_at_exact_90"], 100 * cc["gbdt_local_psf_iso20"]["fpr_at_exact_90"], "sealed"),
        ("Bamberg dev_expanded (dev, 12 fields)", 100 * c2_dev["bamberg_dev_expanded"]["matched90_vs_applause"]["t2_multi"]["ref_fpr90"], None, 100 * c2_dev["bamberg_dev_expanded"]["matched90_vs_applause"]["t2_multi"]["fpr90"], "dev"),
        ("Hamburg Gr. Schmidt 102 (dev, 8 fields)", 100 * c2_dev["102_hamburg_gs"]["matched90_vs_applause"]["t2_multi"]["ref_fpr90"], None, 100 * c2_dev["102_hamburg_gs"]["matched90_vs_applause"]["t2_multi"]["fpr90"], "dev"),
        ("Hamburg AG 106 (dev, 8 fields)", 100 * c2_dev["106_hamburg_ag"]["matched90_vs_applause"]["t2_multi"]["ref_fpr90"], None, 100 * c2_dev["106_hamburg_ag"]["matched90_vs_applause"]["t2_multi"]["fpr90"], "dev"),
        ("Tartu 301 — all 12 fields", 100 * c2_s["301_tartu"]["all_fields"]["matched90_vs_applause"]["t2_multi"]["ref_fpr90"], None, 100 * c2_s["301_tartu"]["all_fields"]["matched90_vs_applause"]["t2_multi"]["fpr90"], "sealed_t2"),
        ("Tartu 301 — 5-field subset", 100 * c2_s["301_tartu"]["native_fields_only"]["matched90_vs_applause"]["t2_multi"]["ref_fpr90"], None, 100 * c2_s["301_tartu"]["native_fields_only"]["matched90_vs_applause"]["t2_multi"]["fpr90"], "sealed_t2"),
        ("Tautenburg 401 — 12 fields", 100 * c2_s["401_tautenburg"]["all_fields"]["matched90_vs_applause"]["t2_multi"]["ref_fpr90"], None, 100 * c2_s["401_tautenburg"]["all_fields"]["matched90_vs_applause"]["t2_multi"]["fpr90"], "sealed_t2"),
    ]
    W, H = 800, 400
    x0, x1 = 296, 758
    xof = lambda v: x0 + (v / 80.0) * (x1 - x0)
    parts = _svg_open(
        W, H, "f3",
        "Flaw pass rate at matched 90 percent star retention across four observatories",
        "Horizontal comparison of APPLAUSE DR4, Bamberg pixel CNN, and zero-pixel tabular models across sealed Bamberg, sealed Hamburg, development transfer archives, and sealed unseen Tartu and Tautenburg archives.",
    )
    parts.append(f'<circle cx="296" cy="12" r="5" fill="{GRAPHITE}"/><text x="306" y="16" font-size="11.5" fill="{INK_SOFT}" font-family=\'{SANS}\'>APPLAUSE DR4</text>')
    parts.append(f'<circle cx="426" cy="12" r="5" fill="{UMBER}"/><text x="436" y="16" font-size="11.5" fill="{INK_SOFT}" font-family=\'{SANS}\'>Bamberg Pixel CNN</text>')
    parts.append(f'<circle cx="584" cy="12" r="5.5" fill="{ACCENT}"/><text x="594" y="16" font-size="11.5" fill="{INK}" font-weight="600" font-family=\'{SANS}\'>Catalog (earlier tree or T2)</text>')

    for tk in (0, 20, 40, 60, 80):
        tx = xof(tk)
        parts.append(f'<line x1="{tx:.1f}" y1="34" x2="{tx:.1f}" y2="362" stroke="{RULE}" stroke-width="1"/>')
        parts.append(f'<text x="{tx:.1f}" y="378" font-size="11" fill="{MUTED}" text-anchor="middle">{tk}%</text>')
    parts.append(f'<text x="{(x0+x1)/2:.1f}" y="395" font-size="11" fill="{MUTED}" text-anchor="middle" font-family=\'{SANS}\'>Proxy flaws passed at matched 90% star retention</text>')

    ys = [54, 92, 144, 180, 216, 272, 308, 344]
    # Subtle section dividers
    parts.append(f'<line x1="0" y1="115" x2="{x1}" y2="115" stroke="{FRAME}" stroke-width="1" stroke-dasharray="3 3"/>')
    parts.append(f'<text x="0" y="129" font-size="10" font-weight="600" fill="{MUTED}" font-family=\'{SANS}\'>DEVELOPMENT FIELDS · T2</text>')
    parts.append(f'<line x1="0" y1="238" x2="{x1}" y2="238" stroke="{ACCENT_TEXT}" stroke-width="1.2" stroke-dasharray="3 3"/>')
    parts.append(f'<text x="0" y="252" font-size="10" font-weight="600" fill="{ACCENT_TEXT}" font-family=\'{SANS}\'>HELD-OUT INSTRUMENTS · T2</text>')

    for idx, (lbl, app, cnn, tab, tag) in enumerate(rows):
        y = ys[idx]
        if tag == "sealed_t2":
            parts.append(f'<rect x="0" y="{y - 14}" width="{x1 + 25}" height="28" rx="4" fill="{ACCENT_TINT}" opacity="0.55"/>')
        parts.append(f'<text x="{x0 - 12}" y="{y + 4}" font-size="11.8" fill="{INK}" font-weight="{"600" if tag=="sealed_t2" else "400"}" text-anchor="end" font-family=\'{SANS}\'>{lbl}</text>')
        best_v = min(v for v in (cnn, tab) if v is not None)
        parts.append(f'<line x1="{xof(best_v):.1f}" y1="{y}" x2="{xof(app):.1f}" y2="{y}" stroke="{FRAME}" stroke-width="3.6" stroke-linecap="round"/>')
        parts.append(f'<circle cx="{xof(app):.1f}" cy="{y}" r="5" fill="{GRAPHITE}"/>')
        if idx == 1:
            parts.append(f'<text x="{xof(app) - 9:.1f}" y="{y + 16}" font-size="10.5" fill="{MUTED}" text-anchor="end">{app:.1f}%</text>')
        else:
            parts.append(f'<text x="{xof(app) + 8:.1f}" y="{y + 4}" font-size="10.5" fill="{MUTED}">{app:.1f}%</text>')
        if cnn is not None:
            parts.append(f'<circle cx="{xof(cnn):.1f}" cy="{y}" r="5.2" fill="{UMBER}"/>')
            if idx == 0:
                parts.append(f'<text x="{xof(cnn):.1f}" y="{y + 17}" font-size="10.5" font-weight="600" fill="{UMBER}" text-anchor="middle">{cnn:.1f}%</text>')
            else:
                parts.append(f'<text x="{xof(cnn) + 8:.1f}" y="{y + 4}" font-size="10.5" font-weight="600" fill="{UMBER}">{cnn:.1f}%</text>')
        parts.append(f'<circle cx="{xof(tab):.1f}" cy="{y}" r="5.6" fill="{ACCENT}" stroke="{SURFACE}" stroke-width="1.2"/>')
        if idx == 0:
            parts.append(f'<text x="{xof(tab) + 8:.1f}" y="{y - 8}" font-size="10.5" font-weight="600" fill="{ACCENT}">{tab:.1f}%</text>')
        else:
            parts.append(f'<text x="{xof(tab) - 9:.1f}" y="{y + 4}" font-size="11" font-weight="600" fill="{ACCENT}" text-anchor="end" paint-order="stroke" stroke="{SURFACE}" stroke-width="3">{tab:.1f}%</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def build_svg_pareto() -> str:
    """Figure 2: Label-free star retention vs flaw pass rate on sealed Tartu (301) and Tautenburg (401)."""
    c2_s = json.loads((RES / "cycle2_confirm_301_401_eval.json").read_text())
    t301, t401 = c2_s["301_tartu"]["all_fields"], c2_s["401_tautenburg"]["all_fields"]
    W, H = 800, 290
    panels = [
        ("301 Tartu (42 sealed plates)", 58, 365, [
            ("APPLAUSE ≥ 0.90", 100 * t301["fixed_cutoff"]["applause_0.9"]["flaw_fpr"], 100 * t301["fixed_cutoff"]["applause_0.9"]["star_keep"], GRAPHITE, 0, -12, "middle"),
            ("T0 fixed", 100 * t301["fixed_cutoff"]["t0_bamberg"]["flaw_fpr"], 100 * t301["fixed_cutoff"]["t0_bamberg"]["star_keep"], UMBER, 10, 4, "start"),
            ("T2 high-precision", 100 * t301["fixed_cutoff"]["t2_multi"]["flaw_fpr"], 100 * t301["fixed_cutoff"]["t2_multi"]["star_keep"], ACCENT_TEXT, 0, 19, "middle"),
            ("T2 recall-safe", 100 * t301["unsupervised_upper_mode"]["t2_multi"]["flaw_fpr"], 100 * t301["unsupervised_upper_mode"]["t2_multi"]["star_keep"], ACCENT, 10, -8, "start"),
        ]),
        ("401 Tautenburg 2m (48 plates)", 448, 755, [
            ("APPLAUSE ≥ 0.90", 100 * t401["fixed_cutoff"]["applause_0.9"]["flaw_fpr"], 100 * t401["fixed_cutoff"]["applause_0.9"]["star_keep"], GRAPHITE, -10, 18, "end"),
            ("T0 fixed", 100 * t401["fixed_cutoff"]["t0_bamberg"]["flaw_fpr"], 100 * t401["fixed_cutoff"]["t0_bamberg"]["star_keep"], UMBER, 10, 4, "start"),
            ("T2 high-precision", 100 * t401["fixed_cutoff"]["t2_multi"]["flaw_fpr"], 100 * t401["fixed_cutoff"]["t2_multi"]["star_keep"], ACCENT_TEXT, 0, 19, "middle"),
            ("T2 recall-safe", 100 * t401["unsupervised_upper_mode"]["t2_multi"]["flaw_fpr"], 100 * t401["unsupervised_upper_mode"]["t2_multi"]["star_keep"], ACCENT, 10, -6, "start"),
        ]),
    ]
    y0, y1 = 242, 46
    yof = lambda star: y0 - ((star - 45.0) / 57.0) * (y0 - y1)
    parts = _svg_open(
        W, H, "f4",
        "Evaluated operating points on sealed Tartu and Tautenburg archives",
        "Two scatter plots showing flaw pass rate on the horizontal axis and star retention on the vertical axis. Both T2 modes pass fewer proxy flaws. T0 keeps 49 and 62 percent of repeat stars.",
    )
    for title, px0, px1, pts in panels:
        xof = lambda fl: px0 + (fl / 56.0) * (px1 - px0)
        parts.append(f'<text x="{px0}" y="22" font-size="12.5" font-weight="600" fill="{INK}" font-family=\'{SANS}\'>{title}</text>')
        for yt in (50, 65, 80, 95):
            yy = yof(yt)
            parts.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px1}" y2="{yy:.1f}" stroke="{RULE}" stroke-width="1"/>')
            parts.append(f'<text x="{px0 - 8}" y="{yy + 4:.1f}" font-size="10.5" fill="{MUTED}" text-anchor="end">{yt}%</text>')
        for xt in (0, 15, 30, 45):
            xx = xof(xt)
            parts.append(f'<line x1="{xx:.1f}" y1="{y1}" x2="{xx:.1f}" y2="{y0}" stroke="{RULE}" stroke-width="1"/>')
            parts.append(f'<text x="{xx:.1f}" y="{y0 + 16}" font-size="10.5" fill="{MUTED}" text-anchor="middle">{xt}%</text>')
        parts.append(f'<text x="{(px0+px1)/2:.1f}" y="{y0 + 34}" font-size="10.5" fill="{MUTED}" text-anchor="middle" font-family=\'{SANS}\'>Proxy flaws passed</text>')
        parts.append(f'<line x1="{xof(pts[0][1]):.1f}" y1="{yof(pts[0][2]):.1f}" x2="{xof(pts[3][1]):.1f}" y2="{yof(pts[3][2]):.1f}" stroke="{FRAME}" stroke-width="1.8" stroke-dasharray="4 3"/>')
        for name, fl, st, col, dx, dy, anc in pts:
            cx, cy = xof(fl), yof(st)
            if name == "T2 high-precision":
                parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5" fill="{SURFACE}" stroke="{col}" stroke-width="2.3"/>')
            else:
                parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6" fill="{col}" stroke="{SURFACE}" stroke-width="1.3"/>')
            parts.append(f'<text x="{cx + dx:.1f}" y="{cy + dy:.1f}" font-size="10.5" font-weight="600" fill="{col}" text-anchor="{anc}" font-family=\'{SANS}\'>{name}</text>')
    parts.append(f'<text x="12" y="{(y0+y1)/2:.1f}" font-size="10.5" fill="{MUTED}" text-anchor="middle" transform="rotate(-90 12 {(y0+y1)/2:.1f})" font-family=\'{SANS}\'>Repeat stars kept</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def build_svg_vsx_funnel_waffle() -> str:
    """Figure 6: Top recovery funnel (557 -> 158 -> 151/150) + bottom 158-square epoch waffle unit chart."""
    rk = json.loads((RES / "cycle3_contextual_ranker.json").read_text())
    e2 = rk["vsx_uncertainty_and_overlap"]["epoch_2x2"]
    n_both, n_t2, n_app, n_no = e2["both_kept"], e2["t2_only"], e2["app_only"], e2["neither_kept"]
    W, H = 800, 320
    parts = _svg_open(
        W, H, "f5",
        "Variable-star recovery funnel and 158-epoch outcome grid",
        f"Top panel tracks 435 VSX stars across 557 footprint crossings: 399 had no SExtractor detection, 158 were detected, T2 kept 151 versus 141 for APPLAUSE, and 150 entered Queue A. Bottom grid plots all 158 detected epochs as individual squares: {n_both} kept by both, {n_t2} kept by T2 only, {n_app} by APPLAUSE only (four on V1111 Cep), and {n_no} missed by both.",
    )
    # Part 1: Funnel bars (top)
    parts.append(f'<text x="0" y="14" font-size="12.5" font-weight="600" fill="{INK}" font-family=\'{SANS}\'>1. Known variable stars on 154 development plates</text>')
    funnel = [
        ("Interior footprint crossings (435 VSX stars)", 557, FRAME, "100% of crossings"),
        ("Associated SExtractor detections (45 stars)", 158, GRAPHITE, "28.4% matched (399 without a match)"),
        ("Retained by T2 recall-safe (conditional)", 151, ACCENT, "95.6% of detected (APPLAUSE: 141 = 89.2%)"),
        ("Routed to Queue A", 150, ACCENT_TEXT, "94.9% of detections (1 in C, 0 in B)"),
    ]
    bx0, bmax = 268, 520
    for i, (lbl, val, col, note) in enumerate(funnel):
        y = 26 + i * 26
        bw = max((val / 557.0) * (bmax - bx0), 10.0)
        parts.append(f'<text x="{bx0 - 10}" y="{y + 13}" font-size="11" fill="{INK_SOFT}" text-anchor="end" font-family=\'{SANS}\'>{lbl}</text>')
        parts.append(f'<rect x="{bx0}" y="{y}" width="{bw:.1f}" height="18" rx="3" fill="{col}"/>')
        parts.append(f'<text x="{bx0 + bw + 8:.1f}" y="{y + 13}" font-size="10.5" font-weight="600" fill="{INK}">{val}</text>')
        parts.append(f'<text x="{bx0 + bw + 38:.1f}" y="{y + 13}" font-size="10.5" fill="{MUTED}" font-family=\'{SANS}\'>{note}</text>')

    # Part 2: 158-square waffle grid (32 cols x 5 rows = 160 slots, 158 filled)
    parts.append(f'<text x="0" y="152" font-size="12.5" font-weight="600" fill="{INK}" font-family=\'{SANS}\'>2. Every one of the 158 detected variable-star epochs (1 square = 1 epoch)</text>')
    cells = ([SAGE] * n_both) + ([ACCENT] * n_t2) + ([OCHRE] * n_app) + ([UMBER] * n_no)
    cols = 32
    sq, gap = 20, 4
    ox, oy = 14, 166
    for idx, col in enumerate(cells):
        r, c = divmod(idx, cols)
        x, y = ox + c * (sq + gap), oy + r * (sq + gap)
        parts.append(f'<rect x="{x}" y="{y}" width="{sq}" height="{sq}" rx="3" fill="{col}"/>')
        # Mark V1111 Cep (first 4 amber cells) with subtle inner white dot
        if n_both + n_t2 <= idx < n_both + n_t2 + 4:
            parts.append(f'<circle cx="{x + sq/2:.1f}" cy="{y + sq/2:.1f}" r="2.6" fill="{SURFACE}"/>')

    # Legend under waffle
    ly = 296
    leg = [
        (14, SAGE, f"{n_both} kept by both"),
        (158, ACCENT, f"{n_t2} kept by T2 only (12 stars)"),
        (414, OCHRE, f"{n_app} APPLAUSE only (● 4 on V1111 Cep)"),
        (670, UMBER, f"{n_no} missed by both"),
    ]
    for lx, col, txt in leg:
        parts.append(f'<rect x="{lx}" y="{ly}" width="12" height="12" rx="2" fill="{col}"/>')
        parts.append(f'<text x="{lx + 17}" y="{ly + 10}" font-size="11" fill="{INK_SOFT}" font-family=\'{SANS}\'>{txt}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def build_svg_routing_workload() -> str:
    """Figure 8: Zero-pixel three-way routing diagram + reconciled 32-plate 102 workload (T2 vs APPLAUSE with routing)."""
    rk = json.loads((RES / "cycle3_contextual_ranker.json").read_text())
    w102 = rk["workload"]["arch_102_all32"]
    # Routing diagram boxes (2-line layout inside boxes so nothing ever clips)
    W, H = 800, 356
    parts = _svg_open(
        W, H, "f7",
        "Zero-pixel three-way routing and reconciled Hamburg Schmidt workload reduction",
        f"Top diagram routes surviving detections into Queue A for Gaia stars, Queue B for candidates without Gaia matches, and Queue C for suppressed faint tails and halos. Bottom bars compare reconciled 32-plate Hamburg Schmidt workloads for T2 and APPLAUSE under the same router: Queue B drops to {w102['t2_queue_B_mean']:.1f} per plate under T2 versus {w102['app_queue_B_mean']:.1f} under APPLAUSE.",
    )
    parts.append('<defs><marker id="arr7" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L8 4L0 8z" fill="#5b635c"/></marker></defs>')
    parts.append(f'<text x="0" y="14" font-size="12.5" font-weight="600" fill="{INK}" font-family=\'{SANS}\'>1. Routing rules for surviving catalog detections</text>')

    parts.append(f'<rect x="0" y="62" width="166" height="72" rx="6" fill="{SURFACE}" stroke="{GRAPHITE}" stroke-width="1.6"/>')
    parts.append(f'<text x="83" y="88" font-size="12" font-weight="600" fill="{INK}" text-anchor="middle" font-family=\'{SANS}\'>Model survivors</text>')
    parts.append(f'<text x="83" y="105" font-size="10.5" fill="{INK_SOFT}" text-anchor="middle" font-family=\'{SANS}\'>Usable rows ≥ τ</text>')
    parts.append(f'<text x="83" y="121" font-size="10.5" fill="{MUTED}" text-anchor="middle">102: 110,460/pl</text>')

    qboxes = [
        (222, 26, 576, 44, SURFACE, GRAPHITE, "Queue A · Gaia DR3 variability", "109,252/pl (includes 11,561 Gaia-associated OPEN) · ranked by cross-epoch swing"),
        (222, 78, 576, 44, ACCENT_TINT, ACCENT, "Queue B · Candidates without Gaia matches (B1 + B2)", f"{w102['t2_queue_B_mean']:.1f}/pl (B1 = {w102['t2_queue_B1_mean']:.1f} repeaters, B2 = {w102['t2_queue_B2_mean']:.1f} isolated) · clean &amp; ≤ mag_comp"),
        (222, 130, 576, 44, SURFACE_ALT, MUTED, "Queue C · Suppressed tails &amp; blends", f"{w102['t2_queue_C_mean']:.1f}/pl · faint tail &gt; mag_comp, Gaia halos/blends, single-ref ambiguous, flagged"),
    ]
    for x, y, w, h, fill, stroke, head, detail in qboxes:
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{fill}" stroke="{stroke}" stroke-width="1.4"/>')
        parts.append(f'<text x="{x + 12}" y="{y + 18}" font-size="11.5" font-weight="600" fill="{INK}" font-family=\'{SANS}\'>{head}</text>')
        parts.append(f'<text x="{x + 12}" y="{y + 35}" font-size="10.5" fill="{INK_SOFT}" font-family=\'{SANS}\'>{detail}</text>')
    for ty in (48, 100, 152):
        parts.append(f'<path d="M166 98H194V{ty}H221" fill="none" stroke="{MUTED}" stroke-width="1.4" marker-end="url(#arr7)"/>')

    # Bottom bars: reconciled 32-plate 102 comparison (Raw FLAW+OPEN, Non-Gaia B+C, Queue B)
    parts.append(f'<text x="0" y="206" font-size="12.5" font-weight="600" fill="{INK}" font-family=\'{SANS}\'>2. Mean candidates per plate across 32 Hamburg Schmidt development plates</text>')
    bars = [
        ("Raw FLAW + OPEN (before router)", w102["raw_t2_flaw_plus_open_mean"], w102["raw_app_flaw_plus_open_mean"], ""),
        ("Non-Gaia survivors (B + C only)", w102["raw_t2_non_gaia_mean"], w102["raw_app_non_gaia_mean"], "51% fewer with T2"),
        ("Final Queue B (after routing)", w102["t2_queue_B_mean"], w102["app_queue_B_mean"], f"-{w102['t2_queue_B_vs_app_queue_B_drop_pct']:.1f}% vs APPLAUSE with routing"),
    ]
    bx0, bx1 = 235, 610
    x_b = lambda v: bx0 + (math.log10(max(v, 10.0)) - 1.5) / (4.25 - 1.5) * (bx1 - bx0)
    parts.append(f'<rect x="{bx0}" y="218" width="11" height="11" rx="2" fill="{ACCENT}"/><text x="{bx0 + 16}" y="227.5" font-size="10.5" font-weight="600" fill="{INK}" font-family=\'{SANS}\'>T2 recall-safe</text>')
    parts.append(f'<rect x="{bx0 + 126}" y="218" width="11" height="11" rx="2" fill="{GRAPHITE}"/><text x="{bx0 + 142}" y="227.5" font-size="10.5" fill="{INK_SOFT}" font-family=\'{SANS}\'>APPLAUSE ≥ 0.90 (same router)</text>')
    parts.append(f'<text x="796" y="227.5" font-size="10" fill="{MUTED}" text-anchor="end">log scale (mean/plate)</text>')

    for i, (lbl, vt, va, note) in enumerate(bars):
        y = 240 + i * 38
        parts.append(f'<text x="{bx0 - 10}" y="{y + 17}" font-size="11.2" fill="{INK}" text-anchor="end" font-family=\'{SANS}\'>{lbl}</text>')
        wt, wa = max(x_b(vt) - bx0, 12.0), max(x_b(va) - bx0, 12.0)
        parts.append(f'<rect x="{bx0}" y="{y}" width="{wt:.1f}" height="12" rx="2" fill="{ACCENT}"/>')
        parts.append(f'<text x="{bx0 + wt + 6:.1f}" y="{y + 10}" font-size="10.5" font-weight="600" fill="{ACCENT}">{vt:,.1f}</text>')
        parts.append(f'<rect x="{bx0}" y="{y + 14}" width="{wa:.1f}" height="12" rx="2" fill="{GRAPHITE}"/>')
        parts.append(f'<text x="{bx0 + wa + 6:.1f}" y="{y + 24}" font-size="10.5" fill="{GRAPHITE}">{va:,.1f}</text>')
        if note:
            parts.append(f'<text x="796" y="{y + 17}" font-size="10.5" font-weight="600" fill="{ACCENT_TEXT}" text-anchor="end" font-family=\'{SANS}\'>{note}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def build_svg_rank_strip() -> str:
    """Figure 9: Log-scale Queue A cross-epoch swing rank strip with measured top-10 flagged zone."""
    rk = json.loads((RES / "cycle3_contextual_ranker.json").read_text())
    aud10 = rk["queue_A_top_slot_audit"]["aggregate_all_fields"]["top_10"]
    by_name = {r["name"]: r for r in rk["all_45_vsx_objects"] if r["in_qA"]}
    W, H = 800, 240
    x0, x1 = 44, 764
    x_rk = lambda r: x0 + (math.log10(max(r, 1)) / math.log10(400000.0)) * (x1 - x0)
    parts = _svg_open(
        W, H, "f8",
        "Queue A cross-epoch swing ranks for documented variable stars on a log scale",
        f"Log-scale rank axis from 1 to 400,000 field stars. Ranks 1 to 10 contain none of the 45 targets and {aud10['any_flagged_pct']:.1f} percent carry SExtractor flags. Five of 45 VSX stars fall inside rank 50 (SV Vir, ST Crv, HD 5980, U Tuc, NSV 6878), seven inside 100, and KX Cas ranks 196 out of 205,344 on archive 102.",
    )
    parts.append(f'<text x="0" y="14" font-size="12.5" font-weight="600" fill="{INK}" font-family=\'{SANS}\'>Field-wide Queue A rank (A_multi cross-epoch swing, 45 VSX targets across 2,392–362,181 stars)</text>')

    # Shaded top-10 zone & top-50 / top-100 markers
    y_ax = 122
    x10, x50, x100 = x_rk(10), x_rk(50), x_rk(100)
    parts.append(f'<rect x="{x0}" y="36" width="{x10 - x0:.1f}" height="122" fill="#f3eee1" rx="3"/>')
    parts.append(f'<text x="{(x0+x10)/2:.1f}" y="53" font-size="9.5" font-weight="600" fill="{UMBER}" text-anchor="middle" font-family=\'{SANS}\'>Top 10: 0/45</text>')
    parts.append(f'<text x="{(x0+x10)/2:.1f}" y="66" font-size="9" fill="{UMBER}" text-anchor="middle" font-family=\'{SANS}\'>{aud10["any_flagged_pct"]:.1f}% flagged</text>')
    parts.append(f'<line x1="{x50:.1f}" y1="34" x2="{x50:.1f}" y2="158" stroke="{ACCENT_TEXT}" stroke-width="1.4" stroke-dasharray="4 3"/>')
    parts.append(f'<text x="{x50 + 5:.1f}" y="46" font-size="10" font-weight="600" fill="{ACCENT_TEXT}" font-family=\'{SANS}\'>Top 50 · 5/45 T2 vs 4/45 APPLAUSE</text>')
    parts.append(f'<line x1="{x100:.1f}" y1="54" x2="{x100:.1f}" y2="158" stroke="{ACCENT}" stroke-width="1.2" stroke-dasharray="3 3"/>')
    parts.append(f'<text x="{x100 + 5:.1f}" y="65" font-size="10" fill="{ACCENT}" font-family=\'{SANS}\'>@100: 7/45 vs 5/45</text>')

    # Axis ticks
    parts.append(f'<line x1="{x0}" y1="{y_ax}" x2="{x1}" y2="{y_ax}" stroke="{INK}" stroke-width="1.4"/>')
    for tk, lbl in ((1, "#1"), (10, "#10"), (50, "#50"), (100, "#100"), (500, "#500"), (5000, "#5k"), (50000, "#50k"), (362181, "#362k")):
        tx = x_rk(tk)
        parts.append(f'<line x1="{tx:.1f}" y1="{y_ax - 4}" x2="{tx:.1f}" y2="{y_ax + 4}" stroke="{MUTED}" stroke-width="1"/>')
        parts.append(f'<text x="{tx:.1f}" y="{y_ax + 18}" font-size="10" fill="{MUTED}" text-anchor="middle" paint-order="stroke" stroke="{SURFACE}" stroke-width="3">{lbl}</text>')

    # Plot all 42 Queue A VSX stars as dots; highlight the top 8 with non-overlapping stems
    for r in by_name.values():
        cx = x_rk(r["rank_a_multi"])
        col = ACCENT if r["archive"] == 102 else (OCHRE if r["archive"] == 106 else INK)
        parts.append(f'<circle cx="{cx:.1f}" cy="{y_ax}" r="4.2" fill="{col}" opacity="0.72"/>')

    # Clean non-overlapping callouts: above axis + below axis (below y=164 so tick labels at y=140 stay untouched)
    callouts = [
        ("SV Vir", 92, -16, "end"),
        ("HD 5980", 88, -6, "end"),
        ("RS Hyi", 92, 12, "start"),
        ("KX Cas", 92, 22, "start"),
        ("ST Crv", 174, -28, "end"),
        ("U Tuc", 174, -14, "end"),
        ("NSV 6878", 196, 0, "middle"),
        ("RY Hyi", 174, 24, "start"),
    ]
    for nm, ty, dx, anc in callouts:
        if nm not in by_name:
            continue
        r = by_name[nm]
        cx = x_rk(r["rank_a_multi"])
        col = ACCENT if r["archive"] == 102 else (OCHRE if r["archive"] == 106 else INK)
        parts.append(f'<circle cx="{cx:.1f}" cy="{y_ax}" r="5.5" fill="{col}" stroke="{SURFACE}" stroke-width="1.2"/>')
        y_start = y_ax - 6 if ty < y_ax else y_ax + 24
        y_end = ty + 4 if ty < y_ax else ty - 11
        if ty > y_ax:
            parts.append(f'<line x1="{cx:.1f}" y1="{y_ax + 6}" x2="{cx:.1f}" y2="{y_start}" stroke="{col}" stroke-width="0.9" opacity="0.45"/>')
        parts.append(f'<line x1="{cx:.1f}" y1="{y_start}" x2="{cx + dx:.1f}" y2="{y_end}" stroke="{col}" stroke-width="1.1"/>')
        parts.append(f'<text x="{cx + dx:.1f}" y="{ty}" font-size="10" font-weight="600" fill="{INK}" text-anchor="{anc}" font-family=\'{SANS}\'>{nm} #{r["rank_a_multi"]}</text>')

    parts.append(f'<circle cx="44" cy="224" r="4.5" fill="{INK}"/><text x="54" y="228" font-size="10.5" fill="{INK_SOFT}" font-family=\'{SANS}\'>Bamberg (4/23 @50)</text>')
    parts.append(f'<circle cx="206" cy="224" r="4.5" fill="{OCHRE}"/><text x="216" y="228" font-size="10.5" fill="{INK_SOFT}" font-family=\'{SANS}\'>Hamburg AG 106 (1/1 @50)</text>')
    parts.append(f'<circle cx="404" cy="224" r="4.5" fill="{ACCENT}"/><text x="414" y="228" font-size="10.5" fill="{INK_SOFT}" font-family=\'{SANS}\'>Hamburg Schmidt 102 (0/21 @50 &amp; @100; 1/21 @500)</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def build_all_svgs() -> dict[str, str]:
    return {
        "fig_bamberg_ab": build_svg_bamberg_ab(),
        "fig_pipeline": build_svg_pipeline(),
        "fig_observatories": build_svg_observatories(),
        "fig_pareto": build_svg_pareto(),
        "fig_vsx_waffle": build_svg_vsx_funnel_waffle(),
        "fig_routing_workload": build_svg_routing_workload(),
        "fig_rank_strip": build_svg_rank_strip(),
    }

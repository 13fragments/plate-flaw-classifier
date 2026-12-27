"""Generate real glass-plate figures, OG card, and Ledger-palette SVGs for the research blog post.

Outputs directly into /home/chris/source/13fweb/dist/blog/glass-plate-flaws/ (and raster previews in
scratch for visual inspection). Uses exact verified numbers from docs/blog_evidence_ledger.md and
real sky-aligned cutouts from space/data/cutouts/.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SPACE = ROOT / "space"
BLOG_DIR = Path("/home/chris/source/13fweb/dist/blog/glass-plate-flaws")
SCRATCH = Path("/home/chris/.gemini/antigravity-cli/brain/ded08dc6-8d85-477b-99fe-e9d6effbdc83/scratch")

# 13fragments Ledger palette
PAPER = "#f3f4ef"
SURFACE = "#fdfdfb"
INK = "#141815"
INK_SOFT = "#39403a"
MUTED = "#5b635c"
RULE = "#dde0d6"
TRUTH = "#25604c"
MODEL = "#2c5d8a"
SLATE = "#2f3e4c"
WARN = "#a3292b"
AMBER = "#d49b3e"


def render_plate_panels(cases_map: dict, picks: list[tuple[str, str, str]], out_png: Path, title_bar: bool = False) -> None:
    """Render a clean 4-column (2 rows: Epoch A / Epoch B) real glass-plate comparison grid on Ledger surface."""
    n = len(picks)
    fig, axes = plt.subplots(2, n, figsize=(10.2, 5.45), dpi=180)
    fig.patch.set_facecolor(SURFACE)
    plt.subplots_adjust(left=0.045, right=0.985, top=0.87, bottom=0.05, wspace=0.10, hspace=0.14)

    for col, (cid, head, sub) in enumerate(picks):
        c = cases_map[cid]
        ia, ib = c["default_pair"]
        tx, ty = c["target_xy"]
        is_fail = c["category"].startswith("failure")
        ring_col = "#e05d59" if is_fail else "#e2a84b"

        for row, idx in enumerate((ia, ib)):
            ax = axes[row, col]
            ep = c["epochs"][idx]
            im = Image.open(SPACE / ep["image"])
            ax.imshow(im, cmap="gray", vmin=0, vmax=255)
            ax.add_patch(Circle((tx, ty), 15, fill=False, edgecolor=ring_col, lw=1.6, ls="--"))
            obs = ep["target_obs"]
            if obs:
                tag = f"T2 {obs['t2']:+.1f} | APP {obs['app']:.2f}"
            elif ep.get("ref_only"):
                tag = "ref plate (0.48\")"
            else:
                tag = "undetected"
            ax.text(
                6, 232, f"{ep['date']} ({ep['plate_num']})", color="#f3f4ef", fontsize=7.3,
                family="monospace", bbox=dict(facecolor="#0e1110", alpha=0.78, edgecolor="none", pad=2.0),
            )
            ax.text(
                6, 17, tag, color="#f6d598" if not is_fail else "#f7a8a6", fontsize=7.0,
                family="monospace", bbox=dict(facecolor="#0e1110", alpha=0.78, edgecolor="none", pad=2.0),
            )
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#c9cec4"); sp.set_linewidth(0.8)
            if row == 0:
                ax.set_title(f"{head}\n{sub}", color=INK, fontsize=8.8, fontweight="bold", pad=6, loc="left")

    axes[0, 0].set_ylabel("Epoch A", color=MUTED, fontsize=8.5, family="monospace", labelpad=6)
    axes[1, 0].set_ylabel("Epoch B", color=MUTED, fontsize=8.5, family="monospace", labelpad=6)
    fig.savefig(out_png, facecolor=SURFACE)
    plt.close(fig)


def render_og_card(cases_map: dict, out_png: Path) -> None:
    """Render 1200x630 Ledger OpenGraph social image with real U Tuc + HD 5980 blink cutouts."""
    fig = plt.figure(figsize=(12.0, 6.3), dpi=100)
    fig.patch.set_facecolor(PAPER)
    ax_bg = fig.add_axes([0, 0, 1, 1])
    ax_bg.set_facecolor(PAPER)
    ax_bg.axis("off")

    # Left typography column
    ax_bg.text(0.055, 0.88, "13FRAGMENTS  ·  RESEARCH", color=TRUTH, fontsize=12.5, fontweight="bold", family="monospace")
    ax_bg.text(0.055, 0.77, "Sorting Dust from Stars\non Century-Old\nGlass Plates", color=INK, fontsize=28.5, fontweight="bold", family="serif", va="top", linespacing=1.18)
    ax_bg.text(0.055, 0.43, "A 481 KB zero-pixel model cuts flaws 72%–77% beyond\nAPPLAUSE DR4 on two unseen observatories and keeps\n151 of 158 historical variable-star epochs on 1 CPU core.", color=INK_SOFT, fontsize=13.2, va="top", linespacing=1.42)

    # Bottom stat pills
    stats = [("72–77%", "fewer flaws (sealed)"), ("24 / 24", "unseen field wins"), ("16,747/s", "1 CPU core, no FITS")]
    for i, (v, k) in enumerate(stats):
        x0 = 0.055 + i * 0.165
        ax_bg.add_patch(Rectangle((x0, 0.07), 0.15, 0.145, facecolor=SURFACE, edgecolor=RULE, lw=1.2))
        ax_bg.text(x0 + 0.012, 0.162, v, color=MODEL if i == 0 else INK, fontsize=16.5, fontweight="bold", family="monospace")
        ax_bg.text(x0 + 0.012, 0.098, k, color=MUTED, fontsize=9.5)

    # Right 2x2 real glass plate grid (U Tuc & GS05117 Dust Flaw)
    right_cases = [("u-tuc", "U Tuc (Mira, 4.5 mag)"), ("flaw-caught-t2", "GS05117 Dust Flaw (T2 caught)")]
    for r, (cid, lbl) in enumerate(right_cases):
        c = cases_map[cid]
        ia, ib = c["default_pair"]
        tx, ty = c["target_xy"]
        y_bot = 0.52 if r == 0 else 0.09
        ax_bg.text(0.575, y_bot + 0.365, lbl, color=INK, fontsize=11.5, fontweight="bold", family="sans-serif")
        for j, idx in enumerate((ia, ib)):
            ep = c["epochs"][idx]
            ax = fig.add_axes([0.575 + j * 0.198, y_bot, 0.185, 0.35])
            im = Image.open(SPACE / ep["image"])
            ax.imshow(im, cmap="gray", vmin=0, vmax=255)
            ax.add_patch(Circle((tx, ty), 16, fill=False, edgecolor="#e2a84b", lw=1.8, ls="--"))
            ax.text(6, 230, ep["date"], color="#f3f4ef", fontsize=8.5, family="monospace",
                    bbox=dict(facecolor="#0e1110", alpha=0.8, edgecolor="none", pad=2.0))
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(INK); sp.set_linewidth(1.0)

    fig.savefig(out_png, facecolor=PAPER)
    plt.close(fig)


def build_svg_sealed_flaws() -> str:
    """Figure 1: Matched-90% flaw pass rate across all 5 sealed confirmation splits (APPLAUSE vs Pixel CNN vs T2)."""
    rows = [
        ("Bamberg South (Confirm A, 11 fields)", 51.48, 5.51, 13.36, "Pixel CNN: 5.5% (-89%)", True),
        ("Hamburg 110/111 (Confirm C, 7 fields)", 69.00, 70.10, 38.50, "Pixel CNN failed (70.1%)", False),
        ("Tartu 301 — all 12 sealed fields", 53.21, None, 14.77, "T2 tabular: 14.8% (-72%)", False),
        ("Tartu 301 — 5 pure native fields", 58.30, None, 9.60, "T2 tabular: 9.6% (-84%)", False),
        ("Tautenburg 401 — 12 5-strip fields", 43.15, None, 9.95, "T2 tabular: 10.0% (-77%)", False),
    ]
    W, H = 800, 290
    x0, x1 = 270, 745
    xof = lambda v: x0 + (v / 80.0) * (x1 - x0)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="-8 -8 {W + 16} {H + 16}" font-family=\'"IBM Plex Mono", ui-monospace, Menlo, monospace\' role="img" aria-labelledby="f1-t f1-d">',
        '<title id="f1-t">Flaw pass rate at matched 90% star recall across five sealed observatory splits</title>',
        '<desc id="f1-d">Comparing APPLAUSE DR4, Bamberg pixel CNN, and zero-pixel tabular models across sealed Bamberg, Hamburg, Tartu, and Tautenburg tests. The pixel CNN leads on Bamberg (5.5%) but collapses to 70.1% on Hamburg, while the zero-pixel tabular model cuts flaws 72% to 84% on unseen Tartu and Tautenburg.</desc>',
        # Legend row
        '<circle cx="270" cy="12" r="5" fill="#2f3e4c"/><text x="280" y="16" font-size="11.5" fill="#39403a" font-family=\'"IBM Plex Sans",sans-serif\'>APPLAUSE DR4</text>',
        '<circle cx="400" cy="12" r="5" fill="#a3292b"/><text x="410" y="16" font-size="11.5" fill="#39403a" font-family=\'"IBM Plex Sans",sans-serif\'>Bamberg Pixel CNN</text>',
        '<circle cx="565" cy="12" r="5.5" fill="#2c5d8a"/><text x="576" y="16" font-size="11.5" fill="#141815" font-weight="600" font-family=\'"IBM Plex Sans",sans-serif\'>Zero-Pixel Tabular (T2 / local-PSF)</text>',
    ]
    for tick in (0, 20, 40, 60, 80):
        tx = xof(tick)
        parts.append(f'<line x1="{tx:.1f}" y1="36" x2="{tx:.1f}" y2="256" stroke="{RULE}" stroke-width="1"/>')
        parts.append(f'<text x="{tx:.1f}" y="274" font-size="11" fill="{MUTED}" text-anchor="middle">{tick}%</text>')
    parts.append(f'<text x="{(x0+x1)/2:.1f}" y="289" font-size="11" fill="{MUTED}" text-anchor="middle" font-family=\'"IBM Plex Sans",sans-serif\'>Flaws passed at matched 90% star recall (lower is better)</text>')

    for i, (lbl, app, cnn, tab, note, is_bam) in enumerate(rows):
        y = 58 + i * 44
        parts.append(f'<text x="{x0 - 12}" y="{y + 4}" font-size="12" fill="{INK}" text-anchor="end" font-family=\'"IBM Plex Sans",sans-serif\'>{lbl}</text>')
        best_x = xof(min(v for v in (cnn, tab) if v is not None))
        app_x = xof(app)
        parts.append(f'<line x1="{best_x:.1f}" y1="{y}" x2="{app_x:.1f}" y2="{y}" stroke="#cdd1c5" stroke-width="4" stroke-linecap="round"/>')
        # APPLAUSE dot
        parts.append(f'<circle cx="{app_x:.1f}" cy="{y}" r="5.5" fill="{SLATE}"/>')
        if cnn is not None and not is_bam:
            parts.append(f'<text x="{app_x - 8:.1f}" y="{y + 18}" font-size="11" fill="{MUTED}" text-anchor="end">{app:.1f}%</text>')
        else:
            parts.append(f'<text x="{app_x + 9:.1f}" y="{y + 4}" font-size="11" fill="{MUTED}">{app:.1f}%</text>')
        # CNN dot if present
        if cnn is not None:
            cx = xof(cnn)
            parts.append(f'<circle cx="{cx:.1f}" cy="{y}" r="5.5" fill="{WARN}"/>')
            dx = -10 if cnn < app else 10
            anc = "end" if cnn < app else "start"
            dy = -6 if not is_bam else 4
            parts.append(f'<text x="{cx + dx:.1f}" y="{y + dy}" font-size="11" fill="{WARN}" text-anchor="{anc}">{cnn:.1f}%</text>')
        # Tabular dot
        tx = xof(tab)
        parts.append(f'<circle cx="{tx:.1f}" cy="{y}" r="6" fill="{MODEL}" stroke="{SURFACE}" stroke-width="1.2"/>')
        t_dy = -10 if is_bam else 4
        t_dx = 0 if is_bam else -10
        t_anc = "middle" if is_bam else "end"
        parts.append(f'<text x="{tx + t_dx:.1f}" y="{y + t_dy}" font-size="11.5" font-weight="600" fill="{MODEL}" text-anchor="{t_anc}">{tab:.1f}%</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def build_svg_deployed_tradeoff() -> str:
    """Figure 2: Deployed zero-label star recall vs flaw pass rate on sealed Tartu (301) and Tautenburg (401)."""
    W, H = 800, 290
    panels = [
        ("301 Tartu (42 sealed plates)", 58, 365, [
            ("APPLAUSE ≥ 0.90", 39.9, 83.9, SLATE, 0, -12, "middle"),
            ("T0 raw-unit (collapsed)", 4.8, 49.1, WARN, 10, 4, "start"),
            ("T2 high-precision", 14.5, 89.7, TRUTH, 0, 20, "middle"),
            ("T2 recall-safe", 24.1, 92.5, MODEL, 10, -8, "start"),
        ]),
        ("401 Tautenburg 2m (48 5-strip plates)", 448, 755, [
            ("APPLAUSE ≥ 0.90", 48.8, 94.8, SLATE, -10, 18, "end"),
            ("T0 raw-unit (collapsed)", 6.3, 61.6, WARN, 10, 4, "start"),
            ("T2 high-precision", 14.6, 94.9, TRUTH, 0, 20, "middle"),
            ("T2 recall-safe", 22.6, 98.1, MODEL, 10, -6, "start"),
        ]),
    ]
    y0, y1 = 242, 46
    yof = lambda star: y0 - ((star - 45.0) / 57.0) * (y0 - y1)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="-8 -8 {W + 16} {H + 16}" font-family=\'"IBM Plex Mono", ui-monospace, Menlo, monospace\' role="img" aria-labelledby="f2-t f2-d">',
        '<title id="f2-t">Zero-label deployed operating points on sealed Tartu and Tautenburg archives</title>',
        '<desc id="f2-d">Two scatter plots showing flaw pass rate on the horizontal axis and star retention on the vertical axis. On both sealed archives, T2 high-precision and T2 recall-safe sit strictly up and left of APPLAUSE 0.90, while raw-unit T0 drops to 49% and 62% star retention.</desc>',
    ]
    for title, px0, px1, pts in panels:
        xof = lambda fl: px0 + (fl / 56.0) * (px1 - px0)
        parts.append(f'<text x="{px0}" y="22" font-size="12.5" font-weight="600" fill="{INK}" font-family=\'"IBM Plex Sans",sans-serif\'>{title}</text>')
        for yt in (50, 65, 80, 95):
            yy = yof(yt)
            parts.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px1}" y2="{yy:.1f}" stroke="{RULE}" stroke-width="1"/>')
            parts.append(f'<text x="{px0 - 8}" y="{yy + 4:.1f}" font-size="10.5" fill="{MUTED}" text-anchor="end">{yt}%</text>')
        for xt in (0, 15, 30, 45):
            xx = xof(xt)
            parts.append(f'<line x1="{xx:.1f}" y1="{y1}" x2="{xx:.1f}" y2="{y0}" stroke="{RULE}" stroke-width="1"/>')
            parts.append(f'<text x="{xx:.1f}" y="{y0 + 16}" font-size="10.5" fill="{MUTED}" text-anchor="middle">{xt}%</text>')
        parts.append(f'<text x="{(px0+px1)/2:.1f}" y="{y0 + 34}" font-size="10.5" fill="{MUTED}" text-anchor="middle" font-family=\'"IBM Plex Sans",sans-serif\'>Flaw pass rate (lower better)</text>')

        # Subtle arrow from APPLAUSE to T2 recall-safe
        ax, ay = xof(pts[0][1]), yof(pts[0][2])
        bx, by = xof(pts[3][1]), yof(pts[3][2])
        parts.append(f'<line x1="{ax:.1f}" y1="{ay:.1f}" x2="{bx:.1f}" y2="{by:.1f}" stroke="#b9c9d8" stroke-width="1.8" stroke-dasharray="4 3"/>')

        for name, fl, st, col, dx, dy, anc in pts:
            cx, cy = xof(fl), yof(st)
            parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6" fill="{col}" stroke="{SURFACE}" stroke-width="1.3"/>')
            parts.append(f'<text x="{cx + dx:.1f}" y="{cy + dy:.1f}" font-size="10.5" font-weight="600" fill="{col}" text-anchor="{anc}" font-family=\'"IBM Plex Sans",sans-serif\'>{name}</text>')

    parts.append(f'<text x="12" y="{(y0+y1)/2:.1f}" font-size="10.5" fill="{MUTED}" text-anchor="middle" transform="rotate(-90 12 {(y0+y1)/2:.1f})" font-family=\'"IBM Plex Sans",sans-serif\'>Star retention (higher better)</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def build_svg_open_queue() -> str:
    """Figure 3: Decomposition of 473,789 deep 102 OPEN survivors + Queue B workload collapse (17,500 -> 505)."""
    W, H = 800, 250
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="-8 -8 {W + 16} {H + 16}" font-family=\'"IBM Plex Mono", ui-monospace, Menlo, monospace\' role="img" aria-labelledby="f3-t f3-d">',
        '<title id="f3-t">What was inside the 473,789 deep Hamburg Schmidt OPEN survivors and how Queue B shrank the queue</title>',
        '<desc id="f3-d">Top bar shows 95.58% of 102 OPEN survivors are genuine Gaia DR3 stars, 2.75% faint grain noise, 1.14% blends or halos, and 0.42% repeating uncatalogued stars. Bottom bars show mean uncatalogued candidates per plate dropping from 17,500 to 505 (-97.1%).</desc>',
        f'<text x="0" y="16" font-size="12.5" font-weight="600" fill="{INK}" font-family=\'"IBM Plex Sans",sans-serif\'>1. Composition of all 473,789 surviving OPEN detections on 28 deep Hamburg Schmidt plates</text>',
    ]
    # Stacked horizontal bar (width 780)
    bar_x, bar_y, bar_w, bar_h = 0, 28, 780, 30
    segs = [
        (0.9558, TRUTH, "95.58% Gaia DR3 stars (452,849) — routed to Queue A"),
        (0.0275, "#b7beb4", "2.75% faint tail"),
        (0.0114, "#d49b3e", "1.14% blends/halos"),
        (0.0053, MODEL, "0.42% sub-Gaia repeaters (94.3% PS1)"),
    ]
    cur = bar_x
    for frac, col, _ in segs:
        sw = max(frac * bar_w, 3.0)
        parts.append(f'<rect x="{cur:.1f}" y="{bar_y}" width="{sw:.1f}" height="{bar_h}" fill="{col}"/>')
        cur += sw
    parts.append(f'<text x="12" y="{bar_y + 19}" font-size="11.5" font-weight="600" fill="#ffffff" font-family=\'"IBM Plex Sans",sans-serif\'>95.58% genuine Gaia DR3 stars (452,849) — routed to Queue A</text>')
    # Compact callout row underneath stacked bar
    parts.append(f'<rect x="0" y="68" width="10" height="10" fill="#b7beb4"/><text x="15" y="77" font-size="11" fill="{INK_SOFT}" font-family=\'"IBM Plex Sans",sans-serif\'>2.75% faint noise past mag_comp (22.9% PS1)</text>')
    parts.append(f'<rect x="308" y="68" width="10" height="10" fill="#d49b3e"/><text x="323" y="77" font-size="11" fill="{INK_SOFT}" font-family=\'"IBM Plex Sans",sans-serif\'>1.14% blends &amp; halos</text>')
    parts.append(f'<rect x="480" y="68" width="10" height="10" fill="{MODEL}"/><text x="495" y="77" font-size="11" fill="{INK_SOFT}" font-family=\'"IBM Plex Sans",sans-serif\'>0.42% sub-Gaia repeaters (94.3% PS1)</text>')

    # Bottom panel: workload reduction bars
    parts.append(f'<text x="0" y="114" font-size="12.5" font-weight="600" fill="{INK}" font-family=\'"IBM Plex Sans",sans-serif\'>2. Mean uncatalogued candidates per plate on deep Hamburg Schmidt (102)</text>')
    bars = [
        ("Raw T2 recall-safe (FLAW + OPEN)", 17500.3, "#9aa39d"),
        ("Raw APPLAUSE >= 0.90 (FLAW + OPEN)", 13879.9, SLATE),
        ("Zero-pixel Queue B (B1 + B2)", 505.3, MODEL),
    ]
    bx0, bx_max = 265, 680
    for i, (lbl, val, col) in enumerate(bars):
        y = 132 + i * 36
        bw = max((val / 18000.0) * (bx_max - bx0), 12.0)
        parts.append(f'<text x="{bx0 - 12}" y="{y + 16}" font-size="11.5" fill="{INK}" text-anchor="end" font-family=\'"IBM Plex Sans",sans-serif\'>{lbl}</text>')
        parts.append(f'<rect x="{bx0}" y="{y}" width="{bw:.1f}" height="22" rx="3" fill="{col}"/>')
        extra = "  (-97.11% vs raw T2)" if i == 2 else ""
        parts.append(f'<text x="{bx0 + bw + 8:.1f}" y="{y + 15}" font-size="11.5" font-weight="600" fill="{MODEL if i == 2 else INK_SOFT}">{val:,.1f}/plate{extra}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    BLOG_DIR.mkdir(parents=True, exist_ok=True)
    SCRATCH.mkdir(parents=True, exist_ok=True)

    payload = json.loads((SPACE / "data" / "cases.json").read_text())
    cases_map = {c["id"]: c for c in payload["cases"]}
    # Integrity check: every image exists
    for c in payload["cases"]:
        for ep in c["epochs"]:
            p = SPACE / ep["image"]
            assert p.exists() and p.stat().st_size > 1000, f"Missing/empty cutout: {p}"

    hero_picks = [
        ("u-tuc", "U Tuc (Bamberg)", "Mira · 4.5 mag · T2 5/5"),
        ("hd-5980", "HD 5980 (SMC)", "LBV · rescued 1968"),
        ("nsv-6878", "NSV 6878 (106 AG)", "Flat-clipped · T2 3/3"),
        ("flaw-caught-t2", "GS05117 Dust Flaw", "APP 1.00 · T2 rejected"),
    ]
    render_plate_panels(cases_map, hero_picks, BLOG_DIR / "fig-hero-plates.png")

    fail_picks = [
        ("rs-hyi", "RS Hyi (Bamberg)", "Mira · 4.3 mag · #58/22k"),
        ("kx-cas", "KX Cas (102 GS)", "T2 4/4 vs APP 2/4 · #197/205k"),
        ("v1111-cep", "V1111 Cep (Miss)", "Blended double · T2 0/4"),
        ("flaw-fooled-t2", "GS05117 Pinhole (FP)", "Round defect · T2 +2.75"),
    ]
    render_plate_panels(cases_map, fail_picks, BLOG_DIR / "fig-vsx-failures.png")
    render_og_card(cases_map, BLOG_DIR / "og-image.png")

    # Write SVGs both standalone (for inspection) and into a JSON snippet bundle for HTML embedding
    svgs = {
        "fig_sealed_flaws": build_svg_sealed_flaws(),
        "fig_deployed_tradeoff": build_svg_deployed_tradeoff(),
        "fig_open_queue": build_svg_open_queue(),
    }
    for k, s in svgs.items():
        (SCRATCH / f"{k}.svg").write_text(s)
    (SCRATCH / "blog_svgs.json").write_text(json.dumps(svgs, indent=1))
    print("Generated blog PNGs + OG card + 3 Ledger SVGs cleanly.")


if __name__ == "__main__":
    main()

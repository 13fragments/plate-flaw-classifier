"""Generate real glass-plate PNG panels, OpenGraph card, and all 7 Ledger-palette SVGs for the blog post.

Outputs PNG assets into /home/chris/source/13fweb/dist/blog/glass-plate-flaws/ and writes SVG bundle
+ rasterized SVG previews into scratch for visual inspection. Every chart reads saved JSON outputs.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from PIL import Image

from render_blog_svgs import build_all_svgs

ROOT = Path(__file__).resolve().parent.parent
SPACE = ROOT / "space"
BLOG_DIR = Path("/home/chris/source/13fweb/dist/blog/glass-plate-flaws")
SCRATCH = Path("/home/chris/.gemini/antigravity-cli/brain/ded08dc6-8d85-477b-99fe-e9d6effbdc83/scratch")

PAPER = "#f3f4ef"
SURFACE = "#fdfdfb"
INK = "#141815"
INK_SOFT = "#39403a"
MUTED = "#5b635c"
RULE = "#dde0d6"
TRUTH = "#25604c"
MODEL = "#2c5d8a"


def render_plate_panels(cases_map: dict, picks: list[tuple[str, str, str]], out_png: Path) -> None:
    """Render a clean 4-column (2 rows: Epoch A / Epoch B) real glass-plate comparison grid."""
    n = len(picks)
    fig, axes = plt.subplots(2, n, figsize=(10.2, 5.55), dpi=180)
    fig.patch.set_facecolor(SURFACE)
    plt.subplots_adjust(left=0.045, right=0.985, top=0.86, bottom=0.045, wspace=0.10, hspace=0.13)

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
                tag = "ref plate (uncal.)"
            else:
                tag = "no catalog match"
            ax.text(
                6, 232, f"{ep['date']} ({ep['plate_num']})", color="#f3f4ef", fontsize=7.2,
                family="monospace", bbox=dict(facecolor="#0e1110", alpha=0.80, edgecolor="none", pad=2.0),
            )
            ax.text(
                6, 17, tag, color="#f6d598" if not is_fail else "#f7a8a6", fontsize=7.0,
                family="monospace", bbox=dict(facecolor="#0e1110", alpha=0.80, edgecolor="none", pad=2.0),
            )
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#c9cec4"); sp.set_linewidth(0.8)
            if row == 0:
                ax.set_title(f"{head}\n{sub}", color=INK, fontsize=8.6, fontweight="bold", pad=6, loc="left")

    axes[0, 0].set_ylabel("Epoch A", color=MUTED, fontsize=8.5, family="monospace", labelpad=6)
    axes[1, 0].set_ylabel("Epoch B", color=MUTED, fontsize=8.5, family="monospace", labelpad=6)
    fig.savefig(out_png, facecolor=SURFACE)
    plt.close(fig)


def render_og_card(cases_map: dict, out_png: Path) -> None:
    """Render 1200x630 Ledger OpenGraph card with real U Tuc + GS05117 cutouts."""
    fig = plt.figure(figsize=(12.0, 6.3), dpi=100)
    fig.patch.set_facecolor(PAPER)
    ax_bg = fig.add_axes([0, 0, 1, 1])
    ax_bg.set_facecolor(PAPER)
    ax_bg.axis("off")

    ax_bg.text(0.055, 0.88, "13FRAGMENTS  ·  RESEARCH", color=TRUTH, fontsize=12.5, fontweight="bold", family="monospace")
    ax_bg.text(0.055, 0.77, "Sorting Dust from Stars\non Century-Old\nGlass Plates", color=INK, fontsize=28.5, fontweight="bold", family="serif", va="top", linespacing=1.18)
    ax_bg.text(0.055, 0.43, "At matched 90% star retention, a 481 KiB zero-pixel\nmodel cuts labeled flaws 72% at Tartu and 77% at\nTautenburg, and runs at 16,747 detections/s on 1 CPU core.", color=INK_SOFT, fontsize=13.0, va="top", linespacing=1.42)

    stats = [("72–77%", "fewer flaws @90%"), ("24 / 24", "sealed field wins"), ("16,747/s", "1 CPU core, no FITS")]
    for i, (v, k) in enumerate(stats):
        x0 = 0.055 + i * 0.165
        ax_bg.add_patch(Rectangle((x0, 0.07), 0.15, 0.145, facecolor=SURFACE, edgecolor=RULE, lw=1.2))
        ax_bg.text(x0 + 0.012, 0.162, v, color=MODEL if i == 0 else INK, fontsize=16.5, fontweight="bold", family="monospace")
        ax_bg.text(x0 + 0.012, 0.098, k, color=MUTED, fontsize=9.5)

    right_cases = [("u-tuc", "U Tuc (Bamberg Mira, 1966 vs 1963)"), ("flaw-caught-t2", "GS05117 Suspected Artifact (T2 rejected)")]
    for r, (cid, lbl) in enumerate(right_cases):
        c = cases_map[cid]
        ia, ib = c["default_pair"]
        tx, ty = c["target_xy"]
        y_bot = 0.52 if r == 0 else 0.09
        ax_bg.text(0.575, y_bot + 0.365, lbl, color=INK, fontsize=11.0, fontweight="bold", family="sans-serif")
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


def main() -> None:
    BLOG_DIR.mkdir(parents=True, exist_ok=True)
    SCRATCH.mkdir(parents=True, exist_ok=True)

    payload = json.loads((SPACE / "data" / "cases.json").read_text())
    cases_map = {c["id"]: c for c in payload["cases"]}
    for c in payload["cases"]:
        for ep in c["epochs"]:
            p = SPACE / ep["image"]
            assert p.exists() and p.stat().st_size > 1000, f"Missing/empty cutout: {p}"

    # Hero shows both successes AND a documented failure upfront (Astra nice-to-have #3!)
    hero_picks = [
        ("rs-hyi", "RS Hyi (Bamberg)", "Mira · 4.30 instr. mag · T2 4/4"),
        ("kx-cas", "KX Cas (Hamburg 102)", "T2 4/4 vs APP 2/4 · #196/205k"),
        ("flaw-caught-t2", "GS05117 Suspected Artifact", "APP 1.00 · T2 rejected (-2.78)"),
        ("v1111-cep", "V1111 Cep (T2 Miss)", "0/4 T2 vs 4/4 APP · likely blend"),
    ]
    render_plate_panels(cases_map, hero_picks, BLOG_DIR / "fig-hero-plates.png")

    fail_picks = [
        ("u-tuc", "U Tuc (Bamberg)", "1966 vs 1963 (no match) · T2 5/5"),
        ("hd-5980", "HD 5980 (SMC)", "6/6 T2 · rescued 1968 epoch"),
        ("v1111-cep", "V1111 Cep (False Neg.)", "Suspected blend · T2 0/4"),
        ("flaw-fooled-t2", "GS05117 Suspected Artifact", "Compact spot · T2 +2.75"),
    ]
    render_plate_panels(cases_map, fail_picks, BLOG_DIR / "fig-vsx-failures.png")
    render_og_card(cases_map, BLOG_DIR / "og-image.png")

    svgs = build_all_svgs()
    for k, s in svgs.items():
        (SCRATCH / f"{k}.svg").write_text(s)
    (SCRATCH / "blog_svgs.json").write_text(json.dumps(svgs, indent=1))
    print(f"Generated 3 PNGs + {len(svgs)} Ledger SVGs cleanly.")


if __name__ == "__main__":
    main()

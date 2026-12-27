"""Render the two catalog comparisons from published aggregate results."""
from __future__ import annotations

import json

from render_blog_svgs import (
    ACCENT, ACCENT_TEXT, ACCENT_TINT, FRAME, INK, INK_SOFT, MUTED, RES, RULE, SANS, SURFACE_ALT, _svg_open,
)

ARCHIVES = (("301_tartu", "Tartu"), ("401_tautenburg", "Tautenburg"))


def key_numbers() -> str:
    result = json.loads((RES / "cycle2_confirm_301_401_eval.json").read_text())
    archives = [result[key]["all_fields"] for key, _ in ARCHIVES]
    reductions = [a["matched90_vs_applause"]["t2_multi"]["reduction_pct"] for a in archives]
    changes = [load_change(a["fixed_cutoff"]["applause_0.9"], a["unsupervised_upper_mode"]["t2_multi"]) for a in archives]
    stats = [
        (f"{r:.0f}%", f"fewer proxy flaws in {name} at matched 90% star retention", "#tab-sealed-rank")
        for r, (_, name) in zip(reductions, ARCHIVES)
    ] + [
        (f"{change:+.1f}%".replace("-", "−"), f"change in mean load in {name} with adaptive T2", "#fig-comparison")
        for change, (_, name) in zip(changes, ARCHIVES)
    ]
    return "".join(
        f'<a class="stat" href="{link}"><span class="v{" data-truth" if i < 2 else ""}">{number}</span>'
        f'<span class="k">{label}</span></a>' for i, (number, label, link) in enumerate(stats)
    )


def load_change(base, model):
    return 100 * (model["mean_ops_per_plate"] / base["mean_ops_per_plate"] - 1)


def archive_panel(archive: dict, key: str, name: str, adaptive: bool) -> str:
    fixed = archive["fixed_cutoff"]
    base = fixed["applause_0.9"]
    model = (archive["unsupervised_upper_mode"] if adaptive else fixed)["t2_multi"]
    mode = "adaptive" if adaptive else "fixed"
    ranking = archive["matched90_vs_applause"]["t2_multi"]
    delta = load_change(base, model)
    change = f"{delta:+.1f}%".replace("-", "−")
    parts = _svg_open(
        384, 462, f"comparison-{key}-{mode}",
        f"{name}, APPLAUSE and {mode} T2",
        f"At matched retention T2 passes {ranking['reduction_pct']:.2f}% fewer proxy flaws. "
        f"Without labels, {mode} T2 changes mean candidate load by {change} relative to APPLAUSE at 0.90. "
        "Tables 2 and 3 give the underlying values.",
    )

    def text(x, y, label, size=12, color=INK, anchor="start", weight=400, mono=False):
        font = "" if mono else f" font-family='{SANS}'"
        parts.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-weight="{weight}" '
                     f'font-size="{size}" fill="{color}"{font}>{label}</text>')

    def pair(y, title, labels, values, maximum, fmt):
        text(0, y, title, 14, weight=600)
        for i, (label, value) in enumerate(zip(labels, values)):
            color = ACCENT_TEXT if i else INK_SOFT
            bar = ACCENT if i else "#858d82"
            row = y + 13 + i * 19
            text(0, row + 10, label, 13.5, color, weight=500)
            parts.append(f'<rect x="110" y="{row}" width="198" height="10" fill="{SURFACE_ALT}"/>')
            parts.append(f'<rect x="110" y="{row}" width="{198 * value / maximum:.2f}" height="10" fill="{bar}"/>')
            text(384, row + 10, f"{value:{fmt}}", 13.5, color, "end", 500, True)

    text(0, 20, name, 21, weight=600)
    text(384, 19, f'{base["n_plates"]} plates', 12, MUTED, "end", mono=True)
    parts.append(f'<path d="M0 33H384" stroke="{FRAME}"/>')
    pair(55, "Proxy flaws at 90% star retention", ("APPLAUSE", "T2"),
         (ranking["ref_fpr90"], ranking["fpr90"]), 1, ".2%")
    text(384, 55, f"−{ranking['reduction_pct']:.2f}%", 15, ACCENT_TEXT, "end", 600, True)
    parts.append(f'<rect x="0" y="130" width="384" height="32" fill="{ACCENT_TINT}"/>')
    text(9, 151, "WITHOUT TEST LABELS", 12.5, ACCENT_TEXT, weight=500, mono=True)
    text(375, 151, f"{mode.capitalize()} T2", 13, ACCENT_TEXT, "end", 600)
    names = ("APPLAUSE", f"T2 {mode}")
    pair(183, "Repeat stars kept", names, (base["star_keep"], model["star_keep"]), 1, ".2%")
    pair(251, "Proxy flaws passed", names, (base["flaw_fpr"], model["flaw_fpr"]), 1, ".2%")
    parts.append(f'<path d="M0 311H384" stroke="{RULE}"/>')
    pair(336, "Mean candidate rows per plate", names,
         (base["mean_ops_per_plate"], model["mean_ops_per_plate"]), 1600, ",.1f")
    text(384, 336, change, 15, INK, "end", 600, True)
    pair(406, "Candidate rows at the 95th percentile", names,
         (base["p95_ops_per_plate"], model["p95_ops_per_plate"]), 5000, ",.1f")
    parts.append("</svg>")
    return "\n".join(parts)


def comparison_figure() -> str:
    result = json.loads((RES / "cycle2_confirm_301_401_eval.json").read_text())
    options, charts = [], []
    for mode, label in (("adaptive", "Adaptive T2"), ("fixed", "Fixed T2")):
        adaptive = mode == "adaptive"
        options.append(
            f'<input type="radio" name="preset" id="preset-{mode}"{" checked" if adaptive else ""}>'
            f'<label for="preset-{mode}">{label}</label>'
        )
        panels = [archive_panel(result[key]["all_fields"], key, name, adaptive) for key, name in ARCHIVES]
        charts.append(f'<div class="archive-panels {mode}">{"".join(panels)}</div>')
    return f"""<figure id="fig-comparison">
      <div class="plate-label"><span class="chip">Figure 1</span>From ranking to the review list</div>
      <fieldset class="presets"><legend>Compare APPLAUSE with</legend>
        {''.join(options)}
        {''.join(charts)}
      </fieldset>
      <figcaption><span class="figlabel">Figure 1.</span> Switch between adaptive and fixed T2 to see how many repeat stars and candidate rows each rule keeps.
      The top bars stay fixed because we used labels to set both filters to about 90% star retention. Percentage bars run from 0 to 100%.
      The two archives share scales of 0–1,600 rows for the mean and 0–5,000 for the 95th percentile.
      The percentage beside the mean shows how much the candidate count changed from APPLAUSE at 0.90.</figcaption>
    </figure>"""

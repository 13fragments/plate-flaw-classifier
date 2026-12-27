"""Build /home/chris/source/13fweb/dist/blog/glass-plate-flaws/index.html in exact 13fragments house style.

Reads prose and tables directly from docs/research_post.md and SVGs from spike/render_blog_svgs.py so
markdown, charts, and web HTML stay 100% synchronized with the evidence ledger.
"""
from __future__ import annotations

import html
import re
from pathlib import Path

from render_blog_svgs import build_all_svgs

ROOT = Path(__file__).resolve().parent.parent
POST_MD = ROOT / "docs" / "research_post.md"
OUT_HTML = Path("/home/chris/source/13fweb/dist/blog/glass-plate-flaws/index.html")

SEC_IDS = {
    "1.0": "problem",
    "2.0": "bamberg",
    "3.0": "zero-pixel",
    "4.0": "sealed",
    "5.0": "stopped",
    "6.0": "variable-stars",
    "7.0": "two-queues",
    "8.0": "limits",
    "9.0": "use",
    "A.1": "disclosures",
    "A.2": "checks",
    "A.3": "numbers",
    "A.4": "sources",
}


def inline_md(text: str) -> str:
    """Convert minimal markdown inline syntax (code, bold, links, citations) to safe HTML."""
    tokens: list[str] = []

    def stash(raw_html: str) -> str:
        idx = len(tokens)
        tokens.append(raw_html)
        return f"\x00T{idx}\x00"

    # Inline code first so brackets/asterisks inside code stay literal
    text = re.sub(r"`([^`]+)`", lambda m: stash(f"<code>{html.escape(m.group(1))}</code>"), text)
    # Markdown links
    text = re.sub(
        r"\[([^\]]+)\]\((https?://[^)]+)\)",
        lambda m: stash(f'<a href="{html.escape(m.group(2), quote=True)}">{html.escape(m.group(1))}</a>'),
        text,
    )
    # Bold
    text = re.sub(r"\*\*([^*]+)\*\*", lambda m: stash(f"<strong>{html.escape(m.group(1))}</strong>"), text)
    # Bare URLs (in sources)
    text = re.sub(
        r"(https?://[^\s<>]+)",
        lambda m: stash(f'<a href="{html.escape(m.group(1), quote=True)}">{html.escape(m.group(1).replace("https://", ""))}</a>'),
        text,
    )
    # Inline numeric citations like " [1]" -> house span.cite
    text = re.sub(
        r" \[(\d+)\]",
        lambda m: stash(f'&nbsp;<span class="cite">[<a href="#ref-{m.group(1)}">{m.group(1)}</a>]</span>'),
        text,
    )
    escaped = html.escape(text)
    for idx in range(len(tokens) - 1, -1, -1):
        escaped = escaped.replace(f"\x00T{idx}\x00", tokens[idx])
    assert "\x00" not in escaped, f"Unrestored inline_md placeholder in: {escaped[:120]!r}"
    return escaped


def render_md_table(lines: list[str], extra_cls: str = "data slices", details_summary: str | None = None,
                    fig_id: str | None = None, chip: str | None = None, caption: str | None = None) -> str:
    """Render a GFM table into 13fragments .table-wrap HTML (optionally wrapped in figure or details)."""
    hdr = [c.strip() for c in lines[0].strip().strip("|").split("|")]
    align_raw = [c.strip() for c in lines[1].strip().strip("|").split("|")]
    aligns = ["r" if a.endswith(":") and not a.startswith(":") else "" for a in align_raw]
    body_rows = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in lines[2:]]

    th_html = "".join(f'<th{" class=\"r\"" if aligns[i] == "r" else ""}>{inline_md(c)}</th>' for i, c in enumerate(hdr))
    tr_list = []
    for row in body_rows:
        tds = "".join(f'<td{" class=\"r\"" if i < len(aligns) and aligns[i] == "r" else ""}>{inline_md(c)}</td>' for i, c in enumerate(row))
        tr_list.append(f"<tr>{tds}</tr>")
    tbl = f'<div class="table-wrap"><table class="{extra_cls}"><thead><tr>{th_html}</tr></thead><tbody>{"".join(tr_list)}</tbody></table></div>'

    if details_summary:
        return f"<details><summary>{html.escape(details_summary)}</summary>{tbl}</details>"
    if fig_id and chip and caption:
        return (
            f'<figure id="{fig_id}"><div class="plate-label"><span class="chip">{html.escape(chip)}</span>'
            f'<span>{html.escape(caption.split(".")[0])}</span></div>{tbl}'
            f'<figcaption><span class="figlabel">{html.escape(chip)}.</span> {inline_md(caption)}</figcaption></figure>'
        )
    return tbl


def svg_figure(fig_id: str, chip: str, title: str, svg_xml: str, caption: str) -> str:
    return (
        f'<figure id="{fig_id}">'
        f'<div class="plate-label"><span class="chip">{html.escape(chip)}</span><span>{html.escape(title)}</span></div>'
        f'<div class="plot">{svg_xml}</div>'
        f'<p class="swipe">Scroll sideways to see the whole chart.</p>'
        f'<figcaption><span class="figlabel">{html.escape(chip)}.</span> {inline_md(caption)}</figcaption>'
        f"</figure>"
    )


def img_figure(fig_id: str, chip: str, title: str, src: str, alt: str, w: int, h: int, caption: str) -> str:
    return (
        f'<figure id="{fig_id}">'
        f'<div class="plate-label"><span class="chip">{html.escape(chip)}</span><span>{html.escape(title)}</span></div>'
        f'<img src="{src}" width="{w}" height="{h}" loading="lazy" decoding="async" alt="{html.escape(alt, quote=True)}">'
        f'<figcaption><span class="figlabel">{html.escape(chip)}.</span> {inline_md(caption)}</figcaption>'
        f"</figure>"
    )


def parse_sections(md: str) -> tuple[str, list[str], dict[str, tuple[str, list[str]]]]:
    """Split markdown into H1 title, intro paragraphs, and ordered dict of {num: (heading, blocks)}."""
    lines = md.splitlines()
    title = lines[0].lstrip("# ").strip()
    sections: dict[str, tuple[str, list[str]]] = {}
    intro: list[str] = []
    cur_key: str | None = None
    cur_lines: list[str] = []

    def flush() -> None:
        nonlocal cur_lines
        if cur_key is None:
            intro.extend(cur_lines)
        else:
            sections[cur_key] = (sections[cur_key][0], list(cur_lines))
        cur_lines = []

    for ln in lines[1:]:
        m = re.match(r"^##\s+((?:\d+\.\d+|A\.\d+))\s+(.+)$", ln)
        if m:
            flush()
            cur_key = m.group(1)
            sections[cur_key] = (m.group(2).strip(), [])
        else:
            cur_lines.append(ln)
    flush()
    return title, intro, sections


def blocks_from_lines(lines: list[str]) -> list[tuple[str, list[str]]]:
    """Group section lines into ('p'|'ul'|'ol'|'table'|'code', lines) blocks."""
    blocks: list[tuple[str, list[str]]] = []
    i, n = 0, len(lines)
    while i < n:
        ln = lines[i]
        if not ln.strip():
            i += 1
            continue
        if ln.startswith("```"):
            buf = []
            i += 1
            while i < n and not lines[i].startswith("```"):
                buf.append(lines[i])
                i += 1
            i += 1
            blocks.append(("code", buf))
        elif ln.lstrip().startswith("|"):
            buf = []
            while i < n and lines[i].lstrip().startswith("|"):
                buf.append(lines[i])
                i += 1
            blocks.append(("table", buf))
        elif ln.startswith("- "):
            buf = []
            while i < n and lines[i].startswith("- "):
                buf.append(lines[i][2:].strip())
                i += 1
            blocks.append(("ul", buf))
        elif re.match(r"^\d+\.\s+", ln):
            buf = []
            while i < n and re.match(r"^\d+\.\s+", lines[i]):
                buf.append(re.sub(r"^\d+\.\s+", "", lines[i]).strip())
                i += 1
            blocks.append(("ol", buf))
        else:
            buf = [ln.strip()]
            i += 1
            while i < n and lines[i].strip() and not lines[i].startswith(("#", "- ", "```", "|")) and not re.match(r"^\d+\.\s+", lines[i]):
                buf.append(lines[i].strip())
                i += 1
            blocks.append(("p", [" ".join(buf)]))
    return blocks


def render_section_body(sec_num: str, lines: list[str], svgs: dict[str, str]) -> str:
    blocks = blocks_from_lines(lines)
    out: list[str] = []
    table_seen = 0
    para_seen = 0

    if sec_num == "A.4":
        for kind, content in blocks:
            if kind == "p":
                out.append(f'<p class="note">{inline_md(content[0])}</p>')
            elif kind == "ol":
                items = "".join(
                    f'<span id="ref-{idx}">[{idx}]</span><span>{inline_md(it)}</span>'
                    for idx, it in enumerate(content, 1)
                )
                out.append(f'<div class="refs">{items}</div>')
        return "\n      ".join(out)

    for kind, content in blocks:
        if kind == "p":
            para_seen += 1
            out.append(f"<p>{inline_md(content[0])}</p>")
            # Place visual figures right where the reader needs them
            if sec_num == "2.0" and para_seen == 3:
                out.append(svg_figure(
                    "fig-bamberg-ab", "Figure 1",
                    "Sealed Bamberg Confirmation A across 11 fields and Confirmation B asteroid retention",
                    svgs["fig_bamberg_ab"],
                    "Left: labeled flaw pass rates across all 11 sealed Bamberg fields (plate-aware CNN improves every field over both baselines). Right: retention across 473 observations of 194 sealed asteroids by predicted trail length; the primary <1.5 px noninferiority gate failed (-10.3 pp lower CI on n = 40), while retention holds near 92% below 5 px and drops on longer streaks.",
                ))
            elif sec_num == "3.0" and para_seen == 2:
                out.append(svg_figure(
                    "fig-pipeline", "Figure 2",
                    "How the zero-pixel tabular classifier scores a plate without FITS scans",
                    svgs["fig_pipeline"],
                    "Five stages from APPLAUSE DR4 SExtractor columns to unsupervised clean-star anchors, 64 dimensionless plate-relative features, a 481 KiB ONNX tree ensemble, and two zero-label operating modes.",
                ))
            elif sec_num == "3.0" and para_seen == 4:
                out.append(svg_figure(
                    "fig-observatories", "Figure 3",
                    "Flaw pass rate at matched 90% star retention across four observatories",
                    svgs["fig_observatories"],
                    "Comparison of APPLAUSE DR4, the Bamberg pixel CNN, and zero-pixel tabular models across sealed Bamberg, sealed Hamburg 110/111, Cycle 2 development transfer archives, and single-use sealed Tartu and Tautenburg archives.",
                ))
            elif sec_num == "6.0" and para_seen == 2:
                out.append(svg_figure(
                    "fig-vsx-waffle", "Figure 5",
                    "Variable-star recovery funnel and 158-epoch outcome grid on development plates",
                    svgs["fig_vsx_waffle"],
                    "Top: full funnel from 557 footprint crossings of 435 VSX stars to 158 SExtractor detections, 151 retained by T2 recall-safe, and 150 routed to Queue A. Bottom: each square is one detected epoch, highlighting the four clustered V1111 Cep misses with white dots.",
                ))
            elif sec_num == "6.0" and para_seen == 5:
                out.append(img_figure(
                    "fig-vsx-failures", "Figure 6",
                    "Real glass-plate successes and failure modes across Bamberg and Hamburg",
                    "/blog/glass-plate-flaws/fig-vsx-failures.png",
                    "Four two-epoch glass-plate comparisons: U Tuc variable star, HD 5980 in the Small Magellanic Cloud, V1111 Cep missed by T2 due to suspected blending, and a compact round suspected artifact on GS05117 passed by T2.",
                    1836, 999,
                    "Authorized development cutouts illustrating both rescues and errors. Left two columns: U Tuc (bright in 1966, undetected in the 1963 comparison catalog; 4.50 instrumental mag across five pilot epochs, T2 5/5) and HD 5980 (6/6 kept, rescuing a faint 1968 epoch). Right two columns: V1111 Cep (missed on all four epochs by T2, suspected blend) and a compact round suspected artifact on GS05117 that passed T2 at logit +2.75.",
                ))
            elif sec_num == "7.0" and para_seen == 5:
                out.append(svg_figure(
                    "fig-rank-strip", "Figure 8",
                    "Field-wide Queue A swing ranks for 42 ranked VSX stars (45-target denominator)",
                    svgs["fig_rank_strip"],
                    "42 of 45 detected VSX stars that entered Queue A plotted by un-tuned cross-epoch swing rank (V1111 Cep, V0614 Cep, and MGAB-V1317 did not enter Queue A and remain in the 45-target recall denominator). Ranks 1 to 10 contain zero targets and 66.1% flagged sources. Five of 45 targets fall inside rank 50 (four on Bamberg, NSV 6878 on archive 106), while dense archive 102 fields yield zero hits inside rank 100 (first hit KX Cas at rank 196 of 205,344).",
                ))
        elif kind == "ul":
            items = "".join(f"<li>{inline_md(it)}</li>" for it in content)
            out.append(f"<ul>{items}</ul>")
        elif kind == "code":
            out.append(f"<pre><code>{html.escape(chr(10).join(content))}</code></pre>")
        elif kind == "table":
            table_seen += 1
            if sec_num == "2.0":
                out.append(render_md_table(content, "data wide slices", details_summary="Show all sealed Bamberg Confirmation A and B numbers as a table"))
            elif sec_num == "4.0" and table_seen == 1:
                out.append(render_md_table(
                    content, "data slices", fig_id="tab-sealed-rank", chip="Table 2",
                    caption="Matched 90% star-retention flaw pass rates on single-use sealed Tartu and Tautenburg archives. T2 won all 24 sealed fields.",
                ))
            elif sec_num == "4.0" and table_seen == 2:
                out.append(svg_figure(
                    "fig-pareto", "Figure 4",
                    "Zero-label deployed star retention vs flaw pass rate on sealed Tartu and Tautenburg",
                    svgs["fig_pareto"],
                    "Operating points evaluated without any calibration labels on the unseen archives. Both T2 modes sit up and left of APPLAUSE >= 0.90, while raw-unit T0 collapses on star retention.",
                ))
                out.append(render_md_table(
                    content, "data slices", fig_id="tab-sealed-deploy", chip="Table 3",
                    caption="Zero-label deployed operating points on sealed Tartu (301) and Tautenburg (401). Total ops counts labeled flaws plus surviving OPEN detections per plate.",
                ))
            elif sec_num == "6.0":
                out.append(render_md_table(content, "data slices", details_summary="Show variable-star conditional retention by development archive"))
            elif sec_num == "7.0" and table_seen == 1:
                out.append(render_md_table(content, "data slices", details_summary="Show the Phase 1B OPEN bucket breakdown and MAST Pan-STARRS1 DR2 audit"))
            elif sec_num == "7.0" and table_seen == 2:
                out.append(svg_figure(
                    "fig-routing-workload", "Figure 7",
                    "Zero-pixel three-way routing and reconciled Hamburg Schmidt workload reduction",
                    svgs["fig_routing_workload"],
                    "Top: deterministic zero-pixel routing applied identically to T2 and APPLAUSE survivors. Bottom: reconciled 32-plate Hamburg Schmidt (102) mean candidates per plate on a log scale; T2 + Router cuts Queue B by 61.6% compared with APPLAUSE + Router.",
                ))
                out.append(render_md_table(
                    content, "data slices", fig_id="tab-workload", chip="Table 4",
                    caption="Reconciled candidate workload across authorized development archives under the identical Queue A/B/C router.",
                ))
            elif sec_num == "7.0" and table_seen == 3:
                out.append(render_md_table(content, "data wide slices", details_summary="Show the Queue A cross-epoch ranking breakdown as a table"))
            elif sec_num == "A.3":
                out.append(render_md_table(
                    content, "data slices", fig_id="tab-provenance", chip="Table 5",
                    caption="Source repository files and evaluation status for every group of numbers in this post.",
                ))
            else:
                out.append(render_md_table(content, "data slices"))

    return "\n      ".join(out)


def build_html() -> str:
    md = POST_MD.read_text()
    svgs = build_all_svgs()
    title, intro_lines, sections = parse_sections(md)

    # Extract intro paragraphs for clean dek
    intro_paras = [b[1][0] for b in blocks_from_lines(intro_lines) if b[0] == "p"]
    dek_html = (
        f'{inline_md(intro_paras[0])} '
        f'<mark>On two unseen observatories held out until final testing, our 481 KiB zero-pixel tabular model '
        f'cut labeled flaws at matched 90% star retention by 72.3% at Tartu and 77.0% at Tautenburg, '
        f'winning 24 of 24 sealed fields while running at 16,747 detections per second on one CPU core.</mark>'
    )

    glance_rows = [
        ("Bamberg pixel CNN (sealed)", "5.51% flaws at 90% star recall vs 51.48% APPLAUSE (11/11 fields); failed zero-shot on Hamburg (38.7% keep)", "#bamberg"),
        ("Bamberg asteroids (sealed)", "Primary <1.5 px gate failed (-10.26 pp lower CI on n = 40); supplementary <5 px held at 92.4%, streaks ≥8 px fell to 60.3%", "#bamberg"),
        ("Cross-archive tabular model", "481 KiB ONNX, 64 unit-free catalog features, zero FITS downloads, 16,747 det/s on 1 CPU core", "#zero-pixel"),
        ("Tartu & Tautenburg (sealed)", "72.3% and 77.0% fewer flaws at matched 90% star recall; 24/24 sealed fields won; zero-label deployment passed", "#sealed"),
        ("Trailed moving objects", "Stopped early on Bamberg (363 non-Gaia candidates/plate left even for ≥8 px streaks); sealed_confirm_360 untouched", "#stopped"),
        ("VSX variable stars (dev)", "151/158 detected epochs kept (95.6% vs 89.2% APPLAUSE, object-clustered CI -1.89 to +13.82 pp); 399 crossings undetected", "#variable-stars"),
        ("Two-queue routing (dev)", "Reconciled 32-plate archive 102 Queue B cut 61.6% vs APPLAUSE + Router (470.6 vs 1,225.7/pl); Queue A top 10 holds 0/45 targets", "#two-queues"),
        ("Blink Comparator & CLI", "Interactive 11-case Hugging Face Space and zero-mismatch standalone Python ranker (CC BY-NC 4.0)", "#use"),
    ]
    glance_trs = "".join(
        f'<tr><td>{html.escape(k)}</td><td>{html.escape(v)}</td><td class="r"><a href="{href}">{html.escape(href.lstrip("#"))}</a></td></tr>'
        for k, v, href in glance_rows
    )
    table_glance = (
        '<figure id="tab-glance" class="claim">'
        '<figcaption><span class="figlabel">Table 1.</span> The study at a glance. The last column links to the section with the details.</figcaption>'
        '<div class="table-wrap"><table class="data slices">'
        '<thead><tr><th>Item</th><th>Result</th><th class="r">See</th></tr></thead>'
        f"<tbody>{glance_trs}</tbody></table></div></figure>"
    )

    toc_items = "\n        ".join(
        f'<li><a href="#{SEC_IDS[num]}"><span class="num">{num}</span>{html.escape(hdr)}</a></li>'
        for num, (hdr, _) in sections.items()
    )

    main_sections_html = []
    app_sections_html = []
    for num, (hdr, sec_lines) in sections.items():
        sid = SEC_IDS[num]
        body = render_section_body(num, sec_lines, svgs)
        sec_html = f'    <section class="section" id="{sid}">\n      <h2><span class="num">{num}</span> &nbsp;{html.escape(hdr)}</h2>\n      {body}\n    </section>'
        if num.startswith("A."):
            app_sections_html.append(sec_html)
        else:
            main_sections_html.append(sec_html)

    desc = "Two small open-weight classifiers tested on single-use sealed astronomical glass plates across four observatories. A 481 KiB zero-pixel model cut flaws 72% to 77% at matched 90% star retention on Tartu and Tautenburg and kept 151 of 158 detected variable-star epochs on development plates."

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="color-scheme" content="light">
<title>Sorting Dust from Stars on Century-Old Glass Plates - 13fragments</title>
<meta name="description" content="{html.escape(desc, quote=True)}">
<meta name="author" content="13fragments">
<meta name="theme-color" content="#f3f4ef">
<link rel="canonical" href="https://13fragments.com/blog/glass-plate-flaws/">
<meta property="og:type" content="article">
<meta property="og:url" content="https://13fragments.com/blog/glass-plate-flaws/">
<meta property="og:title" content="Sorting Dust from Stars on Century-Old Glass Plates">
<meta property="og:description" content="{html.escape(desc, quote=True)}">
<meta property="og:image" content="https://13fragments.com/blog/glass-plate-flaws/og-image.png?v=2">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta property="og:image:alt" content="Sorting Dust from Stars on Century-Old Glass Plates. Real Bamberg and Hamburg glass-plate cutouts beside key sealed test results: 72 to 77 percent fewer flaws at matched 90 percent star retention, 24 of 24 sealed field wins, 16,747 detections per second on one CPU core.">
<meta property="article:published_time" content="2026-12-27">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:site" content="@13fragmentsHQ">
<meta name="twitter:title" content="Sorting Dust from Stars on Century-Old Glass Plates">
<meta name="twitter:description" content="{html.escape(desc, quote=True)}">
<meta name="twitter:image" content="https://13fragments.com/blog/glass-plate-flaws/og-image.png?v=2">
<link rel="alternate" type="application/atom+xml" title="13fragments" href="/blog/feed.xml">
<link rel="icon" href="/favicon.ico" sizes="32x32">
<link rel="icon" href="/favicon.svg" type="image/svg+xml">
<link rel="apple-touch-icon" href="/apple-touch-icon.png">
<link rel="manifest" href="/site.webmanifest">
<link rel="preload" href="/assets/fonts/ibm-plex-serif-latin-400-normal.woff2" as="font" type="font/woff2" crossorigin>
<link rel="stylesheet" href="/assets/fonts/ibm-plex.css">
<link rel="stylesheet" href="/assets/site.css?v=2">
<style>
  .data.wide {{ min-width: 780px; }}
  .post pre {{ margin: 0; overflow-x: auto; background: var(--surface-alt); border-radius: 12px; padding: 14px 18px; }}
  .post pre code {{ background: none; padding: 0; overflow-wrap: normal; white-space: pre; font-size: 12.5px; line-height: 1.6; }}
  .post .swipe {{ display: none; }}
  @media (max-width: 640px) {{
    .plot {{ overflow-x: auto; -webkit-overflow-scrolling: touch; }}
    .plot svg {{ min-width: 620px; }}
    .post .swipe {{ display: block; margin: 0; font: 400 12px/1.4 var(--sans); color: var(--muted); }}
  }}
</style>
<script type="application/ld+json">
{{
  "@context": "https://schema.org",
  "@type": "BlogPosting",
  "headline": "Sorting Dust from Stars on Century-Old Glass Plates",
  "description": "{html.escape(desc, quote=True)}",
  "image": ["https://13fragments.com/blog/glass-plate-flaws/og-image.png"],
  "url": "https://13fragments.com/blog/glass-plate-flaws/",
  "mainEntityOfPage": "https://13fragments.com/blog/glass-plate-flaws/",
  "datePublished": "2026-12-27",
  "dateModified": "2026-12-27",
  "inLanguage": "en",
  "articleSection": "Research",
  "author": {{"@type": "Organization", "name": "13fragments", "url": "https://13fragments.com/"}},
  "publisher": {{"@type": "Organization", "name": "13fragments", "url": "https://13fragments.com/", "logo": {{"@type": "ImageObject", "url": "https://13fragments.com/icon-512.png", "width": 512, "height": 512}}}},
  "isBasedOn": "https://www.plate-archive.org/"
}}
</script>
</head>
<body>
<main>
  <header class="doc-header">
    <a class="doc-mark" href="/" aria-label="13fragments home"><svg viewBox="0 0 26 26" aria-hidden="true" focusable="false"><path fill="currentColor" d="M0 0h5v5h-5zM7 0h5v5h-5zM21 0h5v5h-5zM7 7h5v5h-5zM14 7h5v5h-5zM21 7h5v5h-5zM0 14h5v5h-5zM7 14h5v5h-5zM14 14h5v5h-5zM0 21h5v5h-5zM7 21h5v5h-5zM14 21h5v5h-5zM21 21h5v5h-5z"/></svg></a>
    <div><span class="label">Document</span><strong><a href="/blog/">Writing</a></strong></div>
    <div><span class="label">Type</span><span>Research</span></div>
    <div><span class="label">Published</span><time datetime="2026-12-27">2026-12-27</time></div>
  </header>

  <article class="post">
    <div class="title">
      <span class="kicker">Research · Astronomical Plate Classifiers</span>
      <h1>Sorting Dust from Stars on Century-Old Glass Plates</h1>
      <p class="dek">{dek_html}</p>
      <p class="links"><a href="https://huggingface.co/13fragments/plate-flaw-applause-tabular">Zero-pixel model (HF)</a><a href="https://huggingface.co/13fragments/plate-flaw-classifier">Bamberg CNN (HF)</a><a href="https://huggingface.co/spaces/13fragments/plate-flaw-blink-comparator">Blink Comparator Space</a><a href="https://github.com/13fragments/plate-flaw-classifier">Code &amp; log (GitHub)</a><a href="https://doi.org/10.5281/zenodo.25651874">Zenodo DOI</a></p>
    </div>

    <div class="keystats" aria-label="Key numbers"><a class="stat" href="#sealed"><span class="v data-model">72–77%</span><span class="k">fewer flaws at 90% star recall on Tartu and Tautenburg</span></a><a class="stat" href="#sealed"><span class="v">24 of 24</span><span class="k">sealed fields won across two unseen observatories</span></a><a class="stat" href="#variable-stars"><span class="v">151 of 158</span><span class="k">detected variable-star epochs kept on dev plates</span></a><a class="stat" href="#zero-pixel"><span class="v">481 KiB</span><span class="k">zero-pixel model running at 16,747 detections/s</span></a></div>

    <figure id="intro" class="hero">
      <img src="/blog/glass-plate-flaws/fig-hero-plates.png" width="1836" height="999" decoding="async" alt="Four two-epoch historical glass-plate pairs showing wins and a failure: RS Hyi fading Mira variable, KX Cas variable rescued by T2, GS05117 suspected artifact rejected by T2, and V1111 Cep missed by T2 due to suspected blending.">
      <figcaption>Four real plate pairs from Bamberg and Hamburg showing both wins and a miss up front. Left to right: RS Hyi (fading Mira kept on all four epochs by T2), KX Cas (rescued by T2 on all four epochs where APPLAUSE kept two), a suspected artifact on GS05117 rejected by T2 at logit -2.78 after APPLAUSE scored 1.00, and V1111 Cep, a likely blended variable star missed on all four epochs by T2.</figcaption>
    </figure>

    {table_glance}

    <nav class="contents" aria-label="Contents">
      <span class="label">Contents</span>
      <ol>
        {toc_items}
      </ol>
    </nav>

{chr(10).join(main_sections_html)}

    <div class="appendix">
{chr(10).join(app_sections_html)}
    </div>
  </article>

  <footer>
    <span><a href="/">13fragments</a> &middot; <a href="/blog/">Writing</a> &middot; <a href="/legal/">Legal notice</a></span>
    <span>&copy; 2026</span>
    <span>Page 10 of 10</span>
  </footer>
</main>
<script src="/assets/contents.js" defer></script>
</body>
</html>
"""


def main() -> None:
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    doc = build_html()
    assert "\x00" not in doc, "NUL placeholder token leaked into generated HTML!"
    OUT_HTML.write_text(doc)
    print(f"Wrote {OUT_HTML} ({len(doc):,} bytes)")


if __name__ == "__main__":
    main()

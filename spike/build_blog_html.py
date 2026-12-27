"""Build the glass-plate article in the neighboring 13fweb checkout."""
from __future__ import annotations

import html
import re
from pathlib import Path

from render_archive_comparison import comparison_figure, key_numbers
from render_blog_svgs import build_all_svgs

ROOT = Path(__file__).resolve().parent.parent
POST_MD = ROOT / "docs" / "research_post.md"
OUT_HTML = ROOT.parent / "13fweb" / "dist/blog/glass-plate-flaws/index.html"

SEC_IDS = {
    "1.0": "problem",
    "2.0": "sealed",
    "3.0": "zero-pixel",
    "4.0": "bamberg",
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
        if ln.startswith("<!-- figure "):
            blocks.append(("figure", [ln.removeprefix("<!-- figure ").removesuffix(" -->")]))
            i += 1
        elif ln.startswith("### "):
            blocks.append(("h3", [ln[4:]]))
            i += 1
        elif ln.startswith("```"):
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


FIGURES = {
    "pareto": (2, "Star retention and proxy flaw rates",
        "Each dot shows a rule that works without test labels. At its fixed cutoff, the earlier Bamberg model T0 keeps 49% of repeat stars in Tartu and 62% in Tautenburg."),
    "pipeline": (3, "From a source catalog to a score",
        "Using measurements from the archive, T2 compares each detection with nearby likely stars of similar brightness. It can score the detection without reading the scan."),
    "bamberg_ab": (4, "Bamberg fields and moving objects",
        "Across eleven Bamberg fields, the plate-aware network passed fewer proxy flaws than the single-cutout network. The first point in the right panel shows the result for slow asteroids, where the lower bound fell short of the requirement."),
    "observatories": (5, "What transferred across telescopes?",
        "To keep about 90% of stars, we set each cutoff using labels. Green marks represent the earlier local-profile tree in the first two rows and T2 below. Five of the twelve Tartu fields also appear as a subset."),
    "vsx_waffle": (6, "From 557 crossings to 158 detections",
        "Each square represents one detection on a development plate. V1111 Cep accounts for four of the six detections that only APPLAUSE kept."),
    "routing_workload": (8, "Where the Hamburg detections went",
        "Each filter sets its own magnitude limit from surviving Gaia matches. In the lower panel, the scale is logarithmic and the last two bars count only Queue B candidates."),
    "rank_strip": (9, "Where the known variables ranked",
        "Ranks on the logarithmic scale cover the 42 targets that reached Queue A. The other three targets, V1111 Cep, V0614 Cep and MGAB-V1317, count toward the total of 45. None of the 45 reached the first ten places in their field."),
}

TABLES = {
    ("2.0", 1): ("tab-sealed-rank", 2, "Proxy flaws passing at matched star retention. The intervals apply to the ratio of pass rates."),
    ("2.0", 2): ("tab-sealed-deploy", 3, "Operating rules without test labels. Load counts retained isolated proxy flaws and unresolved rows per usable plate."),
    ("7.0", 1): ("tab-workload", 4, "Mean Queue B candidates per development plate. The Bamberg result lacks repeat checks."),
    ("A.3", 1): ("tab-provenance", 5, "Saved measurements and their evaluation status."),
}

DETAILS = {
    ("4.0", 1): "Show the Bamberg comparisons and trail lengths",
    ("6.0", 1): "Show variable-star retention by development archive",
    ("7.0", 2): "Show the number of targets in each review budget",
}


def article_figure(name: str, svgs: dict[str, str]) -> str:
    if name == "comparison":
        return comparison_figure()
    if name == "vsx_failures":
        return img_figure(
            "fig-vsx-failures", "Figure 7", "Two variables kept, one missed, and a suspected defect",
            "/blog/glass-plate-flaws/fig-vsx-failures.png",
            "Two exposures each of U Tuc, HD 5980, V1111 Cep, and a compact spot on Hamburg plate GS05117.",
            1836, 999,
            "T2 kept all five detections of U Tuc and all six of HD 5980. It missed all four detections of V1111 Cep and accepted the compact mark on GS05117. These examples come from development plates.",
        )
    number, title, caption = FIGURES[name]
    return svg_figure("fig-" + name.replace("_", "-"), f"Figure {number}", title, svgs["fig_" + name], caption)


def render_section_body(sec_num: str, lines: list[str], svgs: dict[str, str]) -> str:
    blocks = blocks_from_lines(lines)
    out: list[str] = []
    table_seen = 0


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
            out.append(f"<p>{inline_md(content[0])}</p>")
        elif kind == "h3":
            out.append(f"<h3>{inline_md(content[0])}</h3>")
        elif kind == "figure":
            out.append(article_figure(content[0], svgs))
        elif kind == "ul":
            items = "".join(f"<li>{inline_md(it)}</li>" for it in content)
            out.append(f"<ul>{items}</ul>")
        elif kind == "code":
            out.append(f"<pre><code>{html.escape(chr(10).join(content))}</code></pre>")
        elif kind == "table":
            table_seen += 1
            key = sec_num, table_seen
            if key in TABLES:
                name, number, caption = TABLES[key]
                out.append(render_md_table(content, fig_id=name, chip=f"Table {number}", caption=caption))
            else:
                out.append(render_md_table(content, details_summary=DETAILS[key]))

    return "\n      ".join(out)


def build_html() -> str:
    md = POST_MD.read_text()
    svgs = build_all_svgs()
    title, intro_lines, sections = parse_sections(md)

    # Retain the published headline casing.
    title = title.title().replace(" From ", " from ").replace(" On ", " on ")
    intro_paras = [b[1][0] for b in blocks_from_lines(intro_lines) if b[0] == "p"]
    ranking, workload = intro_paras[1].split(". ", 1)
    dek_html = f'{inline_md(intro_paras[0])} {inline_md(ranking)}. <mark>{inline_md(workload)}</mark>'

    glance_rows = [
        ("Catalog ranking", "T2 passed fewer proxy flaws in **24 of 24 fields** when we fit both cutoffs to the labeled stars in each field.", "#sealed"),
        ("Review volume", "Adaptive T2 kept more repeat stars in both archives. Both also saw a rise in the **95th percentile** of candidate counts.", "#fig-comparison"),
        ("Pixel classifier", "The network passed the Bamberg field test but missed the asteroid requirement. In Hamburg it kept **38.74%** of stars.", "#bamberg"),
        ("Known variables", "On development plates, T2 kept **151 of 158** detections of known variables. Another 399 crossings had no catalog match.", "#variable-stars"),
        ("Candidate ranking", "Neither filter placed any of the **45 targets** in the top ten in their field.", "#two-queues"),
    ]
    glance_trs = "".join(
        f'<tr><td>{html.escape(k)}</td><td>{inline_md(v)}</td><td class="r"><a href="{href}">Details</a></td></tr>'
        for k, v, href in glance_rows
    )
    table_glance = (
        '<figure id="tab-glance" class="claim">'
        '<figcaption><span class="figlabel">Table 1.</span> What each test tells us</figcaption>'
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

    desc = ("At matched star retention a catalog model passed fewer suspected flaws in Tartu and Tautenburg. "
            "With an adaptive cutoff, candidate counts fell in Tartu and rose in Tautenburg.")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="color-scheme" content="light">
<title>{html.escape(title)} - 13fragments</title>
<meta name="description" content="{html.escape(desc, quote=True)}">
<meta name="author" content="13fragments">
<meta name="theme-color" content="#f3f4ef">
<link rel="canonical" href="https://13fragments.com/blog/glass-plate-flaws/">
<meta property="og:type" content="article">
<meta property="og:url" content="https://13fragments.com/blog/glass-plate-flaws/">
<meta property="og:title" content="{html.escape(title)}">
<meta property="og:description" content="{html.escape(desc, quote=True)}">
<meta property="og:image" content="https://13fragments.com/blog/glass-plate-flaws/og-image.png?v=3">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta property="og:image:alt" content="Glass-plate comparisons and changes in candidate counts at Tartu and Tautenburg.">
<meta property="article:published_time" content="2026-12-27">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:site" content="@13fragmentsHQ">
<meta name="twitter:title" content="{html.escape(title)}">
<meta name="twitter:description" content="{html.escape(desc, quote=True)}">
<meta name="twitter:image" content="https://13fragments.com/blog/glass-plate-flaws/og-image.png?v=3">
<link rel="alternate" type="application/atom+xml" title="13fragments" href="/blog/feed.xml">
<link rel="icon" href="/favicon.ico" sizes="32x32">
<link rel="icon" href="/favicon.svg" type="image/svg+xml">
<link rel="apple-touch-icon" href="/apple-touch-icon.png">
<link rel="manifest" href="/site.webmanifest">
<link rel="preload" href="/assets/fonts/ibm-plex-serif-latin-400-normal.woff2" as="font" type="font/woff2" crossorigin>
<link rel="stylesheet" href="/assets/fonts/ibm-plex.css">
<link rel="stylesheet" href="/assets/site.css?v=2">
<style>
  .presets {{ margin: 0; border: 0; padding: 0; min-width: 0; font: 500 14px/1.4 var(--sans); }}
  .presets legend {{ padding: 0 0 8px; color: var(--muted); }}
  .presets input {{ position: absolute; clip-path: inset(50%); width: 1px; height: 1px; }}
  .presets label {{ display: inline-block; cursor: pointer; border: 1px solid var(--frame);
    border-radius: 5px; padding: 9px 14px; margin-right: 6px; color: var(--ink-soft); }}
  .presets input:checked + label {{ background: var(--accent); color: var(--surface); border-color: var(--accent); }}
  .presets input:focus-visible + label {{ outline: 2px solid var(--ink); outline-offset: 3px; }}
  .presets label:hover {{ border-color: var(--ink); }}
  .archive-panels {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 24px; margin-top: 16px; }}
  #preset-adaptive:checked ~ .fixed, #preset-fixed:checked ~ .adaptive {{ display: none; }}
  @media (max-width: 760px) {{
    .archive-panels {{ grid-template-columns: minmax(0, 1fr); justify-items: center; }}
    .archive-panels svg {{ max-width: 460px; }}
  }}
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
  "headline": "{html.escape(title)}",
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
      <h1>{html.escape(title)}</h1>
      <p class="dek">{dek_html}</p>
      <p class="links"><a href="https://huggingface.co/13fragments/plate-flaw-applause-tabular">Catalog model (HF)</a><a href="https://huggingface.co/13fragments/plate-flaw-classifier">Bamberg CNN (HF)</a><a href="https://huggingface.co/spaces/13fragments/plate-flaw-blink-comparator">Blink Comparator Space</a><a href="https://github.com/13fragments/plate-flaw-classifier">Code &amp; log (GitHub)</a><a href="https://doi.org/10.5281/zenodo.25651874">Zenodo DOI</a></p>
    </div>

    <div class="keystats" aria-label="Key numbers">{key_numbers()}</div>

    <figure id="intro" class="hero">
      <img src="/blog/glass-plate-flaws/fig-hero-plates.png" width="1836" height="999" decoding="async" alt="Paired exposures show the changing brightness of RS Hyi and KX Cas, a suspected mark on GS05117, and V1111 Cep beside a close neighbor.">
      <figcaption>These pairs of exposures come from Bamberg and Hamburg development plates. Our catalog model, T2, kept all four detections of RS Hyi and all four of KX Cas. On plate GS05117 it rejected a suspected defect. It also missed all four detections of V1111 Cep.</figcaption>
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

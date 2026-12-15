"""Build the responsive README artwork. The charts use the same data as the benchmark page.

    python scripts/graphics/make_readme.py

Requires the tools in common.py, CJK system fonts, uharfbuzz, fonttools and numpy.
The terminal loop has a separate renderer in make_walkthrough.py.
"""

from __future__ import annotations

import html
import json
import math

import numpy as np
from common import ROOT, font_css, render
from readme_architecture import Diagram

ASSETS = ROOT / "docs/assets"
WIDTH = 1200
GRAIN = """
<svg width="100%" height="100%" style="mix-blend-mode:overlay;opacity:.42">
  <filter id="grain">
    <feTurbulence type="fractalNoise" baseFrequency=".91" numOctaves="2" stitchTiles="stitch"/>
    <feColorMatrix values="0 0 0 0 1  0 0 0 0 1  0 0 0 0 1  0 0 0 .74 0"/>
  </filter>
  <rect width="100%" height="100%" filter="url(#grain)"/>
</svg>
"""


def page(background: str, body: str, *, grain=False) -> str:
    return f"""<!doctype html><meta charset="utf-8"><style>
    {font_css()}
    * {{margin:0;box-sizing:border-box}}
    body {{height:100vh;font-family:Geist,sans-serif;color:white;overflow:hidden;background:{background}}}
    svg,div {{position:absolute}}
    </style>{GRAIN if grain else ""}{body}"""


def cover(compact: bool = False) -> str:
    logo = (ASSETS / "logo-dark.svg").read_text(encoding="utf-8")
    # A family of cubic curves with two folds, opening into the right margin.
    paths = []
    for u in np.linspace(0, 1, 55):
        opacity = 0.49 + 0.43 * math.cos(u * 4.7 + 1.4) ** 2
        d = (
            f"M {465 + u * 190} 550 C {804 + u * 240} {370 - 530 * u} {510 + u * 610} {-170 + u * 920} {837 + u * 205} {127 + u * 110} "
            f"C {1130 - 120 * u} {370 - u * 570} {1100 + u * 100} {38 + u * 438} 1320 {80 + u * 140}"
        )
        paths.append(f'<path stroke="url(#silk)" stroke-width="1.7" opacity="{opacity:.2f}" d="{d}"/>')
    if compact:
        view, transform, width = "760 358", "translate(95 0) scale(.66 .95)", 424
        x, y, tag, stats = 42, 46, 145, 257
        tagline = "Pronunciation scoring<br>on your device"
    else:
        view, transform, width = "1200 390", "translate(32 0)", 526
        x, y, tag, stats = 60, 76, 196, 266
        tagline = "On-device pronunciation scoring"
    return page(
        """
      radial-gradient(ellipse 30% 100% at 73% 83%,#116dd4bb,transparent 77%),
      radial-gradient(ellipse 38% 72% at 105% 60%,#21e6b6,transparent 94%),
      radial-gradient(ellipse 46% 70% at 66% -5%,#143dcb,transparent 95%),
      radial-gradient(ellipse 66% 120% at 26% -30%,#142d78,transparent 76%),#050911""",
        f"""
    <svg viewBox="0 0 {view}" fill="none">
      <defs>
        <linearGradient id="silk" x1="550" y1="390" x2="1180" y2="0" gradientUnits="userSpaceOnUse">
          <stop stop-color="#4f90ff" stop-opacity=".07"/>
          <stop offset=".25" stop-color="#90deff" stop-opacity=".8"/>
          <stop offset=".44" stop-color="#ecf9ff"/>
          <stop offset=".68" stop-color="#a2ffec" stop-opacity=".56"/>
          <stop offset=".86" stop-color="#faffff"/>
          <stop offset="1" stop-color="#bfecff" stop-opacity=".2"/>
        </linearGradient>
      </defs>
      <g transform="{transform}">{"".join(paths)}</g>
    </svg>
    <div style="left:{x - 2}px;top:{y}px;width:{width}px">{logo}</div>
    <div style="left:{x}px;top:{tag}px;font-size:36px;line-height:1.14;font-weight:300;letter-spacing:-.035em">
      {tagline}
    </div>
    <div style="left:{x}px;top:{stats}px;font-size:29px;font-weight:300;letter-spacing:-.022em;color:#bfd8ff">
      10 languages &nbsp;·&nbsp; 52 MB model
    </div>""",
        grain=True,
    )


# Use the original Pronunciada backdrop. Keep labels as SVG text until the final
# render so that portrait layouts can follow the same data without shrinking it.
def backdrop(width, height, parts, shade=0.42):
    gradient = (ROOT / "site/assets/gradient.jpg").as_uri()
    bg = f"linear-gradient(rgb(3 8 20 / {shade}),rgb(3 8 20 / {shade})),#040819 url('{gradient}') center/cover"
    return page(bg, f'<svg viewBox="0 0 {width} {height}">{"".join(parts)}</svg>'), width, height


def label(x, y, text, size, weight=420, color="white", anchor="start", tracking=-0.022, mono=False):
    face = "Geist Mono" if mono else "Geist"
    return (
        f'<text x="{x}" y="{y}" font-family="{face}" font-size="{size}" font-weight="{weight}" '
        f'fill="{color}" text-anchor="{anchor}" letter-spacing="{tracking}em">{html.escape(str(text))}</text>'
    )


def proof_points(layout):
    import make_benchmarks as bench
    from make_site import CARD_CSS, times_real_time

    # Use the same task and metric on both datasets.
    groups = {
        "speechocean762 test": (bench.OP, bench.OPD, bench.AZ, bench.LX, bench.TP, bench.CX),
        "OMPAL test (Mandarin": (bench.AZ, bench.TP, bench.CX),
    }
    for dataset, systems in groups.items():
        row = bench.find(dataset, "Pearson", "sentence accuracy")
        # Compare each provider on exactly the recordings it scored.
        for system in systems:
            delta, p = bench.diff(bench.own_row(row, system), system)
            if delta is None or delta <= 0 or p is None or p >= 0.05:
                raise ValueError(f"Recheck the {dataset} sentence accuracy ranking")
    losses, _, wins, _, _ = bench.tally()
    timing = ROOT / "results/tables/learner_benchmark_cost/2026-12-05/pronunciada-q4__t6.json"
    speed = times_real_time(json.loads(timing.read_text(encoding="utf-8")))
    # Reuse the original strip's type, margins and background.
    captions = {
        "wide": (
            "significant wins and losses<br>on learner speech",
            "sentence accuracy on<br>speechocean762 &amp; OMPAL",
            "real time on an<br>Apple M3 Pro CPU",
        ),
        "medium": (
            "significant wins<br>and losses",
            "sentence accuracy on<br>speechocean762 &amp; OMPAL",
            "real time on an<br>Apple M3 Pro CPU",
        ),
        "compact": ("significant<br>wins &amp; losses", "speechocean762<br>&amp; OMPAL", "real time on<br>M3 Pro CPU"),
    }
    numbers = (f"{wins}–{len(losses)}", "#1", f"{speed}<small>×</small>")
    cells = "".join(
        f"<div><b>{n}</b><span>{caption}</span></div>" for n, caption in zip(numbers, captions[layout], strict=True)
    )
    css = CARD_CSS.replace("GRADIENT", (ROOT / "site/assets/gradient.jpg").as_uri())
    css += ".stats{grid-template-columns:1.14fr 1.12fr .84fr}.stats span{white-space:nowrap}"
    if layout == "medium":
        # A repository sidebar can leave less than 600 px for the README.
        css += """
        .stats{width:700px;grid-template-columns:1fr 1.33fr 1fr;gap:28px;padding:27px 32px}
        .stats b{font-size:47px}.stats span{font-size:17px;line-height:21px;margin-top:11px;letter-spacing:-.012em}
        """
    elif layout == "compact":
        css += """
        .stats{width:740px;grid-template-columns:1.15fr 1.33fr 1fr;gap:0;padding:39px 15px 39px 35px}
        .stats b{font-size:65px;letter-spacing:-.043em}.stats b small{font-size:35px}
        .stats span{font-size:27px;line-height:35px;margin-top:17px;letter-spacing:-.022em}
        """
    body = f'<!doctype html><meta charset="utf-8"><style>{font_css()}{css}</style><div class="card stats">{cells}</div>'
    sizes = {"wide": (920, 190), "medium": (700, 154), "compact": (740, 230)}
    return body, *sizes[layout]


def compact_chart(azure):
    """Reflow the same stacked bars as make_charts.py with labels above the bars."""
    from make_charts import INK, OURS, THEIRS, system_tally, tally
    from make_logo import wordmark

    rows = tally() if azure else system_tally()
    title = "vs. Azure" if azure else "Head-to-head"
    peak = max(r[1] for r in rows)
    total, wins, same, losses = (sum(r[k] for r in rows) for k in range(1, 5))
    if losses:
        raise ValueError("Update the two-color legend to include losses")
    parts = []
    for name, count, won, level, _ in rows:
        bar = "".join(
            f'<i style="width:{v / peak * 100:.4f}%;background:{c}"></i>'
            for v, c in ((won, OURS), (level, THEIRS))
            if v
        )
        parts.append(f"<section><div>{html.escape(name)}<b>{won} of {count}</b></div><aside>{bar}</aside></section>")

    body = f"""<!doctype html><meta charset="utf-8"><style>{font_css()}
        * {{margin:0;box-sizing:border-box}}
        body {{background:{INK};color:#fff;padding:38px 40px;font:400 33px/1.2 Geist,sans-serif}}
        header,nav,section div,aside {{display:flex;align-items:center}}
        header {{gap:22px;color:#ababaf;font-size:35px;letter-spacing:-.025em}}
        header svg {{height:33px}}
        nav {{color:#c0c0c5;font-size:28px;letter-spacing:-.012em;gap:13px;margin:29px 0 39px}}
        nav i {{width:23px;height:23px;border-radius:3px;background:{OURS}}}
        nav i:last-child {{background:{THEIRS};margin-left:27px}}
        section {{height:101px}}
        section div {{justify-content:space-between;letter-spacing:-.017em}}
        b,footer {{font:400 27px/1.48 'Geist Mono',monospace;color:#c5c5ca}}
        aside {{height:25px;margin-top:11px}}
        aside i {{height:100%;border-radius:3px;border-right:3px solid {INK}}}
        footer {{margin-top:12px;font-size:24px}}
        </style><header>{wordmark("#fff")}<span>{title}</span></header>
        <nav><i></i>Significant win<i></i>No clear difference</nav>
        {"".join(parts)}
        <footer>{wins} wins, {same} inconclusive, {losses} losses<br>{total} paired tests, p &lt; 0.05</footer>"""
    return body, 740, 303 + 101 * len(rows)


def language_list():
    # Desktop uses the original docs/assets/languages.jpg, generated by make_site.
    # On a phone display the same names in four native-script lines.
    lines = (
        ("English", "中文", "日本語"),
        ("Español", "Français", "한국어"),
        ("Deutsch", "Italiano"),
        ("Português", "Русский"),
    )
    parts = []
    for i, line in enumerate(lines):
        text = "　".join(line)
        parts.append(label(364, 94 + 81 * i, text, 47, 365, anchor="middle", tracking=-0.024))
    return backdrop(728, 398, parts, 0.45)


def main():
    render(cover(), ASSETS / "readme-cover.jpg", WIDTH, 390)
    render(cover(compact=True), ASSETS / "readme-compact.jpg", 760, 358)
    for suffix, compact in [("", False), ("-compact", True)]:
        (ASSETS / f"readme-architecture{suffix}.svg").write_text(Diagram(compact).svg(), encoding="utf-8")
    for filename, (body, w, h) in [
        ("readme-metrics.jpg", proof_points("wide")),
        ("readme-metrics-medium.jpg", proof_points("medium")),
        ("readme-metrics-compact.jpg", proof_points("compact")),
        ("chart-headtohead-119-compact.png", compact_chart(False)),
        ("chart-azure-52-compact.png", compact_chart(True)),
        ("readme-languages-compact.jpg", language_list()),
    ]:
        render(body, ASSETS / filename, w, h)


if __name__ == "__main__":
    main()

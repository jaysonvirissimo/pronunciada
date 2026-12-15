"""Draw the README figures without rebuilding the website.

    python scripts/graphics/make_readme.py     # numpy, soundfile, Chrome/Chromium, ffmpeg

The cover is an illustration. Both waveforms use the learner's recording
and the actual word boundaries in site/samples/en-learner-1.json.
"""

from __future__ import annotations

import html
import json
import math
from itertools import pairwise

import numpy as np
import soundfile as sf
from common import ROOT, font_css, render

ASSETS = ROOT / "docs/assets"
SAMPLE = ROOT / "site/samples/en-learner-1"
WIDTH = 1200
BLUE, MINT = "#96bfff", "#85f1d9"
GRAIN = """
<svg width="100%" height="100%" style="mix-blend-mode:overlay;opacity:.42">
  <filter id="grain">
    <feTurbulence type="fractalNoise" baseFrequency=".91" numOctaves="2" stitchTiles="stitch"/>
    <feColorMatrix values="0 0 0 0 1  0 0 0 0 1  0 0 0 0 1  0 0 0 .74 0"/>
  </filter>
  <rect width="100%" height="100%" filter="url(#grain)"/>
</svg>
"""


def page(background: str, body: str) -> str:
    return f"""<!doctype html><meta charset="utf-8"><style>
    {font_css()}
    * {{margin:0;box-sizing:border-box}}
    body {{height:100vh;font-family:Geist,sans-serif;color:white;overflow:hidden;background:{background}}}
    svg,div {{position:absolute}}
    </style>{GRAIN}{body}"""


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
    <div style="left:{x}px;top:{tag}px;font-size:36px;line-height:1.14;font-weight:410;letter-spacing:-.04em">
      {tagline}
    </div>
    <div style="left:{x}px;top:{stats}px;font-size:29px;letter-spacing:-.022em;color:#bfd8ff">
      10 languages &nbsp;·&nbsp; 52 MB model
    </div>""",
    )


# The labels also select the two regions colored on the device screens.
COLORS = {"beautiful": BLUE, "float": MINT}
PANEL = """
  radial-gradient(ellipse 52% 94% at 11% -20%,#173f80,transparent 89%),
  radial-gradient(ellipse 52% 116% at 105% -10%,#125058,transparent 89%),#060b17"""


def sample_bars(count: int, spacing: float = 1):
    """Clip to the sentence and map the word boundaries to a 0–1 horizontal scale."""
    words = json.loads(SAMPLE.with_suffix(".json").read_text(encoding="utf-8"))["result"]["words"]
    audio, rate = sf.read(SAMPLE.with_suffix(".mp3"), always_2d=True)
    mono = audio.mean(axis=1)
    start, end = words[0]["start"] - 0.08, words[-1]["end"] + 0.08
    # Peak levels in equal time intervals. Compress the range so quieter sounds stay visible.
    edges = np.linspace(start, end, count + 1)
    peaks = np.array([np.abs(mono[round(a * rate) : round(b * rate)]).max() for a, b in pairwise(edges)])
    bars = []
    for i, level in enumerate((peaks / peaks.max()) ** 0.63):
        second = (edges[i] + edges[i + 1]) / 2
        color = next(
            (COLORS[w["text"]] for w in words if w["text"] in COLORS and w["start"] <= second <= w["end"]),
            "#8a9dbb",
        )
        h = max(5, 108 * level)
        bars.append(
            f'<path d="M{(i + 0.5) * spacing:.1f} {-h / 2:.1f}v{h:.1f}" stroke="{color}" stroke-width="{spacing * 0.54:.1f}"/>'
        )
    regions = [
        (w["text"], (w["start"] - start) / (end - start), (w["end"] - start) / (end - start)) for w in words
    ]
    return "".join(bars), regions


def example(compact: bool = False) -> str:
    count = 78 if compact else 113
    bars, regions = sample_bars(count, (WIDTH - 92) / count)
    parts = [f'<g transform="translate(46 147)" stroke-linecap="round">{bars}</g>']
    labels = {
        "beautiful": (305, "Natural variation", "The /t/ can be a quick tap [ɾ]."),
        "float": (892, "Missing sound", "The learner left out the /l/."),
    }

    def text(cx, cy, message, size, color="#fff", weight=410):
        parts.append(
            f'<text x="{cx}" y="{cy}" font-size="{size}" font-weight="{weight}" fill="{color}" '
            f'text-anchor="middle" letter-spacing="-.03em">{html.escape(message)}</text>'
        )

    for word, start, end in regions:
        a, b = round(46 + (WIDTH - 92) * start), round(46 + (WIDTH - 92) * end)
        mid = round((a + b) / 2)
        if word not in labels:
            if not compact:
                text(mid, 64, word, 32, "#ced6e5")
            continue
        color = COLORS[word]
        cx, title, caption = labels[word]
        text(mid, 64, word, 52 if compact else 33, color, 540)
        parts.append(
            f'<path d="M{a} 211v10H{b}v-10 M{mid} 221v14Q{mid} 249 {mid - 14} 249H{cx + 14}'
            f'Q{cx} 249 {cx} 263v11" stroke="{color}" stroke-opacity=".78" stroke-width="2" fill="none"/>'
        )
        text(cx, 338 if compact else 326, title, 57 if compact else 42, color, 510)
        if compact:
            lines = (
                ("The /t/ can be", "a quick tap [ɾ].")
                if word == "beautiful"
                else ("The learner", "left out the /l/.")
            )
            text(cx, 410, lines[0], 48)
            text(cx, 467, lines[1], 48)
        else:
            text(cx, 376, caption, 33)
    height = 526 if compact else 420
    return page(PANEL, f'<svg viewBox="0 0 1200 {height}">{"".join(parts)}</svg>')


def devices(compact: bool = False) -> str:
    """Measured medians from results/learner_benchmark.md and docs/CPP_PHONE_MEASUREMENT.md."""
    laptop, _ = sample_bars(61)
    phone, _ = sample_bars(31)
    view = "654 552" if compact else "1200 276"
    shift = "translate(-497 276)" if compact else ""
    divider = "M32 276H622" if compact else "M608 44V232"

    def metric(x, name, ms, speed):
        return f"""
        <g transform="translate({x} 0)" fill="white" letter-spacing="-.03em">
          <text y="76" font-size="31" font-weight="440">{name}</text>
          <text y="169" font-size="88" font-weight="370" letter-spacing="-.05em">{ms}<tspan
            font-size="46" letter-spacing="-.04em"> ms</tspan></text>
          <text y="219" fill="#b3d7ff" font-size="31">{speed}× real time</text>
        </g>"""

    return page(
        PANEL,
        f"""
  <svg viewBox="0 0 {view}" fill="none">
  <defs>
   <linearGradient id="bezel" x2="1" y2="1">
    <stop stop-color="#d7e3ff"/><stop offset=".19" stop-color="#716f78"/><stop offset=".38" stop-color="#dce5f5"/><stop offset=".51" stop-color="#767985"/><stop offset=".75" stop-color="#393a41"/><stop offset=".96" stop-color="#a3acbc"/>
   </linearGradient>
   <linearGradient id="deck" x2="0" y2="1"><stop stop-color="#e3ecff"/><stop offset=".18" stop-color="#a5aebf"/><stop offset=".75" stop-color="#52637f"/><stop offset="1" stop-color="#0f1a2e"/></linearGradient>
   <linearGradient id="glass" x2=".85" y2="1"><stop stop-color="#173e90"/><stop offset=".55" stop-color="#030a17"/><stop offset="1" stop-color="#127273"/></linearGradient>
  </defs>
  <g transform="translate(34,58)">
  <rect x="16" y="0" width="246" height="158" rx="12" fill="#010305" stroke="url(#bezel)" stroke-width="3"/>
  <rect x="22" y="6" width="234" height="147" rx="7" fill="url(#glass)"/>
  <path d="M120 5h38v4q0 5-5 5h-28q-5 0-5-5z" fill="#02050a"/>
  <path d="M-5 155h288v3q0 11-22 11H17q-22 0-22-11z" fill="url(#deck)"/>
  <path d="M108 155h62q0 5-8 5h-46q-8 0-8-5" fill="#536072"/>
  <g transform="translate(36 79) scale(3.38 .48)">{laptop}</g>
  </g>
  {metric(343, "Apple M3 Pro", 51, 65)}
  <g transform="{shift}">
  <g transform="translate({587 if compact else 677},36)">
   <rect x="0" y="0" width="104" height="206" rx="24" stroke="url(#bezel)" stroke-width="3" fill="#020409"/>
   <rect x="4" y="4" width="96" height="198" rx="20" fill="url(#glass)"/>
   <rect x="35" y="9" width="34" height="8" rx="4" fill="#000"/>
   <path d="M36 196h32" stroke="#ccdbf8" stroke-width="2" stroke-linecap="round"/>
   <g transform="translate(10 102) scale(2.71 .42)">{phone}</g>
  </g>
  {metric(840, "iPhone 17 Pro Max", 84, 39)}
  </g>
  <path d="{divider}" stroke="white" stroke-opacity=".2"/>
  </svg>""",
    )


if __name__ == "__main__":
    render(cover(), ASSETS / "readme-cover.jpg", WIDTH, 390)
    render(cover(compact=True), ASSETS / "readme-compact.jpg", 760, 358)
    render(example(), ASSETS / "readme-example.jpg", WIDTH, 420)
    render(example(compact=True), ASSETS / "readme-example-compact.jpg", WIDTH, 526, scale=1)
    render(devices(), ASSETS / "readme-devices.jpg", WIDTH, 276)
    render(devices(compact=True), ASSETS / "readme-devices-compact.jpg", 654, 552)

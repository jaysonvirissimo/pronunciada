"""Build the responsive README artwork. The charts use the same data as the benchmark page.

    python scripts/graphics/make_readme.py

Requires the tools in common.py, CJK system fonts, uharfbuzz, fonttools and
the released pronunciada package for the two scores and word boundaries.
The terminal loop has a separate renderer in make_walkthrough.py.
"""

from __future__ import annotations

import html
import math
from functools import lru_cache

import numpy as np
from common import ROOT, font_css, render

ASSETS = ROOT / "docs/assets"
WIDTH = 1200
MINT = "#79f4d7"
SKY = "#a9bdff"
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
    <div style="left:{x}px;top:{tag}px;font-size:36px;line-height:1.14;font-weight:410;letter-spacing:-.04em">
      {tagline}
    </div>
    <div style="left:{x}px;top:{stats}px;font-size:29px;letter-spacing:-.022em;color:#bfd8ff">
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


def proof_points(compact):
    import make_benchmarks as bench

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
    # iPhone 17 Pro Max, 4 threads, first pass in docs/CPP_PHONE_MEASUREMENT.md.
    figures = [
        ("#1", "speechocean762 · OMPAL"),
        (f"{wins}–{len(losses)}", "Significant wins / losses"),
        ("39×", "Real time on iPhone"),
    ]
    parts = []
    for i, (number, name) in enumerate(figures):
        if compact:
            y = 104 + i * 112
            parts.append(label(42, y, number, 76, 315, tracking=-0.044))
            if i == 0:
                parts.append(label(261, y - 37, "Sentence accuracy", 32, 420))
            parts.append(label(261, y + (6 if i == 0 else -9), name, 33, 410))
        else:
            x = (56, 469, 877)[i]
            parts.append(label(x, 112, number, 94, 305, tracking=-0.045))
            parts.append(label(x + 3, 164, name, 28, 405, color="#f6fbff"))
            if i == 0:
                parts.append(label(x + 96, 109, "sentence accuracy", 25, 400, color="#dfecff"))
    return backdrop(744, 366, parts, 0.49) if compact else backdrop(1200, 211, parts, 0.4)


def win_chart(compact, azure=False):
    from make_charts import system_tally, tally

    rows = tally() if azure else system_tally()
    peak = max(r[1] for r in rows)
    wins, close, losses = (sum(r[i] for r in rows) for i in (2, 3, 4))
    w = 748 if compact else 1200
    top = (238 if compact else 216) if azure else (172 if compact else 156)
    step = 108 if compact else 63
    h = top + len(rows) * step + (6 if compact else 21)
    parts = []
    summary = [(wins, "Wins", MINT), (close, "No clear difference", SKY), (losses, "Losses", "white")]
    if azure:
        for x, (n, title, color) in zip((42, 256, 603) if compact else (59, 423, 929), summary):
            parts.append(label(x, 95, n, 79 if compact else 83, 350, color, tracking=-0.05))
            parts.append(label(x + 1, 144, title, 33 if compact else 29, 430, color))
        parts.append(
            f'<path d="M{42 if compact else 60} 176H{w - (42 if compact else 60)}" stroke="white" stroke-opacity=".28" stroke-width="1.5"/>'
        )
    else:
        y = 80 if compact else 77
        for x, color, caption in [
            (42 if compact else 61, MINT, "Win"),
            (198 if compact else 281, SKY, "No clear difference"),
        ]:
            parts.append(f'<rect x="{x}" y="{y - 24}" width="13" height="25" fill="{color}"/>')
            parts.append(label(x + 27, y, caption, 32 if compact else 29, 440, color))
        parts.append(label(w - (42 if compact else 60), y, "Wins / tests", 30 if compact else 28, 430, anchor="end"))
        parts.append(
            f'<path d="M{42 if compact else 60} 111H{w - (42 if compact else 60)}" stroke="white" stroke-opacity=".28" stroke-width="1.5"/>'
        )
    for i, (name, total, win, _, loss) in enumerate(rows):
        if loss:
            raise ValueError("Update the legend and README to include significant losses")
        yy = top + step * i
        x0 = 42 if compact else 413
        pitch = ((w - 84) if compact else 586) / peak
        parts.append(label(42 if compact else 60, yy + (4 if compact else 10), name, 35 if compact else 27, 420))
        parts.append(
            label(
                w - (42 if compact else 60),
                yy + (4 if compact else 10),
                f"{win} / {total}",
                32 if compact else 26,
                420,
                anchor="end",
                mono=True,
            )
        )
        for j in range(total):
            col = MINT if j < win else SKY
            x = x0 + j * pitch
            y = yy + (22 if compact else -12)
            parts.append(
                f'<rect x="{x:.2f}" y="{y}" width="{pitch - 2.6:.2f}" height="{29 if compact else 25}" fill="{col}"/>'
            )
    return backdrop(w, h, parts, 0.71)


# Use one recording with both transcripts. The spectrogram is a visualization of
# the source audio. The word timings and word scores come from the public API.
@lru_cache(maxsize=1)
def score_example():
    from pronunciada import Scorer
    from pronunciada.audio import load_audio

    clip = ROOT / "site/samples/en-clean.mp3"
    text = "It was good for me"
    scorer = Scorer("en")
    words = scorer.timings(str(clip), text).words
    matches = [scorer.score(str(clip), s).words for s in (text, text.replace("good", "wood"))]
    rate = 16000
    first, last = round(words[0].start * rate), round(words[-1].end * rate)
    # A high-resolution, log-frequency STFT of the unmodified recording.
    signal = load_audio(str(clip)).astype(np.float64)
    frame = 448
    hop = 12
    pad = frame // 2
    offset = first - pad
    wav = signal[offset : last + pad]
    emphasized = wav[1:] - 0.965 * wav[:-1]
    windows = np.lib.stride_tricks.sliding_window_view(emphasized, frame)[::hop]
    stft = np.abs(np.fft.rfft(windows * np.hanning(frame), n=1024))
    freqs = np.fft.rfftfreq(1024, 1 / rate)
    target = 700 * (np.exp(np.linspace(np.log(1 + 7600 / 700), 0, 380)) - 1)
    spectrogram = np.stack([np.interp(target, freqs, row) for row in stft], axis=1)
    band = np.clip((20 * np.log10(spectrogram / spectrogram.max() + 1e-9) + 61) / 58, 0, 1)
    points = [0, 0.26, 0.44, 0.57, 0.71, 0.85, 1]
    ramp = [[4, 8, 23], [4, 18, 53], [13, 41, 116], [21, 83, 216], [26, 172, 224], [103, 247, 214], [243, 255, 251]]
    rgb = np.stack([np.interp(band, points, a) for a in zip(*ramp)], axis=-1).astype(np.uint8)
    bounds = [(w.start * rate - first) / (last - first) for w in words] + [1.0]
    bounds[0] = 0.0
    return rgb, bounds, matches


def spectrogram_page(width, height, parts, rgb, top, bottom):
    # Draw the measured spectrum below the timing marks.
    from base64 import b64encode

    template = f'''<canvas id="spec" width="{rgb.shape[1]}" height="{rgb.shape[0]}"
       style="position:absolute;left:0;top:{top}px;width:{width}px;height:{bottom - top}px"></canvas>
    <script>
      const ctx=document.getElementById("spec").getContext("2d");
      const data=ctx.createImageData({rgb.shape[1]},{rgb.shape[0]});
      const pixels=Uint8Array.from(atob("{b64encode(rgb.tobytes()).decode()}"),a=>a.charCodeAt(0));
      for(let i=0,j=0;i<pixels.length;i+=3,j+=4) {{
        data.data[j]=pixels[i]; data.data[j+1]=pixels[i+1]; data.data[j+2]=pixels[i+2]; data.data[j+3]=255;
      }}
      ctx.putImageData(data,0,0);
    </script>'''
    template += f'<svg viewBox="0 0 {width} {height}" style="inset:0">{"".join(parts)}</svg>'
    return page("#050a19", template), width, height


def percent(value):
    if value < 0.005:
        return "<1%"
    if value > 0.995:
        return ">99%"
    return f"{value:.0%}"


def word_scores(compact):
    rgb, bounds, matches = score_example()
    w, h = (800, 570) if compact else (1200, 514)
    top, bottom = (151, 419) if compact else (128, 386)
    parts = []
    start, end = (w * bounds[j] for j in (2, 3))
    for i in range(1, len(bounds) - 1):
        x = w * bounds[i]
        stroke = "#f3ffff" if i in (2, 3) else "#b5c6ff"
        alpha = 0.93 if i in (2, 3) else 0.48
        parts.append(
            f'<path d="M{x} {top - 7}V{bottom + 7}" stroke="{stroke}" stroke-opacity="{alpha}" stroke-width="1.5"/>'
        )
    for ri, row in enumerate(matches):
        accent = ("#80f4d8", "#ffbb8c")[ri]
        marker = top if not ri else bottom
        parts.append(f'<path d="M{start} {marker}H{end}" stroke="{accent}" stroke-width="4"/>')
        by = (62 if compact else 53) if not ri else bottom + (67 if compact else 55)
        for i, word in enumerate(row):
            cx = (bounds[i] + bounds[i + 1]) * w / 2
            highlight = i == 2
            col = accent if highlight else "white"
            parts.append(label(cx, by, word.text, 49 if compact else 42, 500 if highlight else 350, col, "middle"))
            parts.append(
                label(
                    cx,
                    by + (56 if compact else 48),
                    percent(word.prob),
                    38 if compact else 31,
                    480 if highlight else 390,
                    accent if highlight else "#bdccec",
                    "middle",
                    -0.03,
                    mono=True,
                )
            )
    return spectrogram_page(w, h, parts, rgb, top, bottom)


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


def draw(name, compact):
    page_html, width, height = {
        "figures": proof_points,
        "comparison": word_scores,
        "results": win_chart,
        "azure": lambda m: win_chart(m, azure=True),
    }[name](compact)
    suffix = "-compact" if compact else ""
    render(page_html, ASSETS / f"readme-{name}{suffix}.jpg", width, height)


if __name__ == "__main__":
    render(cover(), ASSETS / "readme-cover.jpg", WIDTH, 390)
    render(cover(compact=True), ASSETS / "readme-compact.jpg", 760, 358)
    languages, w, h = language_list()
    render(languages, ASSETS / "readme-languages-compact.jpg", w, h)
    for name in ("figures", "results", "azure", "comparison"):
        draw(name, False)
        draw(name, True)

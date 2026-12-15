"""Two views of the same scoring graph. Use outlined Geist labels like the wordmark.

The SVGs adapt to the host color scheme without JavaScript or external resources.
"""

from __future__ import annotations

from html import escape

from make_logo import outline

STYLE = """
<style>
    path {shape-rendering:geometricPrecision}
    .paper {fill:#f8f8f7}
    .shade {display:none}
    .wire {fill:none;stroke:#737980;stroke-width:1.8;stroke-linecap:round;stroke-linejoin:round}
    .signal {fill:none;stroke:#2a50c0;stroke-width:1.0}
    .ink {fill:#101215}
    .note {fill:#55595e}
    .ring {fill:#f8f8f7;stroke:#151618;stroke-width:2.1}
    @media (prefers-color-scheme: dark) {
        .paper {fill:#050913}
        .shade {display:inline}
        .wire {stroke:#a1b2c8}
        .signal {stroke:#b5d8ff}
        .ink {fill:#fff}
        .note {fill:#c0cede}
        .ring {fill:#070d19;stroke:#fff}
    }
</style>
<defs>
  <radialGradient id="blue" cx="0" cy="0" r="1" gradientTransform="translate(.18 .16) scale(.64 .9)">
    <stop stop-color="#12265b"/><stop offset="1" stop-color="#12265b" stop-opacity="0"/>
  </radialGradient>
  <radialGradient id="green" cx="0" cy="0" r="1" gradientTransform="translate(.84 .58) rotate(-31) scale(.63 .29)">
    <stop stop-color="#07595b"/><stop offset=".67" stop-color="#104057" stop-opacity=".6"/>
    <stop offset="1" stop-color="#104057" stop-opacity="0"/>
  </radialGradient>
</defs>
<rect width="100%" height="100%" class="paper"/>
<g class="shade" opacity=".7">
  <rect width="100%" height="100%" fill="url(#blue)"/>
  <rect width="100%" height="100%" fill="url(#green)"/>
</g>
"""


class Diagram:
    def __init__(self, compact):
        self.compact = compact
        self.nodes = []
        self.w, self.h = (696, 925) if compact else (1232, 501)

    def path(self, d):
        self.nodes.append(f'<path class="wire" d="{d}"/>')

    def arrow(self, x, y):
        self.path(f"M{x - 7} {y - 6}l7 7l7-7" if self.compact else f"M{x - 5} {y - 5}l5 5l-5 5")

    def dot(self, x, y, kind="ink"):
        r = 7.3 if self.compact else 6
        if kind == "join":
            self.nodes.append(f'<circle class="ring" cx="{x}" cy="{y}" r="10.5"/>')
            r, kind = 5.5, "ink"
        self.nodes.append(f'<circle class="{kind}" cx="{x}" cy="{y}" r="{r}"/>')

    def label(self, x, y, text, anchor="middle", size=None, small=False):
        if not size:
            size = (25 if small else 30) if self.compact else (19 if small else 25.5)
        paths, width, _, _, upem = outline(text, 420 if small else 442, -0.012 if small else -0.023)
        ratio = size / upem
        x -= width * ratio * {"middle": 0.5, "end": 1, "start": 0}[anchor]
        cls = "note" if small else "ink"
        paths = paths.replace("/><path", "/>\n<path")
        self.nodes.append(
            f'<g class="{cls}" transform="translate({x:.2f} {y}) scale({ratio})"><title>{escape(text)}</title>{paths}</g>'
        )

    def signal(self):
        # A small bundle of curves on the audio path echoes the cover.
        width, h, n = (98, 51, 11) if self.compact else (149, 63, 15)
        transform = "translate(227 112) rotate(90)" if self.compact else "translate(75 220)"
        self.nodes.append(f'<g class="signal" transform="{transform}">')
        knots = [
            ((0.16, 0), (0.125, -0.50), (0.26, -0.50)),
            ((0.395, -0.50), (0.443, 1), (0.563, 1)),
            ((0.684, 1), (0.7, -0.42), (0.793, -0.42)),
            ((0.915, -0.42), (0.83, 0), (1, 0)),
        ]
        for i in range(n):
            a = (i / (n - 1) - 0.5) * h
            d = "M0 0"
            for curve in knots:
                d += "C" + " ".join(f"{width * x:.2f} {a * y:.2f}" for x, y in curve)
            self.nodes.append(f'<path d="{d}"/>')
        self.nodes.append("</g>")

    def desktop(self):
        # Sound probabilities and the pronunciation graph meet at the first
        # junction. Prosody from the same model joins at calibration.
        # The recognizer feeds both the frame adapter and the prosody heads.
        self.path("M55 220H490 C564 220 559 299 648 299H990")
        self.path("M246 220 C340 220 288 97 390 97H725 C842 97 770 299 899 299")
        self.path("M55 399H490 C566 399 559 299 648 299")
        for x, y in [(343, 220), (799, 299), (687, 97), (343, 399)]:
            self.arrow(x, y)
        self.signal()
        self.dot(55, 220, "ring")
        self.label(55, 273, "Audio", "start")
        self.dot(55, 399, "ring")
        self.label(55, 449, "Transcript", "start")
        self.dot(246, 220, "ring")
        self.label(246, 273, "ZIPA")
        self.label(246, 305, "52 MB · frozen", small=True)
        self.dot(445, 220)
        self.label(445, 273, "Adapter")
        self.label(445, 305, "Per language", small=True)
        self.dot(445, 399)
        self.label(445, 449, "Dictionary + rules")
        self.dot(548, 97)
        self.label(548, 67, "Prosody")
        self.label(548, 136, "Tone, stress and length", small=True)
        self.dot(689, 299, "join")
        self.label(689, 262, "CTC alignment")
        self.dot(899, 299, "join")
        self.label(899, 349, "Calibration")
        for y, name in [(227, "Sound"), (299, "Word"), (371, "Sentence")]:
            self.path(f"M990 299 C1018 299 1022 {y} 1060 {y}")
            self.dot(1060, y, "ring")
            self.label(1084, y + 8, name, "start", 23)

    def portrait(self):
        # Run the same graph from top to bottom without rotating the labels.
        self.path("M227 98V390C227 475 350 454 350 539V824")
        self.path("M555 98V390C555 475 350 454 350 539")
        self.path("M227 224C135 224 64 227 64 323V546 C64 649 117 665 235 665H350")
        for x, y in [(227, 298), (555, 247), (350, 599), (350, 722)]:
            self.arrow(x, y)
        self.signal()
        for x, name in [(227, "Audio"), (555, "Transcript")]:
            self.label(x, 63, name, size=31)
            self.dot(x, 98, "ring")
        self.dot(227, 224, "ring")
        self.label(257, 219, "ZIPA", "start")
        self.label(257, 258, "52 MB · frozen", "start", small=True)
        self.dot(227, 363)
        self.label(201, 373, "Adapter", "end")
        self.dot(555, 363)
        self.label(523, 351, "Dictionary", "end")
        self.label(523, 388, "+ rules", "end")
        self.dot(350, 539, "join")
        self.label(385, 549, "CTC alignment", "start")
        self.dot(64, 523)
        self.label(97, 512, "Prosody", "start")
        self.label(97, 552, "Tone, stress", "start", small=True)
        self.label(97, 583, "and length", "start", small=True)
        self.dot(350, 665, "join")
        self.label(385, 675, "Calibration", "start")
        self.path("M350 741C350 793 117 745 117 824 M350 741C350 793 583 745 583 824")
        for x, name in [(117, "Sound"), (350, "Word"), (583, "Sentence")]:
            self.dot(x, 824, "ring")
            self.label(x, 879, name)

    def svg(self):
        self.nodes.clear()
        if self.compact:
            self.portrait()
        else:
            self.desktop()
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" viewBox="0 0 {self.w} {self.h}" role="img">\n'
            "<title>Pronunciada scoring architecture</title>\n"
            "<desc>ZIPA and a language adapter estimate sound probabilities. A dictionary and language rules give allowed pronunciations. CTC alignment and prosody both inform the scores for sounds, words and sentences.</desc>\n"
            + STYLE
            + "\n".join(self.nodes)
            + "\n</svg>\n"
        )

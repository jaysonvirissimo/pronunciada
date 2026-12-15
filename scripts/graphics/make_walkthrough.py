"""Rebuild the README animation from a run of docs/examples/score.py.

Run with the published pronunciada package, Playwright, Google Chrome and ffmpeg.
    python scripts/graphics/make_walkthrough.py
The artwork is the Pipecat walkthrough's original Alpine desktop from media/films.
The editor, pointer and timing are animated. The waveform uses the recorded
learner audio and the terminal presents the actual script output.
"""

from __future__ import annotations

import hashlib
import html
import io
import json
import keyword
import subprocess
import sys
import tempfile
import tokenize
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf
from common import ROOT, chrome, font_css
from playwright.sync_api import sync_playwright

OUT = ROOT / "docs/assets"
FILE = ROOT / "docs/examples/score.py"
SAMPLES = ROOT / "site/samples"
REV = "278376b1a406150268734ad52ab7725fdfbd4026"
WALL = f"https://raw.githubusercontent.com/moglearn/pronunciada/{REV}/pipecat/assets/Alpine.png"
SHA256 = "df96dcf0107417823f45351cce8ab7489f4fe9682fed24fca8d590e4d9020b67"
FPS = 20


def highlight(line):
    result, x = "", 0
    for token in tokenize.generate_tokens(io.StringIO(line).readline):
        if not token.string:
            continue
        kind = (
            "kw"
            if keyword.iskeyword(token.string)
            else "str"
            if token.type == tokenize.STRING
            else "fn"
            if token.string in ("Scorer", "score", "min")
            else ""
        )
        result += html.escape(line[x : token.start[1]])
        value = html.escape(token.string)
        result += f'<span class="{kind}">{value}</span>' if kind else value
        x = token.end[1]
    return result


def data():
    lines = FILE.read_text(encoding="utf-8").splitlines()
    if lines[6] != "result = scorer.score(audio, text)":
        raise ValueError("Update the animated line in walkthrough.html")
    output = subprocess.check_output([sys.executable, str(FILE)], cwd=SAMPLES, text=True)
    rows = [row.split() for row in output.splitlines() if row.strip()]
    sample = SAMPLES / rows[0][1]
    words = json.loads(sample.with_suffix(".json").read_text(encoding="utf-8"))["result"]["words"]
    if len(rows) != 5 or len(rows[-1]) != 5 or rows[1][1:] != [w["text"] for w in words]:
        raise ValueError("Recording and transcript do not match")
    signal, rate = sf.read(sample, always_2d=True)
    wave = signal[round(words[0]["start"] * rate) : round(words[-1]["end"] * rate)].mean(axis=1)
    peaks = np.array([np.abs(chunk).max() for chunk in np.array_split(wave, 27)])
    bars = np.rint(7 + 38 * (peaks / peaks.max()) ** 0.75).tolist()
    return {
        "lines": list(map(highlight, lines[:8])),
        "output": rows,
        "bars": bars,
        "words": [{"start": w["start"], "end": w["end"]} for w in words],
    }


def frame_list(compact):
    # Sample motion at 20 fps, coalescing the pauses to keep the renderer fast.
    t0 = 0 if compact else 3.35
    moving = [(0.24, 3.35)] if not compact else []
    moving += [(t0, t0 + 1.65), (t0 + 1.85, t0 + 5.35)]
    ts = [0]
    for a, b in moving:
        ts.extend(range(round(a * FPS), round(b * FPS)))
    return sorted(set(ts + [round((t0 + 5.50) * FPS), round((t0 + 8.50) * FPS)]))


def capture(browser, source, payload, compact, work):
    w, h = (720, 784) if compact else (1280, 720)
    page = browser.new_page(viewport={"width": w, "height": h}, device_scale_factor=1)
    page.goto(source.as_uri())
    page.evaluate("document.fonts.ready")
    page.evaluate("d=>init(d)", payload)
    suffix = "-compact" if compact else ""
    folder = work / ("narrow" if compact else "wide")
    folder.mkdir()
    ticks = frame_list(compact)
    for i, tick in enumerate(ticks):
        page.evaluate("t=>seek(t)", tick / FPS)
        frame = page.screenshot()
        end = ticks[i + 1] if i + 1 < len(ticks) else tick + 1
        path = folder / f"{tick:04}.png"
        path.write_bytes(frame)
        for repeat in range(tick + 1, end):
            (folder / f"{repeat:04}.png").hardlink_to(path)
    page.close()
    # Reduced-motion variants show the entire result without an animated GIF.
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(path),
            "-frames:v",
            "1",
            "-q:v",
            "3",
            "-update",
            "1",
            str(OUT / f"readme-walkthrough{suffix}.jpg"),
        ],
        check=True,
    )
    # A fixed palette and ordered dithering keep the static wallpaper perfectly still.
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-framerate",
            str(FPS),
            "-i",
            str(folder / "%04d.png"),
            "-filter_complex",
            "split[s][c];[s]palettegen[p];[c][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
            "-loop",
            "0",
            str(OUT / f"readme-walkthrough{suffix}.gif"),
        ],
        check=True,
    )


def main():
    payload = data()
    with tempfile.TemporaryDirectory() as directory, sync_playwright() as play:
        work = Path(directory)
        image = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else work / "Alpine.png"
        if not image.exists() and len(sys.argv) == 1:
            urllib.request.urlretrieve(WALL, image)
        if hashlib.sha256(image.read_bytes()).hexdigest() != SHA256:
            raise ValueError("The walkthrough artwork has changed")
        source = work / "index.html"
        template = Path(__file__).with_name("walkthrough.html").read_text(encoding="utf-8")
        source.write_text(
            template.replace("/* FONTS */", font_css()).replace("ALPINE", image.as_uri()), encoding="utf-8"
        )
        browser = play.chromium.launch(executable_path=chrome(), chromium_sandbox=True)
        for compact in (False, True):
            capture(browser, source, payload, compact, work)
        browser.close()


if __name__ == "__main__":
    main()

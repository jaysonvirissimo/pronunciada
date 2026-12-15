"""Animate docs/examples/score.py and its real terminal report.

    python scripts/graphics/make_walkthrough.py

Requires pronunciada 1.4.0, Playwright, Chrome and ffmpeg. The two layouts
reflow the same program and ANSI report. No editor or terminal recording files
are needed. The background and terminal palette come from make_cli_gif.py.
"""

from __future__ import annotations

import ast
import html
import io
import keyword
import os
import re
import subprocess
import sys
import tempfile
import tokenize
from pathlib import Path

from common import ROOT, chrome, font_css
from playwright.sync_api import sync_playwright

OUT = ROOT / "docs/assets"
FILE = ROOT / "docs/examples/score.py"
SAMPLES = ROOT / "site/samples"
FPS = 20
ANSI = re.compile(r"\x1b\[([0-9;]+)m(.*?)\x1b\[0m")


def highlight(source):
    """Keep Python's spaces and line breaks, including those within a call."""
    lines = source.splitlines()
    styles = [[] for _ in lines]
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if not token.string.strip():
            continue
        kind = (
            "kw"
            if keyword.iskeyword(token.string)
            else "str"
            if token.type == tokenize.STRING
            else "fn"
            if token.string in ("Scorer", "score", "print", "render")
            else ""
        )
        if kind:
            line, col = token.start
            styles[line - 1].append((col, token.end[1], kind))
    for i, row in enumerate(styles):
        for begin, end, style in reversed(row):
            line = lines[i]
            lines[i] = line[:begin] + f'<span class="{style}">' + html.escape(line[begin:end]) + "</span>" + line[end:]
    return lines


def program(compact):
    original = FILE.read_text(encoding="utf-8")
    source = original
    if compact:
        source = (
            source.replace("import Scorer, report", "import (\n    Scorer, report\n)")
            .replace('"It was a beautiful day for a float"', '("It was a beautiful "\n        "day for a float")')
            .replace("scorer.score(audio, text)", "scorer.score(\n    audio, text\n)")
            .replace("report.render(result, color=True)", "report.render(\n    result, color=True\n)")
        )
        if ast.dump(ast.parse(source)) != ast.dump(ast.parse(original)):
            raise ValueError("Compact example no longer matches score.py")
    lines = source.splitlines()
    target = "    audio, text" if compact else "result = scorer.score(audio, text)"
    index = lines.index(target)
    return {"lines": highlight(source), "index": index, "typed": target, "prefix": 4 if compact else 9}


def run_example():
    env = dict(os.environ, COLUMNS="80", FORCE_COLOR="1")
    env.pop("NO_COLOR", None)

    def capture(*args):
        return subprocess.check_output([sys.executable, *args], cwd=SAMPLES, env=env, text=True).rstrip()

    output = capture(str(FILE))
    cli = capture(
        "-m", "pronunciada", "check", "en-learner-1.mp3", "It was a beautiful day for a float", "--lang", "en"
    )
    if output != cli:
        raise ValueError("The walkthrough and pronunciada check no longer give the same report")
    return output


def report_html(output, compact):
    # Interpret the CLI's SGR colors with the palette of terminal-1-2-0.webp.
    # Only line wrapping and indentation change between the two layouts.
    def styled(match):
        codes = " ".join("s" + code for code in match[1].split(";"))
        return f'<span class="{codes}">{match[2]}</span>'

    rows = output.splitlines()
    if len(rows) != 7 or any(rows[i] for i in (1, 3)):
        raise ValueError("Check the line wrapping of the terminal report")
    if compact:
        rows[0] = rows[0].replace("   \x1b[2m", "\n\x1b[2m").replace(" · accuracy", "\naccuracy")
        rows[2] = rows[2].lstrip()
        # Break after the word score and after each group of four sounds.
        for i in (4, 5, 6):
            spans = list(ANSI.finditer(rows[i]))
            head = rows[i][: spans[1].end()].lstrip()
            groups = ["  ".join(v[0] for v in spans[j : j + 4]) for j in range(2, len(spans), 4)]
            rows[i] = head + "\n  " + "\n  ".join(groups)
    result = "\n".join(rows)
    if result.split() != output.replace(" · accuracy", " accuracy" if compact else " · accuracy").split():
        raise ValueError("Reflow changed the terminal output")
    return ANSI.sub(styled, html.escape(result)).splitlines()


def template(work):
    path = work / "index.html"
    source = Path(__file__).with_name("walkthrough.html").read_text(encoding="utf-8")
    path.write_text(
        source.replace("/* FONTS */", font_css()).replace("GRADIENT", (ROOT / "site/assets/gradient.jpg").as_uri()),
        encoding="utf-8",
    )
    return path


def setup(browser, source, output, compact):
    w, h = (420, 500) if compact else (920, 402)
    page = browser.new_page(viewport={"width": w, "height": h}, device_scale_factor=2)
    page.goto(source.as_uri())
    page.evaluate("p=>init(p)", {**program(compact), "output": report_html(output, compact), "compact": compact})
    # Wait for the editor fonts and JPEG before capturing even the first frame.
    page.evaluate(
        """async src => {
            seek(0);
            const backdrop = new Image();
            backdrop.src = src;
            await Promise.all([backdrop.decode(), document.fonts.ready]);
            await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
        }""",
        (ROOT / "site/assets/gradient.jpg").as_uri(),
    )
    return page


def capture(page, folder, name):
    folder.mkdir()
    # Only the first 6.2 s move. The GIF's final delay holds the complete report.
    previous = None
    for tick in range(125):
        page.evaluate("t=>seek(t)", tick / FPS)
        fits = page.evaluate("""[...document.querySelectorAll('#code,#shell')].every(el=>
            el.scrollWidth <= el.clientWidth && el.offsetTop + el.offsetHeight < el.parentElement.clientHeight - 10)""")
        if not fits:
            raise ValueError(f"Clipped terminal frame at {tick / FPS}s")
        frame = page.screenshot()
        target = folder / f"{tick:04}.png"
        if frame != previous:
            target.write_bytes(frame)
            previous = frame
            last = target
        else:
            target.hardlink_to(last)
    # Use the same final frame as the still for prefers-reduced-motion.
    (OUT / f"{name}.png").write_bytes(target.read_bytes())
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-framerate",
            str(FPS),
            "-i",
            str(folder / "%04d.png"),
            "-filter_complex",
            "split[s][c];[s]palettegen[p];[c][p]paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle",
            "-final_delay",
            "500",
            "-loop",
            "0",
            str(OUT / f"{name}.gif"),
        ],
        check=True,
    )


def main():
    output = run_example()
    with tempfile.TemporaryDirectory() as folder, sync_playwright() as play:
        work = Path(folder)
        source = template(work)
        # Software rasterization keeps the gradient identical between frames.
        # Dithering tiny GPU rounding changes would otherwise inflate the GIF.
        browser = play.chromium.launch(executable_path=chrome(), chromium_sandbox=True, args=["--disable-gpu"])
        for compact in (False, True):
            name = "readme-terminal-compact" if compact else "readme-terminal"
            page = setup(browser, source, output, compact)
            capture(page, work / name, name)
            page.close()
        browser.close()


if __name__ == "__main__":
    main()

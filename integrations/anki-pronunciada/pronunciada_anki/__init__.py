"""Pronunciada for Anki: record yourself saying the card and see how each word scored.

During review press the shortcut (or right-click the card, "Check my pronunciation"), read the
card's sentence aloud and stop the recording. The words appear under the card, each with its score.
The recording is scored on this computer by the Pronunciada Python package, which the add-on starts
in the background (`pronunciada serve`); nothing is sent to the internet.
"""
from __future__ import annotations

import atexit
import html
import json
import os
import re
import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request

from aqt import gui_hooks, mw
from aqt.qt import QAction, QKeySequence
from aqt.sound import record_audio
from aqt.utils import showWarning, tooltip

LANGUAGES = ("de", "en", "es", "fr", "it", "ja", "ko", "pt", "ru", "zh")
INSTALL_HINT = (
    "Pronunciada for Anki needs the Pronunciada program on this computer.\n\n"
    "Install it once in a terminal:\n\n    pip install pronunciada\n\n"
    "(or: uv tool install pronunciada). Then try again. If it is installed somewhere unusual, put "
    "the full path of the 'pronunciada' program in this add-on's configuration, under \"command\"."
)

_server: dict = {"proc": None, "url": None}


def config() -> dict:
    return mw.addonManager.getConfig(__name__) or {}


# ---------------------------------------------------------------------------- the local scorer
def find_command(cfg: dict) -> list[str] | None:
    """The command that runs Pronunciada. Anki started from the Dock has a short PATH, so the usual
    install folders are looked at as well."""
    given = (cfg.get("command") or "").strip()
    if given:
        return [os.path.expanduser(given)]
    home = os.path.expanduser("~")
    folders = [os.path.join(home, ".local", "bin"), "/opt/homebrew/bin", "/usr/local/bin",
               os.path.join(home, "Library", "Python", "3.12", "bin"), os.path.join(home, "Library", "Python", "3.13", "bin"),
               os.path.join(home, "AppData", "Roaming", "Python", "Scripts")]
    path = os.pathsep.join([os.environ.get("PATH", "")] + folders)
    exe = shutil.which("pronunciada", path=path)
    if exe:
        return [exe]
    uvx = shutil.which("uvx", path=path)
    if uvx:
        return [uvx, "--from", "pronunciada", "pronunciada"]
    return None


def healthy(url: str) -> bool:
    try:
        with urllib.request.urlopen(url + "/healthz", timeout=2) as r:
            return json.load(r).get("status") == "ok"
    except Exception:
        return False


def server_url(cfg: dict) -> str:
    """The address of a running scorer; starts one on this computer the first time. Blocking: call
    it from a background task."""
    given = (cfg.get("server_url") or "").strip().rstrip("/")
    if given:
        if not healthy(given):
            raise RuntimeError(f"No Pronunciada server answers at {given}.")
        return given
    if _server["url"] and _server["proc"] is not None and _server["proc"].poll() is None:
        return _server["url"]
    cmd = find_command(cfg)
    if not cmd:
        raise RuntimeError(INSTALL_HINT)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    flags = subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0
    try:
        proc = subprocess.Popen(cmd + ["serve", "--host", "127.0.0.1", "--port", str(port)],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=flags)
    except OSError as e:
        raise RuntimeError(f"Could not start Pronunciada ({e}).\n\n{INSTALL_HINT}") from e
    url = f"http://127.0.0.1:{port}"
    deadline = time.time() + 120          # the first start may download the 52 MB model
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError("Pronunciada stopped right after starting.\n\n" + INSTALL_HINT)
        if healthy(url):
            _server.update(proc=proc, url=url)
            return url
        time.sleep(0.3)
    proc.terminate()
    raise RuntimeError("Pronunciada did not start within two minutes.")


def stop_server() -> None:
    proc, _server["proc"], _server["url"] = _server["proc"], None, None
    if proc is not None and proc.poll() is None:
        proc.terminate()


def score(path: str, text: str, lang: str, cfg: dict) -> dict:
    url = server_url(cfg)
    query = urllib.parse.urlencode({"text": text, "lang": lang, "strictness": cfg.get("strictness", 0.5)})
    with open(path, "rb") as f:
        req = urllib.request.Request(f"{url}/v1/score?{query}", data=f.read(), method="POST",
                                     headers={"Content-Type": "application/octet-stream"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        try:
            reason = json.load(e).get("error")
        except Exception:
            reason = None
        raise RuntimeError(reason or f"The scorer answered with an error ({e.code}).") from e


# ---------------------------------------------------------------------------- the card
def clean(text: str) -> str:
    text = re.sub(r"\[sound:[^\]]*\]", " ", text)
    text = re.sub(r"<(br|/div|/p|/li)[^>]*>", " ", text, flags=re.I)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"\{\{c\d+::(.*?)(::.*?)?\}\}", r"\1", text)
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def card_text(card, cfg: dict) -> str:
    """The sentence to read: the configured field if the note has it, else the note's first field
    that has text."""
    note = card.note()
    for name in [cfg.get("field") or ""] + list(cfg.get("fields") or []):
        if name and name in note:
            t = clean(note[name])
            if t:
                return t
    for value in note.values():
        t = clean(value)
        if t:
            return t
    return ""


def card_language(card, cfg: dict) -> str:
    """By deck name, then by note type name (`languages` in the configuration), else `language`."""
    table = cfg.get("languages") or {}
    deck = mw.col.decks.name(card.did)
    names = [deck] + [deck.rsplit("::", k)[0] for k in range(1, deck.count("::") + 1)] + [card.note_type()["name"]]
    for n in names:
        if n in table:
            return table[n]
    return cfg.get("language") or "en"


def result_html(res: dict) -> str:
    def shade(p: float) -> str:
        return "#1a7f37" if p >= 0.75 else "#9a6700" if p >= 0.5 else "#cf222e"

    words = "".join(
        f'<span style="display:inline-block;margin:0 .35em .3em 0;color:{shade(w["prob"])}">'
        f'{html.escape(w["text"])}<sub style="font-size:.55em;opacity:.8"> {round(100 * w["prob"])}</sub></span>'
        for w in res.get("words", []))
    notes = [html.escape(str(x)) for x in (res.get("audio") or {}).get("issues", [])]
    note = f'<div style="font-size:.6em;opacity:.75;margin-top:.3em">Recording: {", ".join(notes)}</div>' if notes else ""
    return (f'<div style="font-size:.75em;opacity:.7;margin-bottom:.3em">Pronunciation {round(100 * res.get("prob", 0))} %</div>'
            f'<div>{words}</div>{note}')


def show(reviewer, inner: str) -> None:
    js = ("(function(){var d=document.getElementById('pronunciada-result');if(!d){d=document.createElement('div');"
          "d.id='pronunciada-result';d.style.cssText='margin:1.2em auto 0;padding-top:.8em;border-top:1px solid rgba(128,128,128,.4);max-width:40em';"
          "(document.getElementById('qa')||document.body).appendChild(d);}d.innerHTML=%s;d.scrollIntoView({block:'nearest'});})();" % json.dumps(inner))
    reviewer.web.eval(js)


def check_pronunciation() -> None:
    reviewer = mw.reviewer
    card = reviewer.card
    if mw.state != "review" or card is None:
        tooltip("Open a card first.")
        return
    cfg = config()
    text, lang = card_text(card, cfg), card_language(card, cfg)
    if not text:
        tooltip("This card has no text to read.")
        return
    if lang not in LANGUAGES:
        showWarning(f"Pronunciada has no language '{lang}'. Use one of: {', '.join(LANGUAGES)}.", title="Pronunciada")
        return

    def recorded(path: str) -> None:
        if not path:
            return
        show(reviewer, '<div style="font-size:.75em;opacity:.7">Scoring…</div>')

        def done(fut) -> None:
            if mw.reviewer.card is None or mw.reviewer.card.id != card.id:
                return                       # the learner moved on
            try:
                show(reviewer, result_html(fut.result()))
            except Exception as e:
                show(reviewer, "")
                showWarning(str(e), title="Pronunciada")

        mw.taskman.run_in_background(lambda: score(path, text, lang, cfg), done)

    record_audio(mw, mw, False, recorded)


# ---------------------------------------------------------------------------- wiring
def add_shortcut(state: str, shortcuts: list) -> None:
    if state == "review":
        shortcuts.append((config().get("shortcut") or "Ctrl+Shift+P", check_pronunciation))


def add_menu(reviewer, menu) -> None:
    menu.addSeparator()
    menu.addAction("Check my pronunciation").triggered.connect(lambda *_: check_pronunciation())


action = QAction("Check my pronunciation", mw)
action.triggered.connect(lambda *_: check_pronunciation())
mw.form.menuTools.addAction(action)
gui_hooks.state_shortcuts_will_change.append(add_shortcut)
gui_hooks.reviewer_will_show_context_menu.append(add_menu)
gui_hooks.profile_will_close.append(stop_server)
atexit.register(stop_server)

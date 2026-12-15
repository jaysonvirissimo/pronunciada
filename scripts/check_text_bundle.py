"""Compare the browser demo's text reader with the library, on a list of sentences.

    python scripts/check_text_bundle.py --bundle DIR --lang ja --sentences FILE.json

DIR is what scripts/make_text_bundle.py wrote, FILE.json a list of strings. Each sentence goes
through the handler of scripts/text_targets_server.py twice: here in Python, and in Node inside
Pyodide exactly as the page's worker runs it (scripts/check_text_bundle.mjs). The two answers
(status and body) must be the same, for texts that are refused too. Needs Node 20 or newer.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--lang", required=True)
    ap.add_argument("--sentences", type=Path, required=True)
    a = ap.parse_args()
    os.environ["PRONUNCIADA_CORS_BY_PROXY"] = "1"
    import text_targets_server as server

    sentences = json.loads(a.sentences.read_text(encoding="utf-8"))
    native = []
    for text in sentences:
        body = json.dumps({"text": text, "lang": a.lang}).encode()
        status, _headers, answer = server.handle("POST", "/v1/targets", {}, body)
        native.append([status, json.loads(answer)])
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "out.json"
        subprocess.run(["node", str(ROOT / "scripts/check_text_bundle.mjs"), str(a.bundle), str(a.bundle / "pyodide"),
                        a.lang, str(a.sentences), str(out)], check=True)
        engine = json.loads(out.read_text(encoding="utf-8"))
    different = [i for i, (x, y) in enumerate(zip(native, engine)) if x != y]
    print(f"{a.lang}: {len(sentences)} sentences, {len(different)} different")
    for i in different[:5]:
        print("  ", repr(sentences[i])[:80], native[i][0], engine[i][0])
    return 1 if different or len(native) != len(engine) else 0


if __name__ == "__main__":
    raise SystemExit(main())

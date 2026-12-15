"""Package the text front-end so the demo page can run it in the browser (Pyodide), with no server.

    python scripts/make_text_bundle.py --pyodide DIR --ja-wheel FILE --zh-wheels DIR
                                       [--dest cpp/build-wasm-simd/install/bin/wasm/text]

Writes into --dest:
    pyodide/               the Pyodide runtime and the packages the text code needs (numpy; for
                           Japanese pydantic and what it needs), copied from the npm package `pyodide`
    core.zip               pronunciada's Python files, the handler of scripts/text_targets_server.py,
                           the small data files every language reads, and the stand-in for the two
                           tiny models inside pyopenjtalk-plus (cpp/wasm/text/nani_shim.py)
    data-<lang>.zip        that language's dictionaries (pronunciada/data/lex)
    wheels/                pyopenjtalk-plus built for Pyodide (cpp/wasm/text/build-ja-wheel.sh) and the
                           three pure-Python packages Mandarin needs
    manifest.json          what the page downloads for each language, with sizes

    README.txt             what is inside and under which licenses

The page's worker (cpp/wasm/text-worker.js) reads manifest.json. The text code that runs in the
browser is the same code the Python library runs; scripts/check_text_bundle.py compares the two.
"""
from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LANGS = ("en", "de", "es", "fr", "it", "ja", "ko", "pt", "ru", "zh")
PYODIDE_VERSION = "314.0.8"
RUNTIME = ("pyodide.mjs", "pyodide.asm.mjs", "pyodide.asm.wasm", "python_stdlib.zip", "pyodide-lock.json")
# Dictionaries each language reads (German falls back to the English one for English words).
LEX = {
    "en": ("en.tsv.gz", "en_lts.tsv.gz"),
    "de": ("de.tsv.gz", "de_lts.tsv.gz", "en.tsv.gz", "en_lts.tsv.gz"),
    "es": ("es_words.txt.gz",),
    "fr": ("fr.tsv.gz", "fr_lts.tsv.gz"),
    "it": ("it.tsv.gz", "it_lts.tsv.gz"),
    "pt": ("pt.tsv.gz",),
    "ru": ("ru.tsv.gz", "ru_stress.tsv.gz", "ru_stress_extra.tsv.gz", "ru_stress_fix.tsv.gz", "ru_vowels.json"),
    "ja": (), "ko": (), "zh": (),
}
# Pyodide packages loaded by name (they come from pyodide/ with the files they need).
PACKAGES = {lang: ["numpy"] for lang in LANGS}
PACKAGES["ja"] = ["numpy", "pydantic"]
ZH_WHEELS = ("jieba-", "pypinyin-", "opencc_python_reimplemented-")
CREDITS = """\
The text reader of the Pronunciada browser demo: what a typed sentence needs to become its expected
sounds, on the visitor's device. Each wheel carries its own license file.

pyodide/   Pyodide {version} (MPL-2.0) with CPython (PSF License), and from its distribution:
           numpy (BSD-3-Clause), pydantic and pydantic-core (MIT), typing-extensions (PSF License),
           typing-inspection (MIT), annotated-types (MIT)
core.zip   Pronunciada's Python files and data (Apache-2.0; the dictionaries: pronunciada/data/lex/LICENSE.txt)
wheels/    pyopenjtalk-plus (MIT), built for Pyodide with one change (see cpp/wasm/text in the
           repository). It contains Open JTalk (Modified BSD license, Nagoya Institute of Technology)
           and its dictionary (see pyopenjtalk/dictionary/COPYING inside the wheel).
           jieba (MIT), pypinyin (MIT), opencc-python-reimplemented (Apache-2.0)
"""
FIXED = (1980, 1, 1, 0, 0, 0)   # the same bytes on every run


def add(z: zipfile.ZipFile, name: str, data: bytes) -> None:
    info = zipfile.ZipInfo(name, FIXED)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o644 << 16
    z.writestr(info, data, compresslevel=9)


def wheel_requirements(lock: dict, names: list[str]) -> list[str]:
    """The lock-file entries of `names` and everything they depend on."""
    seen, todo = [], list(names)
    while todo:
        n = todo.pop().replace("_", "-").lower()   # the lock file writes a dependency either way
        if n in seen:
            continue
        seen.append(n)
        todo += lock["packages"][n]["depends"]
    return sorted(seen)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dest", type=Path, default=ROOT / "cpp/build-wasm-simd/install/bin/wasm/text")
    ap.add_argument("--pyodide", type=Path, required=True, help=f"the unpacked npm package pyodide ({PYODIDE_VERSION}), "
                    "with the wheels of numpy and pydantic and what they need next to it")
    ap.add_argument("--ja-wheel", type=Path, required=True, help="pyopenjtalk-plus built by cpp/wasm/text/build-ja-wheel.sh")
    ap.add_argument("--zh-wheels", type=Path, required=True, help="folder with the jieba, pypinyin and opencc wheels")
    ap.add_argument("--nani", type=Path, default=ROOT / "cpp/wasm/text/nani_params.json",
                    help="the parameters cpp/wasm/text/export_nani.py writes (a copy is in the repository)")
    a = ap.parse_args()
    d = a.dest
    if d.exists():
        shutil.rmtree(d)
    (d / "pyodide").mkdir(parents=True)
    (d / "wheels").mkdir()

    version = json.loads((a.pyodide / "package.json").read_text(encoding="utf-8"))["version"]
    if version != PYODIDE_VERSION:
        raise SystemExit(f"pyodide {version} found, {PYODIDE_VERSION} expected (the Japanese wheel is built for it)")
    lock = json.loads((a.pyodide / "pyodide-lock.json").read_text(encoding="utf-8"))
    files = {lang: [] for lang in LANGS}
    runtime = []
    for f in RUNTIME:
        shutil.copy(a.pyodide / f, d / "pyodide" / f)
        runtime.append(f"pyodide/{f}")
    for lang in LANGS:
        for name in wheel_requirements(lock, PACKAGES[lang]):
            f = lock["packages"][name]["file_name"]
            if not (a.pyodide / f).exists():
                raise SystemExit(f"{f} is not in {a.pyodide}: load it once with pyodide.loadPackage('{name}') in Node")
            shutil.copy(a.pyodide / f, d / "pyodide" / f)
            (runtime if name in wheel_requirements(lock, ["numpy"]) else files[lang]).append(f"pyodide/{f}")
    runtime = sorted(set(runtime))

    pkg = ROOT / "pronunciada"
    with zipfile.ZipFile(d / "core.zip", "w") as z:
        for p in sorted(pkg.rglob("*.py")):
            add(z, p.relative_to(ROOT).as_posix(), p.read_bytes())
        for rel in ("data/zipa_tokens.txt", "data/cjk/zh_neutral.txt", "data/cjk/zh_tw_tones.txt",
                    "data/lex/LICENSE.txt", "data/lex/SOURCES-eu.txt"):
            add(z, f"pronunciada/{rel}", (pkg / rel).read_bytes())
        add(z, "text_targets_server.py", (ROOT / "scripts/text_targets_server.py").read_bytes())
        add(z, "nani_shim.py", (ROOT / "cpp/wasm/text/nani_shim.py").read_bytes())
        add(z, "nani_params.json", a.nani.read_bytes())
    for lang in LANGS:
        if LEX[lang]:
            with zipfile.ZipFile(d / f"data-{lang}.zip", "w") as z:
                for f in LEX[lang]:
                    add(z, f"pronunciada/data/lex/{f}", (pkg / "data/lex" / f).read_bytes())
            files[lang].append(f"data-{lang}.zip")
    shutil.copy(a.ja_wheel, d / "wheels" / a.ja_wheel.name)
    files["ja"].append(f"wheels/{a.ja_wheel.name}")
    for prefix in ZH_WHEELS:
        found = sorted(a.zh_wheels.glob(prefix + "*.whl"))
        if len(found) != 1:
            raise SystemExit(f"one {prefix}*.whl expected in {a.zh_wheels}, found {len(found)}")
        shutil.copy(found[0], d / "wheels" / found[0].name)
        files["zh"].append(f"wheels/{found[0].name}")

    (d / "README.txt").write_text(CREDITS.format(version=version), encoding="utf-8")

    def size(paths):
        return sum((d / p).stat().st_size for p in paths)

    shared = runtime + ["core.zip"]
    manifest = {
        "pyodide": version,
        "shared": {"files": shared, "bytes": size(shared)},
        "languages": {lang: {"files": files[lang], "bytes": size(files[lang]), "packages": PACKAGES[lang]}
                      for lang in LANGS},
    }
    (d / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print("shared", round(manifest["shared"]["bytes"] / 1e6, 1), "MB;",
          {lang: round(v["bytes"] / 1e6, 1) for lang, v in manifest["languages"].items()}, "MB ->", d)


if __name__ == "__main__":
    main()

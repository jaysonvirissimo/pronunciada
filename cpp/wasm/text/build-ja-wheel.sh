#!/bin/sh
# Builds pyopenjtalk-plus (Open JTalk with its dictionary) as a wheel for Pyodide, the Python that
# runs in the browser, so the demo page can read Japanese text without a server.
#
#   sh cpp/wasm/text/build-ja-wheel.sh <work folder> <output folder>
#
# Needs: Python 3.14, cmake, and pyodide-build with its cross-build environment and compiler:
#   pip install pyodide-build cython
#   pyodide xbuildenv install 314.0.8 && pyodide xbuildenv install-emscripten
#   . "$(pyodide config get emsdk_dir 2>/dev/null || echo <xbuildenv>/emsdk)/emsdk_env.sh"
#
# One change to the source: it stores C pointers in 64-bit integers, and a browser has 32-bit
# pointers (pyopenjtalk-pointer-size.patch). Without it every second morpheme comes out empty.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=$1
OUT=$2
VERSION=0.4.1.post10
SHA256=cda6a562a9cb80fbc21d151f0f0264ecd368afa3dfee51dbd7bcfdcb57df5e40
URL=https://files.pythonhosted.org/packages/29/5d/966296aac74e8fa5c9c586f82df920b9d629da5968f5a86a27b286688f6c/pyopenjtalk_plus-$VERSION.tar.gz
mkdir -p "$WORK" "$OUT"
cd "$WORK"
[ -f "pyopenjtalk_plus-$VERSION.tar.gz" ] || curl -sLO "$URL"
echo "$SHA256  pyopenjtalk_plus-$VERSION.tar.gz" | shasum -a 256 -c -
rm -rf "pyopenjtalk_plus-$VERSION"
tar xzf "pyopenjtalk_plus-$VERSION.tar.gz"
cd "pyopenjtalk_plus-$VERSION"
patch -p1 < "$HERE/pyopenjtalk-pointer-size.patch"
rm -f pyopenjtalk/openjtalk.cpp   # made again by Cython from the patched .pyx
pyodide build . -o "$OUT"

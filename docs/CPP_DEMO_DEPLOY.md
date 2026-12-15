# Deploying the browser demo

The demo is a static page that scores recordings on the visitor's device (`cpp/wasm/`). A sentence
the visitor types is turned into its expected sounds on the device too: the library's own text code
runs in the page, in a worker (section 5). Neither the recording nor the text leaves the device, and
the page needs no server.

## 1. Build the page

```bash
./cpp/build-wasm-simd.sh
```

```bash
python scripts/make_cpp_demo.py
```

```bash
python scripts/make_text_bundle.py --pyodide DIR --ja-wheel FILE --zh-wheels DIR
```

The last command adds the text reader (section 5). The page is then in `cpp/build-wasm-simd/install/bin/wasm/`.

## 2. What goes to the static host

| file | size | notes |
|---|---|---|
| `index.html`, `app.js`, `pronunciada.js` | small | the page |
| `pronunciada-wasm-main.js`, `pronunciada-wasm-main.wasm` | 0.1 MB, 13.1 MB | the scorer |
| `ort/` (`ort.wasm.min.mjs`, `ort-wasm-simd-threaded.mjs`, `ort-wasm-simd-threaded.wasm`, `README.txt`) | 14.9 MB | onnxruntime-web (MIT), used only when the page is cross-origin isolated |
| `models/pronunciada-<lang>.bin` | 3.1 to 10.7 MB each | the ten language files |
| `sentences.json`, `samples/` | 0.1 MB, 3.6 MB | the ready-made sentences and the "measure this device" recordings |
| `text-worker.js`, `text-engine.mjs`, `text/` | 81 MB in all | the text reader for typed sentences; a visitor downloads 17 MB plus the language's part, and only after typing a sentence |
| `_headers` | small | the two headers below, for hosts that read this file |

Leave out `models/model.onnx` when the host limits file size (Cloudflare static assets: 25 MiB per
file), and always leave out `tests/` (the WebAssembly check, about 185 MB), `selftest.html` and
`selftest.js`.

## 3. The model

The speech model (`model.onnx`, 52.3 MB) is too large for hosts with a per-file limit. Put it in
object storage or on a model hub and set `MODEL_URL` at the top of `app.js` to its address. The
page fetches it with a CORS request and no credentials, so the place it comes from must send
`Access-Control-Allow-Origin` (for the page's origin, or `*`). Under the isolation headers a
download without CORS is blocked. The file is the scoring copy of the model
(`model.q4.scoring.onnx`, the one `make_cpp_demo.py` copies), not the plain `model.q4.onnx`.

## 4. The two headers

The threaded build needs the page to be cross-origin isolated. Every path of the page must be
served with:

```
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
```

`cpp/wasm/_headers` sets them on hosts that read a `_headers` file (Cloudflare, Netlify). Without
them the page still works, on one thread. Under them, nothing from another site may be embedded
without CORS or `Cross-Origin-Resource-Policy: cross-origin` (images, scripts, iframes, video
players).

## 5. Typed sentences

A typed sentence needs the text front-end: numbers and dates read out, dictionaries, and for
Japanese and Mandarin a word segmenter. In the page this is the same Python code the library runs,
inside [Pyodide](https://pyodide.org) (Python compiled to WebAssembly), in a worker
(`text-worker.js`, `text-engine.mjs`). `scripts/make_text_bundle.py` writes what it reads into
`text/`:

| part | download | what it is |
|---|---|---|
| shared | 16.9 MB | Pyodide 314.0.8, numpy, and `core.zip` (pronunciada's Python files) |
| English, Spanish, French, Italian, Portuguese, Russian | 0.2 to 1.6 MB | the language's dictionaries |
| German | 5.4 MB | its dictionaries, and the English ones for English words |
| Korean | nothing more | |
| Mandarin | 20.6 MB | jieba, pypinyin and opencc (pure Python wheels) |
| Japanese | 27.0 MB | pyopenjtalk-plus with the Open JTalk dictionary, and pydantic |

Nothing of this is fetched until the visitor types a sentence; then the shared part and that
language's part are downloaded once (the browser keeps them). On a laptop the first sentence takes
1 to 2 s after the download and later ones a few milliseconds. Memory: about 100 MB for most
languages, about 210 MB for Japanese (measured in Node).

What `make_text_bundle.py` needs:

- `--pyodide`: the unpacked npm package `pyodide` 314.0.8, with the wheels of numpy and pydantic and
  what they need next to it (loading them once in Node with `loadPackage` puts them there).
- `--ja-wheel`: pyopenjtalk-plus built for Pyodide by `cpp/wasm/text/build-ja-wheel.sh`. The build
  applies one change (`pyopenjtalk-pointer-size.patch`): the source keeps C pointers in 64-bit
  integers, and WebAssembly has 32-bit pointers.
- `--zh-wheels`: a folder with the wheels of jieba 0.42.1 (PyPI has only its source; `pip wheel`
  makes one), pypinyin and opencc-python-reimplemented.
- `cpp/wasm/text/nani_params.json` (already in the repository): the parameters of the two small
  models pyopenjtalk-plus uses to read 何, written by `export_nani.py` from pyopenjtalk-plus
  0.4.1.post10. The page has no ONNX Runtime for Python, so
  `cpp/wasm/text/nani_shim.py` evaluates them in plain Python; `check_nani.py` compares it with
  ONNX Runtime on every possible input (6,039,264).

`scripts/check_text_bundle.py` runs the bundle in Node and compares its answers with the library's
on a list of sentences. On 3,876 sentences in the ten languages (FLEURS sentences, numbers and dates,
and texts that must be refused) every answer was the same.

The 25 MiB per-file limit of Cloudflare static assets holds: the largest file is the Japanese wheel
(23.9 MiB).

### A text server instead

`scripts/text_targets_server.py` does the same on a server, for a host that should not carry `text/`.
The page uses it only when `text/manifest.json` is absent and `TARGETS_URL` in `app.js` is set to
the server's `/v1/targets` address. With neither, the typing box is hidden.

The server: `GET /health` returns 200; `POST /v1/targets` with `{"text": "...", "lang": "en"}`
returns the target. Texts over 200 characters are refused. The text is not logged.
`cpp/wasm/text-server/Dockerfile` builds it as an AWS Lambda container image (the command is in its
header; Lambda needs a single-platform image, so `--provenance=false --sbom=false`).

| setting | meaning |
|---|---|
| `PORT` | the port (8080) |
| `PRONUNCIADA_HOST` | the listen address (127.0.0.1; 0.0.0.0 to reach it from outside a container) |
| `PRONUNCIADA_CORS_BY_PROXY=1` | something in front does CORS (a Lambda function URL); the server sends no CORS headers. Set in the image |
| `PRONUNCIADA_ALLOWED_ORIGINS` | when the server does CORS itself: allowed origins, comma-separated, `:*` for any port, default `*` |
| `AWS_LWA_READINESS_CHECK_PATH=/health` | set in the image: Lambda sends no request before the server is ready |

On a Lambda function URL, the CORS settings must allow the page's origin (exactly as the browser
sends it, for example `https://demo.example.org`), the method `POST` and the header
`Content-Type`; otherwise the browser blocks the answer and the page says the server could not be
reached. Memory: the server uses about 410 MB; 1,024 MB gave a cold start of about 3 s.

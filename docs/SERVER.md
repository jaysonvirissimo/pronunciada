# Local HTTP server

> **Development server.** `pronunciada serve` has no authentication, no TLS and no rate
> limiting. It binds to `127.0.0.1` by default; do not bind it to a public interface or expose
> it to a network you do not trust. Put a real web server / gateway with authentication in
> front of it if other machines need it.

Standard library only (`http.server`), no extra dependency.

```
pronunciada serve [--host 127.0.0.1] [--port 8765] [--azure-compat] [--max-mb 20] [--threads N]
pronunciada serving on http://127.0.0.1:8765 (POST /v1/score, Azure-format path enabled); Ctrl-C to stop
```

Requests are scored one at a time (a lock around the model), one `Scorer` is kept per
language after its first request, and request bodies above `--max-mb` (default 20 MB) get 413.

## Endpoints

| method, path | |
|---|---|
| `GET /healthz` | `{"status": "ok", "version": "1.3.1", "azure_compat": true}` |
| `GET /v1/languages` | `{"languages": [...]}` as `pronunciada langs --json` |
| `POST /v1/score` | score one recording → the `pronunciada check --json` document |
| `POST /speech/recognition/{conversation,interactive,dictation}/cognitiveservices/v1` | only with `--azure-compat`: Azure-shaped result ([AZURE_COMPAT.md](AZURE_COMPAT.md)) |

`POST /v1/score` takes the audio either as the raw body (any `Content-Type` except form
encodings) or as `multipart/form-data` with a file field `audio`. Fields, as query parameters
or form fields:

| field | default | |
|---|---|---|
| `text` | required | the expected text |
| `lang` | `en` | code or alias; a locale such as `en-US` or `es-ES` falls back to its language, `zh-HK` (Cantonese) is refused with 400; `ipa` when `text` is the pronunciation in IPA ([LANGUAGES.md](LANGUAGES.md)) |
| `strictness` | 0.5 | 0 … 1 |

Audio: anything libsndfile reads (WAV, FLAC, OGG), any sample rate, mono or stereo.

## Examples

```
$ curl -s localhost:8765/healthz
{"status": "ok", "version": "1.3.1", "azure_compat": true}

$ curl -s -X POST "http://127.0.0.1:8765/v1/score?text=The%20quick%20brown%20fox%20jumps%20over%20the%20lazy%20dog&lang=en" \
       -H "Content-Type: audio/wav" --data-binary @clip.wav
{"lang": "en", "text": "The quick brown fox jumps over the lazy dog", "prob": 0.987..., "words": [...], ...}

$ curl -s -F audio=@clip.wav --form-string "text=The quick brown cat jumps over the lazy dog" \
       --form-string lang=en http://127.0.0.1:8765/v1/score
{..., "prob": 0.911..., "words": [..., {"text": "cat", "prob": 0.04..., "omitted": true, ...}, ...], ...}

$ curl -s -X POST "http://127.0.0.1:8765/v1/score?lang=en" -H "Content-Type: audio/wav" --data-binary @clip.wav
{"error": "text is required"}                                   (HTTP 400)
```

## Errors

Always JSON `{"error": "..."}`:

| status | when |
|---|---|
| 400 | missing text, unsupported language, strictness outside 0–1, audio that cannot be decoded, bad Azure header |
| 404 | unknown path (the Azure path without `--azure-compat`) |
| 405 | wrong method |
| 411 | POST without `Content-Length` or chunked encoding |
| 413 | body larger than `--max-mb` |
| 422 | the scorer rejected the input (for example no scorable sounds in the text) |
| 501 | the language's optional extra is not installed (`pip install 'pronunciada[zh]'`) |
| 500 | anything else (the message names only the exception type) |

The access log on stderr has the request line only; request headers (where an Azure client
puts its subscription key) and bodies are never logged.

## Embedding

```python
from pronunciada.server import make_server
srv = make_server("127.0.0.1", 0, azure_compat=True)     # port 0: pick a free port
port = srv.server_address[1]
# threading.Thread(target=srv.serve_forever, daemon=True).start(); ...; srv.shutdown()
```

This is how `tests/test_entrypoints.py` runs it.

## The model file, offline machines and containers

The package holds everything except the speech model (52 MB), which is downloaded once, on the first
`Scorer(...)`, to `~/.cache/pronunciada/models/zipa-small-crctc-500k/model.q4.onnx`. The download is
checked against a recorded SHA-256 and retried twice; nothing else is fetched at run time.

- **A different folder:** set `PRONUNCIADA_CACHE`. On first use the scorer also saves its own
  prepared copy of the model there. If it cannot write (a read-only image), it prepares that copy in
  memory on each start; the scores are the same.
- **No internet access (or a read-only home folder):** fetch the file on another machine and copy it
  to the path above, or bake it into the image at build time:

      RUN python -c "import pronunciada; pronunciada.Scorer('en')"

- **When it fails**, `pronunciada.ModelDownloadError` names the address it tried and the path where
  the file belongs.
- **Several workers starting together** each download to their own temporary file, so they cannot
  damage each other's copy.
- **Errors:** a request that fails inside the server gets a short JSON error; the cause and a
  traceback go to the server's own output. A model that is missing and cannot be downloaded is a 503.
- **Slow clients:** a connection that sends nothing for 60 seconds is closed.

## Container image

Each release from the one after 1.3.1 is also published as an image of this server with all ten
languages and the speech model inside, for linux/amd64 and linux/arm64. Nothing is downloaded when it
starts and it needs no network access.

```
docker run --rm -p 127.0.0.1:8765:8765 ghcr.io/moglearn/pronunciada
curl localhost:8765/healthz
```

Arguments after the image name replace `serve --host 0.0.0.0 --port 8765`, so
`... ghcr.io/moglearn/pronunciada serve --host 0.0.0.0 --azure-compat` adds the Azure path. The
server runs as an unprivileged user and works on a read-only file system (`--read-only --tmpfs /tmp`).
It is about 240 MB to download. Each language loads on its first request and stays loaded; with four
languages in use the container held about 900 MB of memory. As above, it has no authentication:
keep the port on `127.0.0.1` or behind a gateway.

To build it yourself from a checkout: `docker build -t pronunciada .`

All settings: [SETTINGS.md](SETTINGS.md).

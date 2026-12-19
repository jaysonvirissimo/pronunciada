# Pronunciada C++ core

The scoring core of Pronunciada in C++17, laid out like
[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx): ONNX Runtime and kaldi-native-fbank are the
only dependencies. Design, scope and what is not ported yet: [docs/CPP_PORT.md](../docs/CPP_PORT.md).
Parity with the Python package: [results/cpp_parity_en.md](../results/cpp_parity_en.md),
[results/cpp_parity_zh.md](../results/cpp_parity_zh.md).

## Build

```bash
cmake -S cpp -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 8
```

CMake downloads kaldi-native-fbank and, on Apple silicon, the ONNX Runtime build that sherpa-onnx
pins. On other platforms unpack an ONNX Runtime release (1.23 or newer) and pass
`-DONNXRUNTIME_DIR=<folder with include/ and lib/>`.

## Files it needs

```bash
python scripts/export_sherpa_onnx.py --out models          # model.q4.onnx (52 MB)
python scripts/export_cpp_bundle.py --lang en --out models  # pronunciada-en.bin (3 MB)
```

The expected sounds of a prompt are made by the Python package and stored as JSON:

```bash
python -c "import json; from pronunciada.core import phones_for; print(json.dumps(phones_for('Good morning', 'en')))" > target.json
```

## Score a recording

```bash
build/pronunciada/csrc/pronunciada-score --model models/model.q4.onnx --bundle models/pronunciada-en.bin --wav clip.wav --target target.json
```

The WAV file must be 16 kHz mono (16-bit PCM or 32-bit float). The result is a JSON object: the
sentence probability, and per word and per sound a probability with start and end times.

## Any language, from IPA

The IPA tier ([docs/LANGUAGES.md](../docs/LANGUAGES.md#ipa)) has a bundle of its own: the universal
models and nothing fitted to a language. The pronunciation is written in IPA and turned into a
target in Python, ahead of time; the core does not read IPA text.

```bash
python scripts/export_cpp_bundle.py --lang ipa --out models  # pronunciada-ipa.bin (2 MB)
python -c "import json; from pronunciada.core import phones_from_ipa; print(json.dumps(phones_from_ipa('ˈa.mat', 'amat')))" > target.json
build/pronunciada/csrc/pronunciada-score --model models/model.q4.onnx --bundle models/pronunciada-ipa.bin --wav clip.wav --target target.json
```

`ˈa.mat` is one way to say Latin *amat*; the transcription is yours to choose, and the scorer holds
the recording to what you wrote. Look at the target's `warnings` when you make it: a symbol the
speech model does not have is dropped and named there. The result has sound, word and sentence
probabilities and times, and with `model.q4.scoring.onnx` the 0-10 word and sentence scores. It has
no stress, tone or length scores and no nativeness, as in Python. A target made for a core language
is refused by this bundle, and an IPA target by a core language's bundle. The numbers are those of
the Python package ([results/cpp_parity_ipa.md](../results/cpp_parity_ipa.md)); how good they are
for a language is not measured outside the ten core languages
([results/ipa_tier.md](../results/ipa_tier.md)).

## From another language

`pronunciada/c-api/c-api.h` is the C API (create a scorer, score samples against a target, free the
result). `python-api-examples/score.py` calls it through ctypes.

## npm package

`npm/` is the `pronunciada` package for browsers and Node. Its module is the `pronunciada-module`
target of the WebAssembly build:

```bash
./build-wasm-simd.sh                      # builds pronunciada-module.mjs and .wasm with the rest
cd npm && npm pack                        # copies them in (prepack) and makes the tarball
node test/node.mjs <folder>               # folder with model.onnx, models/pronunciada-<lang>.bin, samples/<lang>.wav and .target.json
```

## Errors and limits

- No exception leaves the C interface. `PronunciadaCreateScorer` returns NULL and prints the reason;
  `PronunciadaScore` returns a result whose `error` says what was wrong (NULL only when out of memory).
- Refused with an error: a recording over 120 seconds (`PRONUNCIADA_MAX_AUDIO_S` changes it), a target
  of more than 4,000 sounds, a malformed target, a negative sample count, and a model and a language
  file that do not belong together.
- Samples that are not numbers count as silence. Audio must be 16 kHz mono.
- Use one scorer from one thread at a time. Several scorers can run in parallel.
- Output does not depend on the system locale.

## Mandarin tones

```bash
python scripts/export_sherpa_onnx.py --out models --scoring   # also writes model.q4.scoring.onnx
python scripts/export_cpp_bundle.py --lang zh --out models
```

Give the tool `models/model.q4.scoring.onnx` and `models/pronunciada-zh.bin`. The result then has
a tone probability and a character score per syllable and a tone factor per word. `--tones 0`
switches them off.

## In a browser, without building

The WebAssembly build with the model, the ten language files and a minimal page is one download
(93 MB): <https://huggingface.co/kimitonatsu/pronunciada/resolve/main/browser/pronunciada-browser.zip>.
Unpack it, serve the folder (`python3 -m http.server 8000`) and open `example.html`: it loads the
scorer, records from the microphone and shows the sentence, word and sound scores, in about 100
lines ([wasm/example.html](wasm/example.html)). Keep the files on the same server as your page.

The expected sounds of a sentence are worked out from its text in Python, ahead of time, and shipped
with the page as a file:

```bash
pip install "pronunciada[ja]"
python scripts/make_targets.py ja sentences.txt > targets.json
```

## On an iPhone

`ios-bench/` is a one-screen app that times the core on a phone; the steps and the numbers of an
iPhone 17 Pro Max are in [docs/CPP_PHONE_MEASUREMENT.md](../docs/CPP_PHONE_MEASUREMENT.md).

## Timing

```bash
build/pronunciada/csrc/pronunciada-score --model models/model.q4.onnx --bundle models/pronunciada-en.bin --list clips.tsv --benchmark --num-threads 4
```

`clips.tsv` has one recording per line: `wav<TAB>target<TAB>out`. Numbers and how to run this on a
phone: [docs/CPP_PHONE_MEASUREMENT.md](../docs/CPP_PHONE_MEASUREMENT.md).

## In the browser

`build-wasm-simd.sh` builds the WebAssembly version, a plain demo page and a self-test (`wasm/`).
It needs the Emscripten SDK (4.0.23); `wasm/assets/README.md` lists the files it packs. What the
check found: [results/cpp_wasm_check.md](../results/cpp_wasm_check.md).

## Check against Python

```bash
python scripts/cpp_parity.py --lang en --clips 60
python scripts/cpp_parity.py --lang zh --clips 60 --tone
```

# Command line

`pronunciada` (installed console script) and `python -m pronunciada` are the same program.

| command | what it does |
|---|---|
| `pronunciada check AUDIO "TEXT"` | score one recording, print a compact report |
| `pronunciada score AUDIO "TEXT" --lang en` | the detailed per-sound table (unchanged from earlier versions) |
| `pronunciada timings AUDIO "TEXT" --lang en` | start and end of every word and a range to play for each ([TIMINGS.md](TIMINGS.md)) |
| `pronunciada langs` | supported languages and the extra each needs |
| `pronunciada serve` | local HTTP server ([SERVER.md](SERVER.md)) |
| `pronunciada diagnose AUDIO "TEXT" --lang en` | everything a bug report needs about one recording, ready to paste |
| `pronunciada --version` | version |

## `check`

```
pronunciada check clip.wav "The quick brown cat jumps over the lazy dog" --lang en
```

```
✓ Good  sentence 91% · accuracy 8.2/10 · fluency 8.9/10 · completeness 89%   en · strictness 0.5

  The quick brown cat jumps over the lazy dog
  ~~~             ___

  The  56%  ð 71%  ə 76%
  cat   4%  not heard
```

(The recording says "fox", the text says "cat".) How to read it:

- **First line**: a verdict from the sentence probability (Good ≥ 80 %, Close ≥ 50 %, Try again
  below), the sentence probability, the accuracy and fluency scores (0–10), completeness when
  a word was missed, then the language and strictness.
- **The sentence**: each word colored by its probability: green ≥ 0.8, amber 0.5–0.8, red
  < 0.5; skipped words are underlined.
  Without color, a marker line underneath carries the same information: `~` amber, `^` red,
  `_` skipped. Wide (CJK) characters take two columns and the markers line
  up with them.
- **Flagged words** (probability < 0.8 or skipped): every sound in IPA with its probability;
  weak sounds (probability < 0.5) are highlighted (in brackets without color). Tone, stress,
  length and contrast notes appear on the next line when they are low.
- **Audio warnings** (`⚠ audio:`): issues from the audio check
  ([AUDIO_CHECK.md](AUDIO_CHECK.md)), and scorer warnings.

`--strictness 1.0` on the matching text:

```
✓ Good  sentence 94% · accuracy 8.9/10 · fluency 9.3/10   en · strictness 1

  The quick brown fox jumps over the lazy dog
  ^^^

  The  49%  [ð 48%]  [ə 48%]
```

Options:

| option | default | |
|---|---|---|
| `--lang` | `en` | any code or alias from `pronunciada langs` (`en-US`, `zh-CN`, …); a region falls back to its language (`es-ES` is `es`) |
| `--strictness` | 0.5 | 0 lenient … 1 strict |
| `--json` | off | the full result as JSON (below) |
| `--no-color` | off | plain text |
| `--width` | terminal (max 100) | wrap width |
| `--precision`, `--threads` | q4, auto | model file: `q4` (52 MB, the default), `fp32` (the full 260 MB model), `fp16` (half precision); CPU threads |

Color is used only when stdout is a terminal, `--no-color` is not given and `NO_COLOR` is
unset or empty (see no-color.org); `FORCE_COLOR=1` forces it on. Piped output never contains
escape codes.

Exit status: 0 success, 2 bad input (missing file, unreadable audio, empty text, unsupported
language).

## `--json`

`check --json` and `score --json` print the same document: every `SentenceResult` field
(`pronunciada/types.py`).

```
pronunciada check clip.wav "The quick brown cat jumps over the lazy dog" --json
{
 "lang": "en",
 "text": "The quick brown cat jumps over the lazy dog",
 "prob": 0.911779905146861,
 "strictness": 0.5,
 "words": [
  ...
```

## `diagnose`

```bash
pronunciada diagnose clip.wav "The quick brown fox" --lang en
```

Prints a block to paste into an issue: the versions of Pronunciada, Python, ONNX Runtime and NumPy,
the model settings, any `PRONUNCIADA_*` switch that is set, what the audio file is (format, sample
rate, length), what the audio check measured, the scores of the sentence, each word and each sound,
and the warnings. If scoring fails, the error is part of the block. Only the file's name is shown,
not its folder. From Python: `pronunciada.__main__.diagnose(audio, text, lang)` returns the same text.

## `langs`

```
pronunciada langs
code  language                      tier       needs                  status
en    English                       core       -                      ready
zh    Mandarin Chinese              core       pronunciada[zh]        ready
ja    Japanese                      core       pronunciada[ja]        ready
es    Spanish                       core       -                      ready
...
ipa   any language, written in IPA  ipa        -                      ready
```

`tier` is `core` for the ten languages with their own dictionary and calibration and `ipa` for
`--lang ipa`, where the text is the pronunciation written in IPA ([LANGUAGES.md](LANGUAGES.md)).

`status` says `missing <module>` when the extra is not installed; `--json` gives the same as
a list of objects (also `pronunciada.languages.languages()`).

## From Python

```python
import pronunciada
from pronunciada.report import render

res = pronunciada.score("clip.wav", "The quick brown fox jumps over the lazy dog")   # lang="en"
print(render(res))                               # the check report (color=False by default)
res.to_json()                                    # same fields as --json
```

`pronunciada.score` keeps one `Scorer` per (language, options); `SentenceResult.to_dict()`,
`to_json()` and `from_dict()` convert results (a rebuilt result has no cached evidence, so it
cannot be rescored).

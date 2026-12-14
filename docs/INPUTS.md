# What you can pass in, and what comes back when it is wrong

`Scorer.score(audio, text)` and `pronunciada.score(audio, text, lang)` accept the inputs below.
Anything else gets an error that says what is wrong, before the speech model runs.

## Audio

| You pass | What happens |
|---|---|
| a path (`str` or `pathlib.Path`), file bytes, or an open file | read with libsndfile: WAV, FLAC, Ogg and MP3 |
| `(samples, sample_rate)` | resampled to 16 kHz; rates from 1,000 to 768,000 Hz |
| a NumPy array or a list of samples | taken as 16 kHz |
| two channels, as `[n, 2]` or `[2, n]` | averaged to mono |
| integer samples (`int16`, `int32`, `uint8`) | scaled to -1..1; unsigned samples are centred first |
| floats that still hold integer values (int16 data cast to float) | rescaled, not clipped |
| NaN or infinite samples | replaced (NaN by 0, infinities by full scale) |

Errors are `pronunciada.AudioError`, a subclass of `ValueError`:

- `audio is None`, `audio is empty (0 bytes)`
- `WebM/Matroska audio is not supported` (also MP4/M4A, AAC, AMR, CAF). A browser's
  `MediaRecorder` produces WebM or MP4. Record WAV in the page, convert on your server, or
  decode it yourself and pass `(samples, sample_rate)`.
- `could not read the audio` for bytes that are not an audio file
- `sample rate must be a whole number of Hz ...`
- a missing path raises `FileNotFoundError`

A recording longer than 120 s is refused too (`audio is N s long; the limit is 120 s`): memory
grows quickly with length. Score long readings sentence by sentence, or set
`PRONUNCIADA_MAX_AUDIO_S`.

A recording that loads but cannot be scored well is not an error. That includes an empty take
(no samples at all), which is scored as silence. Look at `result.audio`:

```python
res = scorer.score(wav, text)
res.audio["issues"]             # e.g. ['too_noisy'], ['mostly_silence'], ['not_heard']
res.audio["retry_recommended"]  # True -> ask for another take instead of showing a score
```

`not_heard` means the recording holds none of the text's sounds (noise, silence, a cough). Every
score is then 0 and every word is `omitted`. A clean recording with a voiced sound in it is never
called `not_heard`; it is scored against the text.

## Text

| You pass | What happens |
|---|---|
| a `str` | scored |
| `bytes` | read as UTF-8 |
| a number | written out and read as a number ("1234") |
| zero-width spaces, soft hyphens, direction marks, a byte-order mark | removed (they used to split words) |
| control characters, tabs, line breaks | treated as spaces |
| full-width Latin letters and digits (Ｈｅｌｌｏ) | read as plain ones, in languages written with spaces |

Errors:

- `ValueError: text is empty` (also for text that is only spaces or invisible characters)
- `ValueError: no scorable sounds in ...` when nothing in the text can be read in this language
  (only punctuation or emoji, or the wrong script)
- `ValueError: text is N characters long; the limit is 10000`
- `ValueError: the target has more than 4000 sounds`, `sound 'x' has more than 32 alternatives`,
  `word 'x' has more than 16 alternative readings` for a target you built yourself (`score_phones`)
- `ValueError: text has a run of N letters with no space` (limit 100 letters)
- `TypeError: text must be a str` for a list, a dict or another object

Words the front-end cannot read are skipped and named in `result.warnings` (`no_pron:寿司`,
`oov:zxqv` for a word read by letter rules). Markup is not removed: strip HTML tags before scoring.

## Single words and short phrases

A word or a phrase of two to four words recorded on its own is scored like any other prompt. A
single word has its own word model in English, German, Spanish, French, Portuguese, Russian and
Japanese, because the one trained on sentences is harsh on a word said alone. On real single-word
recordings by native speakers, held out from the fit, 1 to 9 % of correct words score below 0.5
(Portuguese 1 %, Russian 4 %, Spanish 5 %, English, French and German 7 %, Japanese 9 %) and 0 to 7 %
of wrong words pass. Numbers: [results/shortword_lone.md](../results/shortword_lone.md),
[results/shortword_real.md](../results/shortword_real.md).

- **Show `score`, decide with `prob`.** `word.prob` is the probability that a strict listener accepts
  the word; one weak sound pulls it down fast, so a slightly accented word can sit near 0.5. `word.score`
  (0 to 1) is a grade on the expert raters' scale and is the number to show a learner. A word said with
  an accent typically has a score of 0.8 to 0.9; a different word scores about 0.35.
- **Japanese: pass kana for a single word.** A lone word in kanji can have more than one reading and
  there is no sentence to choose by. Correct words in kana fail 3 % of the time, words with kanji
  10 %. Give the reading as the text, or use `phones_from_kana`.
- **Lead-in recordings.** French hears a clip with at most 1.2 s of speech after six short native
  recordings, by default. For English, German, Spanish, Italian, Russian, Japanese and Mandarin set
  `PRONUNCIADA_CARRIER=1`. This mainly helps words that start or end abruptly, such as a word cut
  out of a longer take; on words recorded on their own it helps French and German and changes little
  elsewhere. A short clip then takes six model runs.
  [results/shortword_carriers.md](../results/shortword_carriers.md)
- **The sentence probability of a short phrase** is never above the mean of its word probabilities,
  so a phrase with a wrong word does not pass on the strength of the others.

## What the speaker and the room can do to a score

Measured in [results/robustness_2026-12.md](../results/robustness_2026-12.md).

- **Restarts, repeats and extra words** lower the sentence probability but not the word
  probabilities. To forgive a false start, read the words.
- **Reading only part of the text, other text or another language** scores low, with the unsaid words
  marked `omitted`. The 0 to 1 `scores["total"]` does not fall as far: check `completeness` first.
- **Pauses and speaking speed** do not matter to the probabilities.
- **Compressed audio** (MP3, AAC, Opus down to 12 kbit/s), clipping, a fan and an ordinary room are
  safe. A telephone band costs a few hundredths.
- **Not detected:** a speaker far from the microphone in an echoing room, and a second person talking
  close by. Both lower every score without an audio warning. Ask for the phone held close.

## Other arguments

- `lang`: a code such as `en`, `en-US`, `zh-CN`, `pt-BR`. A region falls back to its language
  (`es-ES`, `fr-CA`), except one that is a different language to the ear: `zh-HK` (Cantonese) is
  refused. `ipa` means the text is the pronunciation written in IPA, for any language
  ([LANGUAGES.md](LANGUAGES.md)). An unknown code raises `ValueError` listing the supported ones.
- `strictness`: 0 (lenient) to 1 (strict).

## Servers

`pronunciada serve` answers 400 with the same messages for unusable audio, 422 for unusable text,
and 413 for a body over its size limit. One request is scored at a time, so memory stays bounded.

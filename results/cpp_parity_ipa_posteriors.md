# C++ core against Python: ipa

Written by `scripts/cpp_parity.py`. Package 1.4.1; 650 recordings: 60 FLEURS train clips of each of en, de, es, fr, it, ja, ko, pt, ru, zh, the language's own front-end writing the pronunciation that is then scored as `ipa`; with, for the first clip of each language, five recordings that are not a reading of it (digital silence, noise, faint noise, the clip cut to 0.3 s, another clip); each scored at strictness 0, 0.5, 1 (120.9 minutes, 42114 words, 203451 sounds scored); model `model.q4.onnx`, bundle `pronunciada-ipa.bin` (2.09 MB).

Python side: `Scorer(lang, frontend=False, prosody=False, delivery=False), PRONUNCIADA_SENTENCE_HEAD=0`.

## Arithmetic check: PASS

The C++ tool reads Python's frame probabilities, so only the ported scoring code is compared. Tolerance 1e-07; largest difference 1.63e-19.

| output | values | largest difference | mean difference | over the tolerance |
|---|---|---|---|---|
| sentence probability | 1950 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: completeness | 1950 | 0.00e+00 | 0.00e+00 | 0 |
| word probability | 42114 | 0.00e+00 | 0.00e+00 | 0 |
| word: sounds | 42114 | 0.00e+00 | 0.00e+00 | 0 |
| word: was it said | 42114 | 0.00e+00 | 0.00e+00 | 0 |
| sound probability | 203451 | 1.63e-19 | 1.26e-20 | 0 |
| sound: lenient | 203451 | 1.63e-19 | 1.26e-20 | 0 |
| sound: strict | 203451 | 1.63e-19 | 1.26e-20 | 0 |
| timestamps | 669072 | | | 0 |

## End-to-end check: PASS

The C++ tool starts from the WAV file: its own features, its own run of the speech model (the IPA tier has no adapter). Tolerance 0.0001; largest difference 1.63e-19.

| output | values | largest difference | mean difference | over the tolerance |
|---|---|---|---|---|
| sentence probability | 1950 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: completeness | 1950 | 0.00e+00 | 0.00e+00 | 0 |
| word probability | 42114 | 0.00e+00 | 0.00e+00 | 0 |
| word: sounds | 42114 | 0.00e+00 | 0.00e+00 | 0 |
| word: was it said | 42114 | 0.00e+00 | 0.00e+00 | 0 |
| sound probability | 203451 | 1.63e-19 | 1.26e-20 | 0 |
| sound: lenient | 203451 | 1.63e-19 | 1.26e-20 | 0 |
| sound: strict | 203451 | 1.63e-19 | 1.26e-20 | 0 |
| timestamps | 669072 | | | 0 |

## How far this configuration is from the default product

Python against Python: the configuration above compared with `Scorer(lang, frontend=False)` and nothing switched off. "Over the tolerance" counts values that differ by more than 0.0001.

| output | values | largest difference | mean difference | over the tolerance |
|---|---|---|---|---|
| sentence probability | 1950 | 0.00e+00 | 0.00e+00 | 0 |
| sentence: completeness | 1950 | 0.00e+00 | 0.00e+00 | 0 |
| word probability | 42114 | 0.00e+00 | 0.00e+00 | 0 |
| word: sounds | 42114 | 0.00e+00 | 0.00e+00 | 0 |
| word: was it said | 42114 | 0.00e+00 | 0.00e+00 | 0 |
| sound probability | 203451 | 0.00e+00 | 0.00e+00 | 0 |
| sound: lenient | 203451 | 0.00e+00 | 0.00e+00 | 0 |
| sound: strict | 203451 | 0.00e+00 | 0.00e+00 | 0 |
| timestamps | 669072 | | | 0 |

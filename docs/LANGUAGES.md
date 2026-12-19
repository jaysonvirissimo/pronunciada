# Languages: core and IPA

Every language runs on the same acoustic model, which hears sounds, not words. What differs is
how much Pronunciada knows about the language around it.

| tier | languages | where the expected sounds come from | models | scores |
|---|---|---|---|---|
| core | the ten below | the language's own dictionary and sound rules | its own adapter, native statistics and calibration; tone, stress or length where the language has them | calibrated and benchmarked for the language |
| IPA | any language | you write the pronunciation in IPA | the universal models, nothing fitted to the language | as good as your transcription; not checked per language |

`result.tier` says which one produced a result: `"core"` or `"ipa"`. `pronunciada langs` and
`pronunciada.languages.languages()` list every code with its tier.

The API is the same in both:

```python
import pronunciada

pronunciada.score("clip.wav", "Los luchadores le rindieron homenaje", "es")     # core
pronunciada.score("clip.wav", "ɣudəˈmɔrɣə ˈɑləmaːl", "ipa")                     # IPA
```

## Core

English `en`, Mandarin `zh`, Japanese `ja`, Spanish `es`, French `fr`, German `de`, Italian `it`,
Portuguese (Brazil) `pt`, Russian `ru`, Korean `ko`.

These are the languages the benchmarks in the README and in [results/](../results/) are about.
Each has a pronunciation dictionary with rules for words outside it, an adapter that corrects the
acoustic model's habits in that language, statistics of native speech, and calibration against
expert-scored or planted-error data. Mandarin tones, word stress, Japanese length, Korean tense
consonants and the other language-specific checks exist only here.

A region tag falls back to the language: `es-ES`, `en-AU` and `fr-CA` are `es`, `en` and `fr`.
The scorer is fitted to one variety of each (American English, Brazilian Portuguese, Latin
American and European Spanish), so a speaker of another variety is judged against that one.
`zh-HK` is refused, because Cantonese is not Mandarin.

## IPA

`lang="ipa"` takes the pronunciation itself. It works for any language, and for names, loanwords
or dialect forms in a core language.

```python
res = pronunciada.score("clip.wav", "ˈxɔr.xɛ ˈlwis ˈbɔr.xɛs", "ipa")
```

How the text is read:

- Words are separated by spaces. Slashes and square brackets around a transcription are ignored.
- `.` and the stress marks `ˈ` `ˌ` start a syllable. Without them the syllables are found from the
  sounds. Syllables only affect how the result is grouped.
- Two symbols are one sound when a tie bar joins them (`t͡ʃ`) or one of two vowels has the
  non-syllabic mark (`aɪ̯`). Inside a syllable you marked, two vowels side by side are one sound.
- `(ə)` is a sound that may be left out.
- Tone letters and tone numbers are ignored: tones are scored only for Mandarin as a core language.
- A symbol the acoustic model does not have is dropped and named in `result.warnings`
  (`ipa_dropped:ǃ`). Its inventory is [phones.json](phones.json).

Write what you want to hear. A narrow transcription (`[ˈlaðo]`) is held to its detail, a broad one
(`/ˈlado/`) is not, and the model was mostly taught broad transcriptions. The tier does not know
the language, so it cannot tell an accepted variant from a mistake; give variants yourself with
`(…)` or with a target.

To show the spelling in the result, or to hand a core language a pronunciation of your own, build
a target:

```python
t = pronunciada.phones_from_ipa("ˈnaɪ.ki", "Nike", lang="en")     # scored with the English models
res = pronunciada.score_phones(samples, 16000, t, "en")
```

With `lang="ipa"` (the default) the target is scored with the universal models. With a core
language it is scored with that language's models and the stress marks become stress targets.

### What to expect

You get sound, word and sentence probabilities, the 0 to 1 scores, word timings, the audio check,
and `contrast()` when you name the sound to compare against (`against=`). You do not get stress,
tone or length scores, coaching, the nativeness estimate, or scores calibrated on learners of the
language.

The tier has no language of its own to be tested on, so it is measured on the ten core languages
([results/ipa_tier.md](../results/ipa_tier.md)): each one's own dictionary writes the
pronunciation, and the IPA tier scores it next to the core scorer. On native speech with planted
errors, at the threshold that flags 5 % of a native speaker's words:

| | wrong words caught | word AUC | native words accepted |
|---|---|---|---|
| core scorer | 75 to 87 % | 0.93 to 0.97 | 97 to 99 % |
| IPA tier: Spanish, Italian, French, English, Portuguese | 65 to 83 % | 0.95 to 0.98 | 93 to 97 % |
| IPA tier: Mandarin, Russian, Japanese, Korean, German | 38 to 61 % | 0.86 to 0.95 | 86 to 97 % |

That is with a careful dictionary transcription. Yours will usually do worse, and nothing here
measures a language outside the ten. Expect the tier to be usable for "this word was not what the
transcription says" and weaker at "this vowel was slightly off"; treat low sound scores as hints.

If you need more for a language, open an issue: a core language needs a pronunciation dictionary
under a usable license and native recordings.

## Other entry points

- Command line: `pronunciada check clip.wav "ˈxɔr.xɛ" --lang ipa`.
- Server: `lang=ipa` on `/v1/score`; `/v1/languages` lists the tiers.
- The C++ core scores the IPA tier from a target made ahead of time. It does not read IPA text:
  build the target in Python with `phones_from_ipa`, ship it with your content, and load the
  tier's own bundle, `pronunciada-ipa.bin` (`python scripts/export_cpp_bundle.py --lang ipa`). The
  results are those of `score_phones(samples, 16000, target, "ipa")`
  ([results/cpp_parity_ipa.md](../results/cpp_parity_ipa.md)). A symbol the front-end dropped is
  named in the target's `warnings`, which the core passes on; read them when you build the target.
  Steps: [cpp/README.md](../cpp/README.md).
- The browser build and the npm package are the same core and take a bundle as bytes
  (`createScorer({ bundle })`), but they have been checked with the ten core languages only.

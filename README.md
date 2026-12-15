<p align="center">
  <a href="https://pronunciada.dev/">
    <picture>
      <source media="(max-width: 640px)" srcset="docs/assets/readme-compact.jpg">
      <img src="docs/assets/readme-cover.jpg" width="100%" alt="Pronunciada — On-device pronunciation scoring in 10 languages with a 52 MB model">
    </picture>
  </a>
</p>

<p align="center">
  <a href="https://pypi.org/project/pronunciada/"><img src="https://img.shields.io/pypi/v/pronunciada?label=PyPI&amp;logo=pypi&amp;logoColor=white&amp;labelColor=121c31&amp;color=2455ab" alt="Latest PyPI version"></a>
  <a href="https://github.com/moglearn/pronunciada/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/moglearn/pronunciada/ci.yml?branch=main&amp;label=CI&amp;labelColor=121c31&amp;color=147969" alt="Test status"></a>
  <a href="https://github.com/moglearn/pronunciada/commits/main/pronunciada/data"><img src="https://img.shields.io/github/last-commit/moglearn/pronunciada/main?path=pronunciada%2Fdata&amp;label=model%20data&amp;labelColor=121c31&amp;color=2455ab" alt="Last update to the model data"></a>
  <a href="https://pepy.tech/projects/pronunciada"><img src="https://img.shields.io/pepy/dt/pronunciada?label=downloads&amp;labelColor=121c31&amp;color=2455ab" alt="Total PyPI downloads"></a>
  <img src="https://img.shields.io/badge/clones%20%C2%B7%2030%20Nov%E2%80%9313%20Dec%20%E2%80%9926-2%2C344-2455ab?labelColor=121c31" alt="2,344 GitHub clones from November 30 to December 13, 2026">
</p>

<p align="center">
  <strong><a href="https://pronunciada.dev/demo/">Demo</a></strong> ·
  <a href="https://pronunciada.dev/samples/">Samples</a> ·
  <a href="https://pronunciada.dev/benchmarks/">Benchmarks</a> ·
  <a href="https://pronunciada.dev/docs/">Docs</a>
</p>

Give **Pronunciada** a recording and its transcript. It scores each sound, word and sentence offline on a CPU. In [163 comparisons with five other systems](https://pronunciada.dev/benchmarks/) on learner speech, it had **119 significant wins and no significant losses**.

https://github.com/user-attachments/assets/4ee4bb96-5a3f-40f0-aa7a-69de84f8182f

## Quick start

Try the [recording from the video](https://pronunciada.dev/samples/en-learner-1.mp3). The [speechocean762 raters](site/samples/ATTRIBUTION.md) marked a missing **l** in *float*.

```sh
pip install pronunciada
curl -fLO https://pronunciada.dev/samples/en-learner-1.mp3
pronunciada check en-learner-1.mp3 "It was a beautiful day for a float" --lang en
```

Pronunciada downloads the [model](https://huggingface.co/kimitonatsu/pronunciada) on first use. In Python, reuse one `Scorer` across recordings.

```python
from pronunciada import Scorer

scorer = Scorer("en")
text = "It was a beautiful day for a float"
result = scorer.score("en-learner-1.mp3", text)

word = result.words[-1]
print(word.text, round(word.prob, 2))  # float 0.09
for sound in word.phones:
    print(sound.ipa, round(sound.prob, 2))
```

[`prob`](docs/SCORES.md) estimates how likely a human rater is to accept the pronunciation. The weakest sound in *float* is **/l/** at **0.26**.

## How it works

**Separating recognition from scoring lets us use one small speech model for ten languages.** [ZIPA](https://github.com/lingjzhu/zipa) listens without seeing the transcript. We keep its weights fixed and train a small adapter per language to correct recognition errors. Dictionaries and hand-written rules tell us which pronunciations fit the sentence.

<picture>
  <source media="(max-width: 640px)" srcset="docs/assets/readme-example-compact.jpg">
  <img src="docs/assets/readme-example.jpg" alt="The learner's waveform for “It was a beautiful day for a float”. English allows a quick tap for the t in beautiful. The l in float is required, and the annotators marked it as missing." width="100%">
</picture>

For each sound, Pronunciada weighs a match, a substitution and an omission. Human ratings and controlled errors help calibrate the scores. To isolate a mistake, we [change one word in a native speaker’s transcript](results/azure_swap.md#what-was-tested) and score the same audio twice.

### Breakthroughs

**Explicit rules beat learned variants.** Of 28 variants learned from native English speech, 25 allowed a sound to disappear. Our hand-written rules [caught errors more reliably](results/phase2_evidence.md#3-learned-variants) in English, Mandarin and Spanish.

**Single words need a different scorer.** When we cut English words out of sentences, the scorer accepted 49% of the sounds experts rated poor. Training on isolated words [brought that down to 37%](results/shortword_sounds.md) while the rejection rate for good sounds stayed near 4%.

**The smaller model preserved more accuracy.** Our 71 MB build used 8-bit arithmetic and scored significantly worse than the 260 MB original on six of 68 tests. We restored 32-bit arithmetic and stored each layer’s matrix weights in 4 or 8 bits. The [52 MB model showed a significant drop on just one test](results/small_model_2026-11-29.md).

## Accuracy

The [six-language benchmark](results/learner_benchmark.md#overall-multilingual-score-as-published-six-languages-without-l3hk) measures how often a system ranks two recordings in the expected order. ZIPA alone scored **0.621**. With Pronunciada’s adapters, rules and scoring models, it reached **0.831**.

<details>
<summary>Scores by system and test method</summary>

We tested five other systems and included both versions of OpenPronounce. Each row averages over languages and includes only tests both systems ran. Chance is 0.5 and perfect agreement is 1.

| System | Languages | Pronunciada | Other system |
| --- | ---: | ---: | ---: |
| OpenPronounce | 5 | **0.845** | 0.674 |
| OpenPronounce distilled | 1 | **0.854** | 0.828 |
| Azure | 3 | **0.788** | 0.681 |
| TonePerfect | 3 | **0.788** | 0.693 |
| Chivox | 2 | **0.808** | 0.676 |
| Lingolix | 2 | **0.802** | 0.682 |

English and Mandarin use expert ratings. Spanish, German, French and Italian compare native speakers and learners reading the same material.

Each of the 163 comparisons covers one measure on one test against one system. Of these, 119 significantly favored Pronunciada and 44 showed no significant difference. Significance is per comparison, without adjustment for multiple tests.

[Confidence intervals](https://pronunciada.dev/benchmarks/) · [Ten-language Azure comparison](results/SCOREBOARD.md) · [Reproduction guide](docs/benchmarks_data.md)

</details>

### Size and speed

We timed 200 English sentences averaging 3.4 seconds each. These are median times with the model loaded, using six CPU threads on the [laptop](results/learner_benchmark.md#added-on-5-december-2026-timing-at-six-threads-after-a-faster-pitch-tracker) and four on the [phone](docs/CPP_PHONE_MEASUREMENT.md).

<picture>
  <source media="(max-width: 640px)" srcset="docs/assets/readme-devices-compact.jpg">
  <img src="docs/assets/readme-devices.jpg" alt="Apple M3 Pro, 51 ms per sentence or 65 times real time. iPhone 17 Pro Max, 84 ms or 39 times real time." width="100%">
</picture>

With language data and scoring models, the laptop loaded 93 MB of files and used 0.36 GB of memory.

## Usage

### Languages

English, Spanish, French, German, Italian, Brazilian Portuguese, Russian and Korean come with the base package. Add Mandarin and Japanese with `pip install "pronunciada[all]"`.

<details>
<summary>Language codes, install options and pronunciation features</summary>

| Language | Code | Install | Extra checks |
| --- | --- | --- | --- |
| English | `en` | `pronunciada` | Word stress |
| Mandarin | `zh` | `pronunciada[zh]` | Tone, aspiration, per-character scores |
| Japanese | `ja` | `pronunciada[ja]` | Vowel and consonant length |
| Spanish | `es` | `pronunciada` | Word stress |
| French | `fr` | `pronunciada` | — |
| German | `de` | `pronunciada` | Word stress |
| Italian | `it` | `pronunciada` | Word stress |
| Brazilian Portuguese | `pt` | `pronunciada` | Word stress |
| Russian | `ru` | `pronunciada` | Word stress, palatalization |
| Korean | `ko` | `pronunciada` | Aspirated and tense consonants |

Mandarin accepts Simplified and Traditional Chinese. Japanese adds about 300 MB of dictionaries. In Python, `lang="ipa"` also lets you supply a pronunciation for other languages, names or dialects. [How IPA scoring differs](docs/LANGUAGES.md#ipa)

</details>

### Forced alignment in 40+ languages

Align a recording to its transcript to get word and sound timestamps in seconds. Use ordinary text for the ten languages above. For other languages, supply an [IPA transcription](docs/LANGUAGES.md#ipa) with `lang="ipa"`.

```python
from pronunciada import timings

text = "It was a beautiful day for a float"
result = timings("en-learner-1.mp3", text, lang="en")
word = result.words[3]  # beautiful
print(word.start, word.end)
print([(s.ipa, s.start, s.end) for s in word.sounds])
```

For playback, use `word.clip_start` and `word.clip_end`. [Timing guide](docs/TIMINGS.md) · [Multilingual evaluation](results/align_boundaries.md#more-training-languages-and-a-split-of-the-other-language-test)

### For language apps

- [Live scoring](docs/LIVE.md) (experimental) marks correct words with a delay of about 0.4 seconds. The final result flags mistakes.
- [`result.contrast()`](docs/CONTRAST.md) distinguishes between two sounds, like the vowels in *ship* and *sheep*.
- [Build a practice loop](docs/PRACTICE_LOOP.md) to replay a word alongside a reference recording and score the next attempt.

### Integrations

[Browser and Node.js](cpp/npm/) · [C and C++](cpp/) · [CLI](docs/CLI.md) · [HTTP and Docker](docs/SERVER.md) · [Pipecat voice agents](https://github.com/moglearn/pipecat-pronunciada)

## Limits

- Scoring needs a transcript. For unscripted speech, transcribe the recording first.
- Learner benchmarks cover six languages. For Japanese, Korean, Portuguese and Russian, we use altered prompts and recordings rated by volunteers.
- Italian double consonants and Portuguese nasal vowels remain difficult. Japanese pitch accent is not scored. [Sound-by-sound tests](results/contrast_audit.md)

## About

We built Pronunciada at [Moglearn](https://moglearn.com) so learners could practice without uploading their recordings.

[Design](docs/DESIGN.md) · [Experiments](results/) · [Contributing](.github/CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [Citation](CITATION.cff)

[Apache 2.0](LICENSE) covers the code. ZIPA is [CC BY 4.0](https://github.com/lingjzhu/zipa). The Italian, Portuguese and Russian dictionaries derive from Wiktionary and remain under CC BY-SA. See [licensing](docs/LICENSING.md) and [NOTICE](NOTICE) for model and data credits.

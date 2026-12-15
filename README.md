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
  <a href="#quick-start">Quick start</a> ·
  <a href="#accuracy">Results</a> ·
  <a href="https://pronunciada.dev/docs/">Docs</a>
</p>

**Pronunciada** scores each sound, word and sentence offline from a recording and its transcript.

https://github.com/user-attachments/assets/4ee4bb96-5a3f-40f0-aa7a-69de84f8182f

<picture>
  <source media="(max-width: 640px)" srcset="docs/assets/readme-figures-compact.jpg">
  <img src="docs/assets/readme-figures.jpg" width="100%" alt="In our comparisons, Pronunciada ranked first for sentence accuracy on speechocean762 and OMPAL. It had 119 significant wins and no significant losses across 163 comparisons. It ran at 39 times real time on iPhone 17 Pro Max.">
</picture>

## Accuracy

We compared sentence scores with human ratings for seven systems in English and four in Mandarin. Each mark below represents one of [163 paired tests on learner speech](https://pronunciada.dev/benchmarks/).

<picture>
  <source media="(max-width: 640px)" srcset="docs/assets/readme-results-compact.jpg">
  <img src="docs/assets/readme-results.jpg" width="100%" alt="Significant wins out of comparisons on learner speech. OpenPronounce 37 of 58, Azure 22 of 29, OpenPronounce distilled 19 of 27, TonePerfect 14 of 19, Chivox 17 of 18, Lingolix 10 of 12. Of 163 tests, 119 were wins, 44 showed no significant difference and none were losses.">
</picture>

<details>
<summary>Rankings on four benchmarks</summary>

| Dataset | Rank | Top two scores |
| --- | ---: | ---: |
| speechocean762 | 1/7 | **0.795** vs 0.766 |
| OMPAL | 1/4 | **0.634** vs 0.424 |
| L2-ARCTIC | 1/4 | **0.773** vs 0.753 |
| EpaDB | 1/4 | **0.755** vs 0.741 |

- **Sentence accuracy** measures agreement with human ratings (Pearson correlation). We tested 2,500 English recordings on speechocean762 and 663 Mandarin recordings on OMPAL. TonePerfect returned 2,496 English scores, so we compared it on those recordings.
- **Sound errors** use ROC AUC on L2-ARCTIC and EpaDB. This measures how well each system separates correct sounds from mistakes.

Rankings cover the configurations in [our benchmark](https://pronunciada.dev/benchmarks/). OpenPronounce and its distilled model count separately.

</details>

<details>
<summary>Overall scores and test method</summary>

Each comparison uses a paired test at `p < 0.05` without adjustment for multiple tests.

The [overall score](results/learner_benchmark.md#overall-multilingual-score-as-published-six-languages-without-l3hk) measures how often two recordings are ranked in the expected order. ZIPA alone scored **0.621** across six languages. Pronunciada scored **0.831**. Each row below uses only the tests both systems ran.

| System | Languages | Pronunciada | Other system |
| --- | ---: | ---: | ---: |
| OpenPronounce | 5 | **0.845** | 0.674 |
| OpenPronounce distilled | 1 | **0.854** | 0.828 |
| Azure | 3 | **0.788** | 0.681 |
| TonePerfect | 3 | **0.788** | 0.693 |
| Chivox | 2 | **0.808** | 0.676 |
| Lingolix | 2 | **0.802** | 0.682 |

[Results and confidence intervals](https://pronunciada.dev/benchmarks/) · [Reproduce the benchmark](docs/benchmarks_data.md)

</details>

<details>
<summary>Ten languages against Azure</summary>

In a [controlled test](results/azure_swap.md#what-was-tested), we changed one sound in one word of the transcript. Pronunciada scored higher than Azure on detection AUC in **all ten languages**. The difference was significant in nine. The chart includes [all 84 comparisons with Azure](results/SCOREBOARD.md).

<picture>
  <source media="(max-width: 640px)" srcset="docs/assets/readme-azure-compact.jpg">
  <img src="docs/assets/readme-azure.jpg" width="100%" alt="Against Azure, Pronunciada won 52 of 84 comparisons, 32 showed no significant difference and none were losses. English 13 of 19, Mandarin 7 of 16, German 5 of 7, Korean 3 of 6. Japanese, Spanish, French, Italian, Portuguese and Russian each had 4 wins out of 6.">
</picture>

</details>

### Size and speed

Median time per sentence was **51 ms** on an [Apple M3 Pro](results/learner_benchmark.md#added-on-5-december-2026-timing-at-six-threads-after-a-faster-pitch-tracker) and **84 ms** on an [iPhone 17 Pro Max](docs/CPP_PHONE_MEASUREMENT.md#an-iphone-measured-5-december-2026). On the same laptop CPU, Pronunciada ran **14× as fast** as OpenPronounce and loaded **96% less data**.

<details>
<summary>CPU timing, memory and disk use</summary>

| System | Files loaded | Peak memory | Median time |
| --- | ---: | ---: | ---: |
| **Pronunciada** | **93 MB** | **0.36 GB** | **51 ms** |
| OpenPronounce distilled | 396 MB | 1.43 GB | 129 ms |
| OpenPronounce | 2,603 MB | 3.77 GB | 725 ms |

We timed 200 English recordings averaging 3.4 seconds with the model already loaded. The laptop used six CPU threads and the phone used four. Files include the [speech model](results/small_model_2026-11-29.md), dictionaries and scoring models.

</details>

## Quick start

Try the [recording from the film](https://pronunciada.dev/samples/en-learner-1.mp3). The [raters](site/samples/ATTRIBUTION.md) marked a missing **l** in *float*.

```sh
pip install pronunciada
curl -fLO https://pronunciada.dev/samples/en-learner-1.mp3
pronunciada check en-learner-1.mp3 "It was a beautiful day for a float" --lang en
```

The [model](https://huggingface.co/kimitonatsu/pronunciada) downloads on first use. Save [score.py](docs/examples/score.py) beside the MP3 and run `python score.py`.

<picture>
  <source media="(prefers-reduced-motion: reduce) and (max-width: 640px)" srcset="docs/assets/readme-walkthrough-compact.jpg">
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/readme-walkthrough.jpg">
  <source media="(max-width: 640px)" srcset="docs/assets/readme-walkthrough-compact.gif">
  <img src="docs/assets/readme-walkthrough.gif" width="100%" alt="Running score.py on the learner recording. The word float scores 9%. Its sound scores are /f/ 84%, /l/ 26%, /oʊ/ 35% and /t/ 57%.">
</picture>

<details>
<summary>Score words and sounds in Python</summary>

```python
from pronunciada import Scorer

scorer = Scorer("en")
text = "It was a beautiful day for a float"
result = scorer.score("en-learner-1.mp3", text)

word = min(result.words, key=lambda w: w.prob)
print(word.text, round(word.prob, 2))  # float 0.09
for phone in word.phones:
    print(phone.ipa, round(phone.prob, 2))
```

Reuse the same `Scorer` across recordings. [`prob`](docs/SCORES.md) estimates the chance that a rater would accept the pronunciation. The lowest sound score in *float* is **/l/** at **0.26**.

</details>

## How it works

**We adapt one small speech model to ten languages.** [ZIPA](https://github.com/lingjzhu/zipa) recognizes sounds without seeing the prompt. We freeze its weights and train a small adapter per language. Rules and dictionaries define valid pronunciations.

In [*It was good for me*](https://pronunciada.dev/samples/en-clean.mp3), [English rules](pronunciada/text/en.py) allow a full or reduced vowel in *was*. Now change one letter in the prompt.

<picture>
  <source media="(max-width: 640px)" srcset="docs/assets/readme-comparison-compact.jpg">
  <img src="docs/assets/readme-comparison.jpg" width="100%" alt="One recording of 'It was good for me' scored against two transcripts. With good as the target, the word scores 99%. Change only the target to wood and it scores below 1%. Every other word scores at least 97% in both readings.">
</picture>

The audio stays the same. The /g/ in *good* can't stand in for /w/, so the word score drops from **99% to under 1%**. Pronunciada aligns the allowed pronunciations to the audio, checks for missing or substituted sounds and estimates [what a human rater would accept](docs/DESIGN.md).

<details>
<summary>Run the same comparison</summary>

```sh
curl -fLO https://pronunciada.dev/samples/en-clean.mp3
```

```python
from pronunciada import Scorer

scorer = Scorer("en")
for target in ("good", "wood"):
    result = scorer.score("en-clean.mp3", f"It was {target} for me")
    print(target, f"{result.words[2].prob:.2%}")
```

The spectrogram shows the [speechocean762 recording](site/samples/ATTRIBUTION.md) with word boundaries from `scorer.timings()` on the original transcript.

</details>

## Languages

<picture>
  <source media="(max-width: 640px)" srcset="docs/assets/readme-languages-compact.jpg">
  <img src="docs/assets/languages.jpg" width="100%" alt="English, Mandarin, Japanese, Spanish, French, German, Italian, Brazilian Portuguese, Russian and Korean.">
</picture>

Add Mandarin and Japanese with `pip install "pronunciada[all]"`.

<details>
<summary>Language codes and extra features</summary>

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

## Forced alignment in 40+ languages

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

## For language apps

- [Live scoring](docs/LIVE.md) (experimental) marks correct words with a delay of about 0.4 seconds. The final result flags mistakes.
- [`result.contrast()`](docs/CONTRAST.md) distinguishes between two sounds, like the vowels in *ship* and *sheep*.
- [Build a practice loop](docs/PRACTICE_LOOP.md) to replay a word alongside a reference recording and score the next attempt.

[Browser and Node.js](cpp/npm/) · [C and C++](cpp/) · [CLI](docs/CLI.md) · [HTTP and Docker](docs/SERVER.md) · [Pipecat voice agents](https://github.com/moglearn/pipecat-pronunciada)

## Limits

- Scoring needs a transcript. For unscripted speech, transcribe the recording first.
- Learner benchmarks cover six languages. For Japanese, Korean, Portuguese and Russian, we use altered prompts and recordings rated by volunteers.
- Italian double consonants and Portuguese nasal vowels remain difficult. Japanese pitch accent is not scored. [Sound-by-sound tests](results/contrast_audit.md)

## About

We built Pronunciada at [Moglearn](https://moglearn.com) so learners could practice without uploading their recordings.

[Design](docs/DESIGN.md) · [Experiments](results/) · [Contributing](.github/CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [Citation](CITATION.cff)

[Apache 2.0](LICENSE) covers the code. ZIPA is [CC BY 4.0](https://github.com/lingjzhu/zipa). The Italian, Portuguese and Russian dictionaries derive from Wiktionary and remain under CC BY-SA. See [licensing](docs/LICENSING.md) and [NOTICE](NOTICE) for model and data credits.

# pipecat-pronunciada

Pronunciation scoring for [Pipecat](https://github.com/pipecat-ai/pipecat) voice agents, with [Pronunciada](https://github.com/moglearn/pronunciada).

Your bot asks the user to say a sentence. This processor listens to the user's turn and tells you how well each word and each sound was pronounced. It runs on the machine the bot runs on, with a 52 MB model and no API key, in ten languages: English, Mandarin, Japanese, Spanish, French, German, Italian, Portuguese, Russian and Korean.

It is made for language-tutor bots: read-after-me drills, shadowing, placement checks.

In this 40-second walkthrough a learner interrupts the tutor, and the tutor answers with a tip for the weakest sound in "float". You can [run it yourself](https://github.com/moglearn/pronunciada/tree/media/films/pipecat).

https://github.com/user-attachments/assets/8181efbc-4c64-4637-8f7a-dac71a78547b

## Install

```bash
pip install pipecat-pronunciada
```

Mandarin and Japanese need their text front ends: `pip install "pipecat-pronunciada[zh]"` or `"pipecat-pronunciada[ja]"`.

## Use it in a pipeline

Put the processor after the VAD. It passes every frame on unchanged, so speech recognition and everything after it work as before.

```python
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.audio.vad_processor import VADProcessor

from pipecat_pronunciada import PronunciadaProcessor

scorer = PronunciadaProcessor(lang="en")

@scorer.event_handler("on_pronunciation_result")
async def on_result(processor, frame):
    result = frame.result
    print(result.prob)                 # the sentence, 0 to 1
    for word in result.words:
        print(word.text, word.prob)    # each word
        for phone in word.phones:
            print(" ", phone.ipa, phone.prob)   # each sound

pipeline = Pipeline([
    transport.input(),
    VADProcessor(vad_analyzer=SileroVADAnalyzer()),
    scorer,
    stt,
    # ... the rest of your bot
])
```

Before the user speaks, tell the processor what they are going to say:

```python
scorer.set_reference("It was a beautiful day for a float")
```

or push a frame from anywhere in the pipeline:

```python
await worker.queue_frame(PronunciadaReferenceFrame(text="今天天气很好", lang="zh"))
```

When the turn ends, the processor scores the audio against that text, calls `on_pronunciation_result` and pushes a `PronunciationResultFrame` downstream. The text is used for one turn and then cleared. Turns with no reference text are not scored.

Each score is the probability, from 0 to 1, that a human rater would accept the sound, the word or the sentence. What the result holds is described in the [Pronunciada README](https://github.com/moglearn/pronunciada#readme).

## Options

| Argument | Default | What it does |
|---|---|---|
| `lang` | `"en"` | Language of the reference text. |
| `reference` | `None` | Text for the next turn. |
| `keep_reference` | `False` | Keep the text for every following turn. |
| `end_on_vad` | `False` | End the turn at the first pause the VAD reports. By default it ends with `UserStoppedSpeakingFrame`, and the silence after the speech is left out. |
| `pre_roll_secs` | `0.5` | Audio kept from before the speech began. |
| `min_secs`, `max_secs` | `0.2`, `30` | Shortest turn scored, longest turn kept. |
| `strictness` | `0.5` | 0 is lenient, 1 is strict. |
| `scorer_options` | `None` | Further arguments for `pronunciada.score`. |

Scoring runs in a worker thread, so the pipeline keeps moving. A three-second turn takes about 50 ms on a laptop. The model (52 MB) is downloaded the first time a turn is scored.

## Run the example

[`examples/score_recording.py`](examples/score_recording.py) sends a recording through a pipeline the way a transport would and prints the scores. It needs no account.

```bash
uv run examples/score_recording.py clip.wav "It was a beautiful day for a float" --lang en
```

```text
sentence 0.75  (3.1 s)
  It           0.87  ɪ 0.87  t 0.72
  was          0.97  w 0.99  ɑ 0.98  z 0.98
  a            0.97  ɪ 0.98
  beautiful    0.63  b 0.92  j 0.57  u 0.64  t 0.54  ə 0.53  f 0.83  ə 0.63  l̴ 0.60
  day          0.96  d 0.99  eɪ 0.91
  for          0.93  f 0.97  ɔ 0.94  ɹ 0.90
  a            0.78  ɪ 0.56
  float        0.09  f 0.84  l 0.26  oʊ 0.35  t 0.57
```

The recording is a learner from the speechocean762 test set. The annotators marked the /l/ of "float" as dropped.

## Compatibility

Tested with Pipecat v1.18.0 and Pronunciada 1.3.0, Python 3.12. Needs Python 3.11 or later.

## Tests

```bash
PRONUNCIADA_TEST_CLIP=clip.wav pytest
```

`clip.wav` is a recording of "It was a beautiful day for a float" ([`en-learner-1.mp3`](https://github.com/moglearn/pronunciada/blob/main/site/samples/en-learner-1.mp3) in the Pronunciada repository).

## License

Apache-2.0. Pronunciada's own code is Apache-2.0; the licenses of its models and word lists are listed in its [licensing notes](https://github.com/moglearn/pronunciada/blob/main/docs/LICENSING.md).

# Word times and playback ranges

`timings` says where every word and sound of a known text sits in a recording, and gives a range to
play for each word. Its main use is an A/B button: play the learner's word, then the same word cut
from a reference recording.

```python
from pronunciada import Scorer

scorer = Scorer("en")
ref = scorer.timings("reference.wav", "It was a beautiful day", check=False)
mine = scorer.timings("learner.wav", "It was a beautiful day")

w = ref.words[3]                       # "beautiful"
print(w.start, w.end)                  # where the word is, in seconds
print(w.clip_start, w.clip_end)        # what to play
print([(s.ipa, s.start, s.end) for s in w.sounds])
```

From the command line: `pronunciada timings AUDIO "TEXT" --lang en` (add `--json` for the full result).

## What comes back

| Field | Meaning |
|---|---|
| `fits` | `False` when the text cannot be this recording (too long for the audio, or none of its sounds heard). No times are given then. |
| `words[i].found` | `False` when the word was judged not said. It has no times. |
| `words[i].start`, `.end` | The word, in seconds, on a 5 ms grid. |
| `words[i].clip_start`, `.clip_end` | The range to play: the word with 30 ms on each side, stopped at a pause. |
| `words[i].clip_words` | First and last index of the words the range covers. A word shorter than 0.12 s is played with its neighbor. |
| `words[i].sounds` | Each sound with its IPA symbol, start and end. |

`padding=` and `short_word=` change the two settings. `check=False` skips the checks that the text
was said and gives every word a time; use it for a reference recording you know matches the text. A
reference recording does not change, so compute its times once and keep them.

## How exact it is

On held-out native read speech the range keeps the whole word 94.3 % of the time in English, 99.1 %
in Mandarin and 93.0 % in German, and lets in a piece of a neighboring word 5 to 12 % of the time.
Word edges are within 50 ms of the reference about 94 % of the time in English and 99 % in Mandarin.
The tables, the data and what was not measured are in
[results/timings.md](../results/timings.md).

Two limits to plan for. The test sets are native read speech; a hesitant learner's edges are likely
less exact. And synthetic reference voices were not measured, so listen to a few clips before
shipping a voice.

`timings` is a separate pass from `score` and does not change any score. The `start` and `end` on a
scored word or sound are rougher; use `timings` when you cut audio.

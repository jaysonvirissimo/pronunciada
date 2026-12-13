# Live scoring (experimental)

`Scorer.live(text)` marks the words of a reading as correct while the speaker is still talking, and
`finish()` gives the normal result for the whole recording.

This function is experimental. Its names and its behavior may change in a later version, and the C++
core does not have it. The measurements are in [results/live.md](../results/live.md).

```python
from pronunciada import Scorer

scorer = Scorer("en")
live = scorer.live("It was a beautiful day", sample_rate=16000)

for chunk in microphone():              # mono samples, float in [-1, 1] or int16, any chunk size
    state = live.feed(chunk)
    green = [w.correct for w in state.words]     # color these words now

result = live.finish()                  # the same SentenceResult as scorer.score(recording, text)
```

## What it reports

One thing per word: `correct`. It turns true when the word has been said and passes, about 0.4 s
after the word ends, and it stays true until `finish()`.

A word that is not marked has no verdict yet. It may be unsaid, unclear or wrong, and live scoring
does not say which. Mistakes come from `finish()`: color them from `result.words` when the speaker
stops. `finish()` also sets every `correct` from the final result.

A mistake is not reported early because it cannot be judged well early: a wrong word only becomes
certain once more of the sentence is heard, while a good word is clear at once. On learners
reading in six languages, 0.2 to 1.2 % of the words marked `correct` were wrong in the final
result.

## What it assumes

One reading of the given text, from the first word to the last. When the speaker restarts,
repeats a phrase or says something else, marking pauses until the text is followed again, so some
words stay unmarked until `finish()`. It is not meant for free speech: on learners telling a story
in their own words, 2.5 % of the marked words were wrong at the end.

## Cost

The speech model hears a recording as a whole, so each update hears audio again: all of it for
the first four seconds, then only the last few seconds. Updates come every 0.2 s or slower, spaced
so that they use about a quarter of one laptop processor's time (0.2 s of computing per second of
speech). `budget=` sets that share and `interval=` the shortest gap: `budget=0.12` halves the
cost and adds about 0.15 s to the delay. It has not been timed on a phone.

# Live scoring (experimental)

`Scorer.live(text)` scores a reading while the speaker is still talking. Each word moves from
`pending` to `correct`, `likely_wrong` or `wrong` as the audio arrives, and `finish()` gives the normal
result for the whole recording.

This function is experimental. Its names and its behavior may change in a later version, and the C++
core does not have it. The measurements are in [results/live.md](../results/live.md).

```python
from pronunciada import Scorer

scorer = Scorer("en")
live = scorer.live("It was a beautiful day", sample_rate=16000)

for chunk in microphone():              # mono samples, float in [-1, 1] or int16, any chunk size
    state = live.feed(chunk)
    for w in state.words:
        print(w.text, w.state)          # pending, correct, likely_wrong, wrong
    if state.lost:
        ...                             # the speaker is not following the text

result = live.finish()                  # the same SentenceResult as scorer.score(recording, text)
```

## What the states mean

| State | Meaning | Can it change before `finish()`? |
|---|---|---|
| `pending` | No verdict yet. | Yes |
| `correct` | The word passes. Shown about 0.4 s after the word ends. | No |
| `likely_wrong` | The first look at the word was low. | Yes, to `correct` or `wrong` |
| `wrong` | A second look, one word later, was low too. | No |

`finish()` sets every word from the final result, so a state can still change there. On unseen
learner recordings under 1 % of the words shown as `correct` were wrong at the end. A mistake is
signalled while the speaker talks about a third of the time; the others are in the last two words
or need the rest of the sentence, and arrive with `finish()`.

## Recommended display: green live, mistakes at the end

Show `correct` as it arrives and nothing else while the speaker talks. Leave every other word plain,
and color the mistakes from the result of `finish()`.

```python
state = live.feed(chunk)
green = [w.state == "correct" for w in state.words]     # show these now
...
result = live.finish()                                   # then color mistakes from result.words
```

This uses the part that is measured to hold: on unseen learner recordings 0.4 % of the words shown
as `correct` were wrong at the end. `likely_wrong`, `wrong` and `lost` are less reliable (see
below and the results page) and are best left out of what the learner sees. With this display a
restart shows nothing false: some words stay plain until the final result.

## What it assumes

One reading of the text, from the first word to the last. A speaker who restarts, repeats a phrase
or says something else is not followed. Two things then happen: no new verdict is shown while the
place in the text is unsure, and `state.lost` turns true when the text is clearly not being
followed. `lost` catches about a third of the readings of another text and a fifth of restarts, and a few
clean readings set it off, so treat it as a hint. `finish()` scores the whole recording against the text as `score()` would.

## Cost

The speech model hears a whole recording at once, so every update hears the audio so far again.
Updates come every 0.2 s and are spaced further apart on long recordings, which keeps the cost
near 0.2 s of one laptop processor per second of speech. `interval=` and `budget=` change the two
settings. It has not been timed on a phone.

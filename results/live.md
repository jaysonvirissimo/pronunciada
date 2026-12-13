# Live scoring (`Scorer.live`, experimental)

`Scorer.live(text)` gives each word a state while the speaker is still talking, and the normal result
at the end ([docs/LIVE.md](../docs/LIVE.md)). This page says how often what it shows early holds at the
end, how late it is, what it costs, and what it does when the speaker does not follow the text.

## Method

Recordings are fed to it in 0.1 s chunks as if spoken live. A word's delay is the time from the end
of the word (in the final result) to the moment its state is set, computing time included. "Wrong at
the end" compares a state shown early with the final result of `score()` on the whole recording,
which is the reference here; the final result's own accuracy is on the benchmark pages.

Every setting was chosen on speechocean762 train recordings. The test recordings below were not
used for any choice and were scored once with the final code.

## Learners (speechocean762 test, English)

150 recordings, 996 words, 3.9 s on average.

| | |
|---|---|
| Words shown `correct` before the end | 79.2 % |
| Of those, wrong at the end | 0.38 % |
| Delay of `correct` | 0.41 s median, 1.18 s for the slowest tenth |
| `likely_wrong` shown | 25, of which 92 % wrong at the end; 0.96 s median |
| `wrong` shown | 15, one withdrawn at the end; 1.63 s median |
| Computing time | 0.18 s per second of speech (laptop, three threads) |
| Recordings reported `lost` | 3 of 150 |

Of the 86 words that are wrong in the final result, 30 % were signalled while the speaker talked,
43 % are among the last two words of the recording (their verdict comes with `finish()`, right after
the speech ends), and 27 % were only known at the end.

An earlier run of 150 other test recordings, before the lost-place rules below were added, gave
73.9 % shown correct with 0.58 % wrong at the end, and 42 % of the final mistakes signalled while
speaking. The lost-place rules trade some early mistakes for fewer false ones.

## Native speakers, long sentences (FLEURS validation)

20 recordings per language, 11 to 13 s each.

| | Words | Shown `correct` | Wrong at the end | Delay, median | Cost per second | Reported `lost` |
|---|---|---|---|---|---|---|
| Mandarin | 432 | 94.7 % | 0.24 % | 0.51 s | 0.22 s | 0 of 20 |
| Japanese | 453 | 95.1 % | 0.23 % | 0.44 s | 0.22 s | 0 of 20 |
| German | 394 | 97.2 % | 1.04 % | 0.56 s | 0.22 s | 3 of 20 |
| Spanish | 544 | 97.8 % | 0.00 % | 0.51 s | 0.22 s | 2 of 20 |

The cost stays level on long recordings because updates are spaced further apart as the recording
grows. Five of forty German and Spanish native readings were reported `lost` although the speaker
followed the text; that is a fault of the signal and is not explained yet. Italian, Portuguese,
Russian, Korean and French were not run.

## Why a word waits for the next one

On 80 train recordings, with the word ends taken from the final result:

| The word is scored | Verdict differs from the final one |
|---|---|
| with nothing after it | 20.3 % |
| 0.3 s later, audio cut where it is | 5.1 % |
| once the next word is complete, audio cut at that word's end | 3.6 % |
| the same, counting only scores below 0.25 or above 0.75 | 0.5 % |

Nearly all of the differences are a low early score for a word that passes at the end. Three things
that did not make the early look at a wrong word more reliable: a model that predicts the final
verdict from the early numbers, a second scoring of the same moment on a different cut of the audio,
and checking that the tracked word edges hold from one update to the next. Most false early marks
were the first word of the sentence scored when only two words had been heard, so a low score is
shown only once three words are heard.

## When the speaker does not follow the text

Built from 60 test recordings: the same recording as it is, with the first half said once more
before the full reading (restart), with one word in the middle said twice (repeat), and scored
against the text of another recording.

| | Reported `lost` | Words shown `correct` | Marked `likely_wrong` or `wrong` | of those, fine in the clean reading |
|---|---|---|---|---|
| As recorded | 1.7 % | 84.2 % | 14 | 2 |
| Restart | 20.0 % | 77.8 % | 23 | 15 |
| One word repeated | 1.7 % | 80.8 % | 17 | 5 |
| Another text | 35.0 % | 5.9 % | 24 | |

A reading of another text gets almost no `correct` word, with or without the `lost` signal. A
restart is the weak case: it is reported one time in five and still produces false marks. These
stumbles were made by cutting recordings, so real restarts, with their hesitations, may behave
differently.

## Not measured

- A phone. The cost above is a laptop's.
- Real recordings of learners who restart or repeat.
- Learners in languages other than English.
- The C++ core does not have this function.

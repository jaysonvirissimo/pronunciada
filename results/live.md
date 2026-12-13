# Live scoring (`Scorer.live`, experimental)

`Scorer.live(text)` marks words as correct while the speaker is still talking, and gives the normal
result at the end ([docs/LIVE.md](../docs/LIVE.md)). This page says how often a mark shown early
holds at the end, how late it comes, what it costs, and what happens when the speaker does not
follow the text.

## Method

Recordings are fed in 0.1 s chunks as if spoken live. A word's delay is the time from the end of
the word (in the final result) to the moment it is marked, computing time included. "Wrong at the
end" is the share of words marked correct while reading that fail in the final result of `score()`
on the whole recording. The final result is the reference here; its own accuracy is on the
benchmark pages.

Every setting was chosen on speechocean762 train recordings and FLEURS validation recordings of
native speakers. The learner sets below had no part in any setting. Each was scored with the final
code.

## Learners reading a text

| Learners of | Set | Recordings | Words | Marked correct while reading | Of those, wrong at the end | Delay, median / slowest tenth |
|---|---|---|---|---|---|---|
| English | speechocean762 test | 150 | 996 | 78.7 % | 0.38 % | 0.41 / 1.07 s |
| German | LeaP | 120 | 1,368 | 87.1 % | 0.84 % | 0.39 / 0.80 s |
| French | L2-FOC | 120 | 1,067 | 92.2 % | 0.20 % | 0.34 / 0.78 s |
| Italian | L2-FOC | 120 | 897 | 93.9 % | 0.24 % | 0.32 / 0.76 s |
| Spanish | Heroico | 173 | 846 | 84.4 % | 0.28 % | 0.30 / 0.65 s |
| Mandarin | OMPAL | 120 | 782 | 77.9 % | 1.15 % | 0.42 / 1.25 s |

Computing time was 0.16 to 0.20 s per second of speech on a laptop with three threads. Learners of
Japanese, Korean, Portuguese and Russian were not measured (no learner recordings at hand).

## Native speakers, long sentences (FLEURS validation)

9 to 13 s per recording, 20 recordings per language (25 in English).

| | Words | Marked correct while reading | Of those, wrong at the end | Delay, median / slowest tenth |
|---|---|---|---|---|
| English | 490 | 97.6 % | 0.00 % | 0.41 / 0.83 s |
| German | 394 | 94.9 % | 1.34 % | 0.47 / 0.95 s |
| Spanish | 544 | 97.6 % | 0.00 % | 0.43 / 0.84 s |
| Mandarin | 432 | 95.1 % | 0.24 % | 0.42 / 0.77 s |
| Japanese | 453 | 94.9 % | 0.23 % | 0.39 / 0.64 s |

## Speech that does not follow the text

Learners telling a picture story in their own words (SPLLOC, Spanish; 120 recordings, 890 words,
with hesitations and restarts, scored against the transcript): 77.3 % marked, 2.47 % of those wrong
at the end. Live scoring is for reading a given text.

Stumbles built from 90 speechocean762 test recordings (615 words): the recording as it is, with the
first half said once more before the full reading, with one word in the middle said twice, and
scored against the text of another recording. A false mark is a word marked correct that fails in
the final result of the clean recording.

| | Words marked correct | False marks |
|---|---|---|
| As recorded | 77.2 % | 2 |
| First half said, then the whole text | 74.1 % | 4 |
| One word said twice | 78.5 % | 3 |
| Another text | 4.4 % | all 27 |

These stumbles are cut together from clean recordings; real ones come with hesitations, and the
picture stories above are the closer measure of those.

## Why only correct words are reported early

On 80 train recordings, with the word ends taken from the final result:

| The word is scored | Verdict differs from the final one |
|---|---|
| with nothing after it | 20.3 % |
| 0.3 s later, audio cut where it is | 5.1 % |
| once the next word is complete, audio cut at that word's end | 3.6 % |
| the same, counting only scores below 0.25 or above 0.75 | 0.5 % |

Nearly all of the differences are a low early score for a word that passes at the end. An earlier
version also reported mistakes early. On 150 unseen learner recordings its "likely wrong" marks
were right 92 % of the time, but only 30 % of the final mistakes were signalled while speaking, one
firm "wrong" in fifteen was withdrawn, and a sign that the speaker had left the text caught a third
of the readings of another text while going off on some clean ones. Those outputs were removed.

## Long recordings

After the first four seconds an update hears only the last few seconds again and keeps the older
model output. On 24 learner recordings of 30 s (Speech Accent Archive, 1,656 words):

| | Marked correct | Of those, wrong at the end | Delay, median / slowest tenth |
|---|---|---|---|
| All audio heard at each update | 93.9 % | 0.19 % | 0.95 / 2.12 s |
| Last seconds only (the default) | 95.5 % | 0.13 % | 0.65 / 1.30 s |

With `budget=0.12` on the Japanese sentences above: 0.11 s of computing per second of speech,
94.9 % marked, 0.23 % wrong at the end, delay 0.57 / 1.04 s.

## Not measured

- A phone. The cost above is a laptop's.
- Real recordings of learners who restart or repeat while reading.
- Learners of Japanese, Korean, Portuguese and Russian.
- The C++ core does not have this function.

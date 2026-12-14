# Which number to show

A result carries two kinds of number. They answer different questions and sit on different scales, so
they should not be averaged or compared with each other.

| Field | Level | What it is | Moves with `strictness` |
| --- | --- | --- | --- |
| `prob` | sentence, word, sound | probability that a rater would accept it | yes |
| `score` | word, sound | a grade, on the experts' scale divided by its top mark | no |
| `scores["accuracy"]`, `["fluency"]`, `["prosodic"]`, `["total"]` | sentence | the experts' four 0 to 10 sentence ratings, divided by 10 | no |
| `completeness` | sentence | share of the words that were said | no |

## Pass or fail: `prob`

`prob` is for decisions. At `strictness=0` it is the probability that a rater would call the word at
least understandable, at `strictness=1` that a rater would call it fully correct, and the default 0.5
sits halfway. Mark a word or a sound when its `prob` is under 0.5.

The word's `prob` comes from its own model, which reads more than the sounds. Most of the time the two
levels agree. On the speechocean762 test set (15,967 words), 3.0 % of the words fail while every one of
their sounds passes, and 1.4 % pass with a sound that fails. When they disagree, show the word as
marked and point at its lowest sound.

## A grade for the learner: `score`

`score` is the number to print next to a word or a sound. It is trained on the experts' ratings and
reads like them: on the same test set the experts gave 90 % of the words a 10, and 80 % of the words
get a `score` of 0.95 or more.

## The sentence ratings: `scores`

`scores["total"]` is not an average of the words. It is trained to match the mark the experts gave the
whole sentence, and the experts were sparing with it:

- over the 2,500 test sentences their total averages 7.3 out of 10, while their word marks average
  9.4;
- 18 % of the sentences got a 9 or more, and 6 of the 2,500 got a 10;
- sentences whose words average 8.5 to 9.0 got a total of 5.8 on average from the experts, and get
  0.575 from Pronunciada.

So a sentence with every word present and a few weak sounds lands near 0.6, and 0.8 is a good reading.
Shown as "58 %", that reads as a failing mark, which is not what it means. Three ways to show it that
do not mislead:

- as a mark out of 10 with the scale explained (7 is typical for a learner, 8 is good, 9 is rare);
- the mean of the words' `score`, when the app wants one percentage that reads the way most commercial
  scores do;
- the sentence `prob`, as a pass or fail at the strictness the app has chosen.

## Strictness

`strictness` changes every `prob` and nothing else. An app that finds too many words marked in natural,
connected speech can lower it: dropped or unreleased final consonants and reduced function words are
judged against the full form of the word, and a lower strictness is the setting for accepting them.
`scorer.rescore(result, strictness)` gives the result at another setting without running the model
again.

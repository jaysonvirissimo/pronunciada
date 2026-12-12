# Sound scores for a word recorded on its own

`results/shortword_lone.md` covers the word's own score for a one-word prompt. This page covers the
score of each sound inside that word.

## The problem

The sound model was trained on words inside sentences. On a word recorded alone its sound scores
rank poor sounds less well and let about half of them pass.

Data: speechocean762 (English learners, five expert raters), every word of two or more sounds cut
out of its sentence and scored alone. A sound is good when the experts' rating is 1.8 or more out
of 2 and poor when it is 1.0 or less. Held-out half: 10,982 words, 35,012 sounds, 125 speakers.

| Held-out half | Good vs poor (AUC) | Good sounds below 0.5 | Poor sounds at 0.5 or more |
|---|---|---|---|
| Inside the sentence | 0.951 | | |
| Alone, shipped sound model | 0.900 | 4.0 % | 49.0 % |
| **Alone, one-word sound model** | **0.920** | 3.9 % | **36.7 %** |

The gain in AUC is +0.020 (95 % interval +0.016 to +0.026, speakers resampled). At the same rate of
good sounds failed, a quarter fewer poor sounds pass. Agreement with the raters' score (Pearson)
goes from 0.497 to 0.577.

By place in the word (held out): the first sound is the weakest, and stays the weakest.

| | AUC before | after | Poor accepted before | after |
|---|---|---|---|---|
| First sound | 0.892 | 0.915 | 67.4 % | 53.0 % |
| Middle | 0.899 | 0.918 | 46.6 % | 33.1 % |
| Last sound | 0.899 | 0.914 | 43.2 % | 34.6 % |

## Where the loss comes from

On 300 training recordings each word was scored alone, and again alone but with the speech model's
output for its frames copied from the sentence pass. That recovers a third of the gap (sound AUC
0.931 alone, 0.950 with the sentence's output, 0.991 inside the sentence; the last figure is
in-sample). So most of the loss is not the speech model lacking context. It is the sound model
reading inputs that mean something else when there are no neighboring words. Lead-in recordings in
front of the word do not help the sounds either (AUC 0.926 to 0.929 on 1,690 training words).

## The model

`pronunciada/sound_lone.py`, `pronunciada/data/calib/sound_lone.json`. For a prompt of one word of two
or more sounds, each sound's lenient and strict log-odds come from two logistic regressions on 28
numbers the scorer already has: the shipped sound model's outputs for the sound and for the sounds
on each side, where the sound sits in the word, and the word's own statistics. Fitted on the 11,014
cut-out training words (34,836 sounds, 125 speakers; lenient label: rating above 1.0, strict: at
least 1.8). One shift, taken from speaker-held-out predictions on the training half, sets the rate
of good sounds below 0.5 to the shipped model's 3.6 %, so the whole gain shows as fewer poor sounds
accepted. Nothing was chosen on the held-out half; it was scored once.

It changes only `phones[i].prob` of a one-word prompt. The word's score, the 0-1 `score` grades and
every prompt of two or more words are unchanged. Switch: `PRONUNCIADA_SOUND_LONE=0`.

## Native single words in seven languages

Common Voice single-word clips, development half, each scored against its own word and against
another word of the set. The model was fitted on English learners only, so this is a check, not a
fit.

| | Clips | Own word: sounds below 0.5, before | after | Other word: sounds at 0.5 or more, before | after |
|---|---|---|---|---|---|
| English | 293 | 2.7 % | 4.3 % | 13.7 % | 3.0 % |
| German | 62 | 1.1 % | 2.7 % | 37.6 % | 9.3 % |
| Spanish | 250 | 4.0 % | 6.1 % | 18.0 % | 9.6 % |
| French | 110 | 0.6 % | 0.2 % | 14.5 % | 7.5 % |
| Portuguese | 300 | 0.2 % | 0.8 % | 24.0 % | 6.2 % |
| Russian | 289 | 4.6 % | 3.3 % | 12.1 % | 4.5 % |
| Japanese | 300 | 3.5 % | 4.5 % | 21.9 % | 9.4 % |

Sounds of a wrong word that pass fall by half or more in every language. The cost is that a native
speaker's own sounds are marked a little more often in five of the seven (up to two points).

## Limits

- Alone is still behind inside a sentence (0.920 against 0.951). A third of poor sounds still pass.
- Expert sound ratings exist only for English learners. The other six languages have the native
  check above and no learner test.
- The words were cut from sentences, so they are not quite words said in isolation.
- Mandarin, Korean and Italian keep the shipped sound model, as they do for the word model.
- The C++ core does not have this model yet; for a one-word prompt its sound scores are the old ones.

## Reproduce

    python -m bench.shortword.learner_cut ...          # the cut-out words, scored alone
    python -m bench.shortword.sound_lone_fit cv        # speaker-held-out check on the training half
    python -m bench.shortword.sound_lone_fit fit       # writes the model file
    python -m bench.shortword.sound_lone_fit test      # the held-out half

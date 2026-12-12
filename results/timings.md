# Word times and playback ranges (`pronunciada.timings`)

`pronunciada.timings(audio, text, lang)` gives the start and end of every word and sound of a known text
in a recording, and a range to play for each word. It is meant for an A/B button: the learner's word,
then the same word cut from a reference recording. This page says how accurate the times are and how
the playback settings were chosen.

It is a separate pass from scoring and changes no score. `score()` works on the one or two 20 ms
frames where the speech model is most sure of a sound. Feeding full sound extents to the scoring
models made every score worse or left it level (speechocean762 phone agreement 0.851 to 0.726 with
nothing refitted), so scoring keeps its own spans and the times come from here.

## Method

1. One pass of the speech model without the language adapter. A left-to-right path over the expected
   sounds gives every 20 ms frame to a sound or to a pause.
2. A small network (403 KB, trained on open data only: LibriSpeech, AISHELL-3 and FLEURS in six more
   languages with an aligner as the teacher) reads 325 ms around each edge and places it on a 5 ms grid.
   It is the refiner of `results/align_boundaries.md` on kaldi-native-fbank features.
3. With `check=True` (the default) the scorer's own checks run first: a word the omission model says
   was not said gets no time, and a recording whose text cannot fit, or in which none of the text's
   sounds is heard, is reported as `fits=False`.

The packaged code (NumPy and ONNX Runtime) gives the same edges as the research code in `bench/align`
(PyTorch) within 0.002 ms on 85 recordings in five languages.

## Data

Native read speech. None of it was used to train anything that ships.

| Set | Labels | Development | Held out |
|---|---|---|---|
| English: TIMIT sample (NLTK) | by hand | 79 recordings, 683 words | 76 recordings, 652 words |
| Mandarin: Databaker BZNSYP | by hand (syllables) | 497, 4,407 | 494, 4,871 |
| German: FLEURS | Montreal Forced Aligner | 38, 835 | 96, 2,025 |
| French, Spanish: FLEURS | Montreal Forced Aligner | 23, 497 and 42, 951 | none |

For German, French and Spanish the reference is another aligner, so those rows measure agreement
with it and not error against a person's labels. Recordings whose word count differs between the
two are left out.

## Word edges

Distance between the reported edge and the reference edge.

| | Start: median | within 20 ms | within 50 ms | End: median | within 20 ms | within 50 ms |
|---|---|---|---|---|---|---|
| English, development | 9.7 ms | 72.2 % | 93.9 % | 9.9 ms | 69.0 % | 92.7 % |
| English, held out | 11.9 ms | 65.8 % | 92.0 % | 11.3 ms | 66.7 % | 91.3 % |
| Mandarin, development | 12.7 ms | 77.9 % | 97.7 % | 12.8 ms | 72.4 % | 97.6 % |
| Mandarin, held out | 11.8 ms | 80.0 % | 97.9 % | 12.1 ms | 74.1 % | 97.6 % |
| German, development | 6.0 ms | 80.0 % | 94.3 % | 6.3 ms | 76.8 % | 91.9 % |
| German, held out | 7.3 ms | 75.4 % | 91.5 % | 8.4 ms | 72.0 % | 88.2 % |
| French, development | 5.5 ms | 86.9 % | 94.8 % | 6.1 ms | 81.3 % | 91.8 % |
| Spanish, development | 5.5 ms | 87.0 % | 96.5 % | 5.8 ms | 83.0 % | 95.1 % |

## Playback ranges

A range is the word plus padding on each side. In running speech there is no pause between most
words, so padding trades two faults against each other:

- **cut**: the range loses more than 20 ms of the word at either end;
- **leak**: the range holds more than 60 ms of one neighboring word.

The padding was chosen on the development sets as the value with the lowest `2 x cut + leak`, averaged
over the five languages (a cut word is the worse fault). 30 ms won; 20 ms and 40 ms were next.
Where a pause separates two words the range stops at the pause.

| Padding | English: cut | leak | Mandarin: cut | leak | German: cut | leak | French: cut | leak | Spanish: cut | leak |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 19.2 % | 3.4 % | 17.1 % | 1.2 % | 20.6 % | 2.3 % | 12.9 % | 2.8 % | 13.1 % | 2.0 % |
| 20 ms | 8.6 % | 6.0 % | 4.0 % | 3.8 % | 10.5 % | 6.2 % | 6.8 % | 4.4 % | 5.5 % | 4.6 % |
| **30 ms** | 6.7 % | 9.4 % | 2.0 % | 7.4 % | 7.9 % | 10.5 % | 5.0 % | 5.6 % | 3.9 % | 8.0 % |
| 40 ms | 5.1 % | 16.3 % | 1.3 % | 16.0 % | 5.6 % | 16.5 % | 4.2 % | 10.5 % | 2.9 % | 11.7 % |
| 60 ms | 2.9 % | 60.9 % | 0.6 % | 68.4 % | 4.0 % | 68.4 % | 2.8 % | 61.2 % | 1.8 % | 64.5 % |
| 100 ms | 2.3 % | 95.5 % | 0.3 % | 96.3 % | 3.2 % | 98.0 % | 2.0 % | 96.2 % | 0.7 % | 96.6 % |

Held out, scored once with the settings frozen:

| | Words | Not cut | Leak |
|---|---|---|---|
| English | 652 | 90.5 % | 10.1 % |
| Mandarin | 4,871 | 98.4 % | 5.9 % |
| German | 2,025 | 91.1 % | 13.4 % |

A word shorter than 0.12 s ("a", "the", "in") is played together with the word after it, or the word
before it when it is last (`clip_words` says which words a range covers). That threshold is a
judgment about what is audible on its own; the labels cannot measure it. On the development sets it
joins 4 % (Mandarin) to 21 % (French) of the words to a neighbor.

## Words not found

With `check=True`, a word the omission model judges unsaid has no time. On native recordings that is
a false alarm: 0 of 694 words in English, 3 of 4,438 in Mandarin, 22 of 3,282 in German, 12 of 3,683 in
French and 9 of 3,088 in Spanish (development sets). For a reference recording known to be of the
text, `check=False` gives every word a time and saves one model pass. Twenty-five recordings of the
Spanish FLEURS set hold no sound at all and are reported as `fits=False`.

## Time

Median on a laptop, four threads.

| Recording | With the checks | `check=False` |
|---|---|---|
| 3 s (English) | 82 ms | 46 ms |
| 4 s (Mandarin) | 111 ms | 62 ms |
| 11 s (Spanish) | 255 ms | 142 ms |

A reference recording does not change, so an app can compute its times once and keep them.

## Not measured

- Synthetic reference voices. There are no hand-labelled word times for them here.
- Learner speech. All sets above are native read speech; on hesitant or heavily accented speech the
  edges are likely less exact.
- Korean, Japanese, Italian, Portuguese and Russian run, but have no reference times in this test.
- The C++ core does not have this function yet.

## Reproduce

`bench/align/README.md` describes the data folders. The runs here call `Scorer.timings` on each
recording, keep the word times next to the reference times, and count the two faults with
`pronunciada.timing.clip_ranges`.

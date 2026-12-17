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
3. A second network (1.6 MB, trained on open data only) reads the whole recording and places the same
   edges in its own way. The reported edge is the average of the two. Added after 1.4.0.
4. With `check=True` (the default) the scorer's own checks run first: a word the omission model says
   was not said gets no time, and a recording whose text cannot fit, or in which none of the text's
   sounds is heard, is reported as `fits=False`.

The packaged code (NumPy and ONNX Runtime) gives the same edges as the research code (PyTorch): within
0.002 ms for steps 1 and 2 on 85 recordings in five languages, and within 1 ms for 99.3 % or more of
the edges of step 3 in every set below, before small gaps are closed.

## Data

Native read speech. The English, Mandarin and held-out German recordings were not used to train anything
that ships. The German, French and Spanish development recordings come from the FLEURS training split,
and about four in five of them were also in the training data of the second network. Their rows are
marked with \* and say little about it.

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
| English, development | 9.0 ms | 78.8 % | 95.3 % | 9.1 ms | 75.3 % | 94.4 % |
| English, held out | 10.2 ms | 72.1 % | 93.7 % | 10.0 ms | 71.6 % | 94.0 % |
| Mandarin, development | 10.7 ms | 84.0 % | 98.6 % | 10.9 ms | 81.8 % | 98.5 % |
| Mandarin, held out | 10.1 ms | 85.5 % | 98.8 % | 10.7 ms | 82.1 % | 98.8 % |
| German, development\* | 8.1 ms | 79.8 % | 95.7 % | 8.0 ms | 77.7 % | 93.2 % |
| German, held out | 9.1 ms | 74.3 % | 93.1 % | 9.1 ms | 71.6 % | 90.1 % |
| French, development\* | 6.0 ms | 85.3 % | 95.4 % | 6.5 ms | 80.3 % | 92.6 % |
| Spanish, development\* | 7.0 ms | 85.4 % | 97.6 % | 7.5 ms | 80.1 % | 96.0 % |

### Against 1.4.0

Held out. In 1.4.0 the edge came from steps 1 and 2 alone.

| | Starts within 20 ms | Ends within 20 ms | Words not cut | Leak |
|---|---|---|---|---|
| English | 65.8 % → 72.1 % | 66.7 % → 71.6 % | 90.5 % → 94.3 % | 10.1 % → 8.7 % |
| Mandarin | 80.0 % → 85.5 % | 74.1 % → 82.1 % | 98.4 % → 99.1 % | 5.9 % → 4.7 % |
| German | 75.4 % → 74.3 % | 72.0 % → 71.6 % | 91.1 % → 93.0 % | 13.4 % → 11.7 % |

The German, French and Spanish medians are 0.5 to 2 ms further from the Montreal Forced Aligner than
before. Step 2 was trained to imitate that aligner. The new network's labels were corrected away from
it, so less agreement with it is expected. The plain average was chosen on the development sets and
the fourteen-language set below. The held-out sets had been scored once for 1.4.0 and were scored twice
for this version: the first run showed the gain, then gaps under 20 ms between words were closed (the
rule step 2 already had) and the final code was scored again.

### Fourteen languages with edges checked by people

[WildPhonemes](https://doi.org/10.5281/zenodo.24484757) (Abdul and Liu, 2026): 1,203 Common Voice clips, 14,939 words.
Annotators corrected edges that started from the midpoint of two aligners. The sounds are given, so this
tests the edges and not the text front-end. Word starts and ends within 25 ms, the tolerance its authors use:

| | 1.4.0 | Now |
|---|---|---|
| **All** | 73.4 % | **76.9 %** |
| English | 68.6 % | 71.5 % |
| Mandarin | 72.5 % | 78.4 % |
| Spanish | 80.6 % | 82.2 % |
| French | 71.7 % | 74.6 % |
| Russian | 76.2 % | 80.0 % |
| Japanese | 78.5 % | 81.8 % |
| Korean | 77.3 % | 79.1 % |
| Arabic | 59.0 % | 64.1 % |
| Greek | 75.3 % | 78.2 % |
| Tamil | 55.7 % | 60.1 % |
| Thai | 77.2 % | 81.4 % |
| Urdu | 74.4 % | 77.8 % |
| Vietnamese | 64.3 % | 71.4 % |
| Cantonese | 78.9 % | 80.7 % |

This set was also looked at when the average was chosen over the new network alone, so it is not a blind test.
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
| 0 | 15.5 % | 1.8 % | 14.7 % | 0.7 % | 19.9 % | 1.8 % | 14.7 % | 2.4 % | 17.4 % | 1.2 % |
| 20 ms | 6.7 % | 5.4 % | 2.8 % | 2.6 % | 9.6 % | 5.9 % | 5.8 % | 3.8 % | 5.3 % | 3.5 % |
| **30 ms** | 4.4 % | 8.3 % | 1.2 % | 5.7 % | 6.3 % | 10.3 % | 4.2 % | 6.0 % | 2.9 % | 7.6 % |
| 40 ms | 3.2 % | 13.5 % | 0.7 % | 13.6 % | 4.6 % | 15.3 % | 3.6 % | 10.5 % | 1.8 % | 11.8 % |
| 60 ms | 2.2 % | 63.4 % | 0.3 % | 68.6 % | 3.1 % | 69.8 % | 2.0 % | 60.8 % | 1.3 % | 64.7 % |
| 100 ms | 1.0 % | 96.5 % | 0.1 % | 96.7 % | 2.9 % | 98.3 % | 0.6 % | 96.0 % | 0.8 % | 96.4 % |

The same 30 ms won again with the new edges, also on English and Mandarin alone. Held out:

| | Words | Not cut | Leak |
|---|---|---|---|
| English | 652 | 94.3 % | 8.7 % |
| Mandarin | 4,871 | 99.1 % | 4.7 % |
| German | 2,025 | 93.0 % | 11.7 % |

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
| 3 s (English) | 93 ms | 59 ms |
| 4 s (Mandarin) | 121 ms | 77 ms |
| 11 s (Spanish) | 277 ms | 177 ms |

The second network adds 11 to 15 ms to a clip of 3 to 4 s and 36 to 48 ms to one of 11 s. A recording longer than
20 s is done in pieces of about 12 s; on a 48 s test recording that gave the same edges as one pass.

A reference recording does not change, so an app can compute its times once and keep them.

## Not measured

- Synthetic reference voices. There are no hand-labelled word times for them here.
- Learner speech. All sets above are native read speech; on hesitant or heavily accented speech the
  edges are likely less exact.
- Italian and Portuguese run, but have no reference times here. Korean, Japanese and Russian are measured only
  with the sounds given (the fourteen-language table).
- The C++ core does not have this function yet.

## Training data and credits

The second network learned from LibriSpeech (CC BY 4.0), AISHELL-3 (Apache-2.0), FLEURS (CC BY 4.0),
[NB Tale](https://www.nb.no/sprakbanken/en/resource-catalogue/oai-nb-no-sbr-31/) from the National Library of
Norway (CC0) and 27 languages of [DoReCo 2.0](https://doreco.huma-num.fr/) (Seifart, Paschen and Stave, eds.), using only the recordings
and annotations under CC BY 4.0: Cashinahua (Reiter, Sabine); Gorwaa (Harvey, Andrew); Kakabe (Vydrina, Alexandra); Daakie (Krifka, Manfred); Sadu (Xu, Xianming / Bai, Bibo); Tabasaran (Bogomolova, Natalia / Ganenkov, Dmitry / Schiborr, Nils Norman); Mojeño Trinitario (Rose, Françoise); Vera'a (Schnell, Stefan); Arapaho (Cowell, Andrew); Bora (Seifart, Frank); Dalabon (Ponsonnet, Maïa); Asimjeeg Datooga (Griscom, Richard); Fanbyak (Franjieh, Michael); Baïnounk Gubëeher (Cobbinah, Alexander Yao); Jejuan (Kim, Soung-U); Kamas (Gusev, Valentin / Klooster, Tiina / Wagner-Nagy, Beáta / Arkhipov, Alexandre); Komnzo (Döhler, Christian); Northern Kurdish (Kurmanji) (Haig, Geoff / Vollmer, Maria / Thiele, Hanna); Nǁng (Güldemann, Tom / Ernszt, Martina / Siegmund, Sven / Witzlack-Makarevich, Alena); Texistepec Popoluca (Wichmann, Søren); Resígaro (Seifart, Frank); Ruuli (Witzlack-Makarevich, Alena / Namyalo, Saudah / Kiriggwajjo, Anatol / Molochieva, Zarina); Sanzhi Dargwa (Forker, Diana / Schiborr, Nils Norman); Savosavo (Wegener, Claudia); Sümi (Teo, Amos); Svan (Gippert, Jost); Teop (Mosel, Ulrike).

## Reproduce

`bench/align/README.md` describes the data folders. The runs here call `Scorer.timings` on each
recording, keep the word times next to the reference times, and count the two faults with
`pronunciada.timing.clip_ranges`.

# Phone boundaries from ZIPA, against hand labels and against the sherpa-onnx forced aligner

7 December 2026. Asked for in k2-fsa/sherpa-onnx#4406: how accurate are phone boundaries from ZIPA, start and
end separately, in English and Mandarin, against hand-made boundaries and against the aligner sherpa-onnx has
today (MFA GMM models). Code: `bench/align/`.

## Short version

- ZIPA's CTC output on its own is clearly worse than the MFA models: 62 to 67 % of boundaries within 20 ms of
  the hand label, against 81 to 86 %.
- A small refiner on top (26,785 weights, 110 KB as ONNX) closes the gap. Trained only on open data, with the
  MFA models' own output as the target, it is level with the best English MFA model and 1.2 points ahead of
  the best Chinese one.
- Tuned further on 80 hand-labelled English sentences it is 5 points ahead of the best English MFA model on
  speakers it has not heard (87.5 % against 81.3 % of phone starts within 20 ms; mean error 10 ms against 14 ms).
  Those sentences are non-commercial data, so this version cannot be shipped as it is.
- A later version of the refiner takes the phones as articulatory features and is trained on eight languages.
  It is level with the best English MFA model, 1.7 points ahead of the best Chinese one, and on 41 languages
  it never saw, kept aside until the end, it lifts boundaries within 20 ms from 61 % to 80 % (starts) and from
  57 % to 72 % (ends). Sections further down.
- Cost: one pass of ZIPA plus the refiner runs 66 times faster than real time on a laptop. The MFA models run
  300 to 700 times faster than real time.

## Method

1. **Segmentation.** Blank is not treated as silence or as a phone. At every frame the blank probability is
   removed and the rest renormalised: ZIPA was trained with CR-CTC and keeps a usable distribution over phones
   in most frames (only 37 % of speech frames have blank above 0.5, and in those the best non-blank token still
   matches the hand label 45 % of the time). A plain left-to-right Viterbi over the expected phones, without a
   blank state, then gives every frame to a phone. Silence is an optional state at the ends and between words,
   scored from the frame energy. This alone gives 20 ms steps and the 62 to 67 % above.
2. **Refiner.** For each phone edge, a small 1-D convolutional network reads 325 ms (65 steps of 5 ms) around the first estimate:
   a 32-band log-mel spectrogram at 5 ms steps, the renormalised probabilities of the phone on each side, the
   blank probability, and the identities of the two phones. It outputs where in the window the edge is.
   Neighbouring edges that cross or nearly touch are joined.
3. **Training targets.** No hand labels: the sherpa-onnx aligner itself (english-mfa v3.0.0 on LibriSpeech
   dev-clean and dev-other, zh-aishell3-pinyin on 1,262 AISHELL-3 recordings; about 145,000 edges). The window
   is placed at random around the target during training, so "the middle" carries no information.
   The hand-tuned version continues from there on the development halves of the two test sets.

Things that did not help: four passes of ZIPA on audio delayed by 0 / 5 / 10 / 15 ms (same accuracy as one
pass), a wider network (worse), the median of three MFA models as target (same), averaging the refiner with
its teacher (same: it makes the same mistakes as its teacher 85 % of the time).

## Test data

- **English:** the TIMIT sample distributed with NLTK (160 sentences, 16 speakers, hand-verified phone
  boundaries; CC BY-NC-SA). Split by speaker: 8 speakers for development, 8 for the test. Closure and release
  of a stop are joined, labels are folded to 39 classes, and a system's phones are lined up with the hand
  labels by edit distance; only phones that line up are scored.
- **Mandarin:** Databaker BZNSYP (one professional speaker, hand-corrected initial and final boundaries;
  non-commercial). Every tenth sentence: 500 for development, 500 for the test. Scored at the start and end of
  every initial and final. Two of the three sherpa-onnx Chinese models were trained on this corpus.
- Every table uses only the boundaries that all systems produced. Text is the only input besides the audio:
  each system uses its own lexicon.
- All settings were chosen on the development halves; the test halves were scored once.

## Results (test halves)


### en phone boundaries, test half: 2101 units on 79 recordings (boundaries every system produced)

| system | side | mean abs error | median | within 10 ms | within 20 ms | within 50 ms |
|---|---|---|---|---|---|---|
| english-mfa-v3.1.0 | start | 16.2 ms | 7.5 ms | 58.2 % | 76.9 % | 94.3 % |
| english-mfa-v3.1.0 | end | 15.8 ms | 7.5 ms | 61.5 % | 81.7 % | 94.3 % |
| english-mfa-v3.0.0 | start | 13.7 ms | 7.5 ms | 61.5 % | 81.3 % | 96.1 % |
| english-mfa-v3.0.0 | end | 13.4 ms | 7.5 ms | 62.6 % | 84.0 % | 95.7 % |
| english-mfa-v2.2.1 | start | 13.7 ms | 7.5 ms | 60.3 % | 79.1 % | 95.8 % |
| english-mfa-v2.2.1 | end | 13.2 ms | 7.5 ms | 61.3 % | 82.0 % | 95.7 % |
| ZIPA, no refiner | start | 20.7 ms | 15.1 ms | 33.3 % | 61.6 % | 92.7 % |
| ZIPA, no refiner | end | 19.6 ms | 14.4 ms | 35.5 % | 64.8 % | 93.6 % |
| ZIPA + refiner (open data) | start | 13.1 ms | 6.7 ms | 63.6 % | 81.3 % | 96.0 % |
| ZIPA + refiner (open data) | end | 12.0 ms | 6.5 ms | 65.6 % | 84.8 % | 96.1 % |
| ZIPA + refiner (hand-tuned) | start | 10.2 ms | 4.4 ms | 75.0 % | 87.5 % | 96.6 % |
| ZIPA + refiner (hand-tuned) | end | 9.6 ms | 4.5 ms | 74.8 % | 88.0 % | 97.0 % |

### en word boundaries: 652 units on 76 recordings (boundaries every system produced)

| system | side | mean abs error | median | within 10 ms | within 20 ms | within 50 ms |
|---|---|---|---|---|---|---|
| english-mfa-v3.1.0 | start | 24.0 ms | 14.9 ms | 39.0 % | 58.6 % | 88.0 % |
| english-mfa-v3.1.0 | end | 24.8 ms | 12.5 ms | 41.7 % | 64.3 % | 86.0 % |
| english-mfa-v3.0.0 | start | 20.0 ms | 12.5 ms | 43.7 % | 65.6 % | 91.6 % |
| english-mfa-v3.0.0 | end | 22.6 ms | 12.5 ms | 44.5 % | 67.0 % | 87.3 % |
| english-mfa-v2.2.1 | start | 22.5 ms | 13.1 ms | 41.7 % | 59.7 % | 90.0 % |
| english-mfa-v2.2.1 | end | 23.2 ms | 12.5 ms | 43.3 % | 63.7 % | 86.5 % |
| ZIPA, no refiner | start | 27.2 ms | 19.6 ms | 29.0 % | 50.8 % | 84.8 % |
| ZIPA, no refiner | end | 26.5 ms | 17.5 ms | 34.0 % | 55.4 % | 85.9 % |
| ZIPA + refiner (open data) | start | 20.5 ms | 11.5 ms | 47.2 % | 66.7 % | 91.4 % |
| ZIPA + refiner (open data) | end | 20.6 ms | 10.7 ms | 49.1 % | 68.1 % | 89.6 % |
| ZIPA + refiner (hand-tuned) | start | 16.2 ms | 6.0 ms | 67.0 % | 79.9 % | 91.9 % |
| ZIPA + refiner (hand-tuned) | end | 15.8 ms | 7.1 ms | 61.5 % | 77.8 % | 92.9 % |
ZIPA + refiner (open data) minus english-mfa-v3.1.0: within 20 ms +3.8 points [+2.4, +5.3]; mean error -3.5 ms [-5.2, -2.1]
ZIPA + refiner (open data) minus english-mfa-v3.0.0: within 20 ms +0.4 points [-1.1, +2.1]; mean error -1.1 ms [-3.9, +0.5]
ZIPA + refiner (open data) minus english-mfa-v2.2.1: within 20 ms +2.6 points [+1.2, +3.8]; mean error -0.9 ms [-1.5, -0.3]
ZIPA + refiner (open data) minus ZIPA, no refiner: within 20 ms +19.9 points [+17.8, +22.1]; mean error -7.6 ms [-8.3, -6.9]
ZIPA + refiner (hand-tuned) minus english-mfa-v3.1.0: within 20 ms +8.4 points [+6.8, +10.1]; mean error -6.1 ms [-7.9, -4.5]
ZIPA + refiner (hand-tuned) minus english-mfa-v3.0.0: within 20 ms +5.1 points [+3.5, +6.8]; mean error -3.6 ms [-6.1, -2.1]
ZIPA + refiner (hand-tuned) minus english-mfa-v2.2.1: within 20 ms +7.2 points [+5.8, +8.7]; mean error -3.6 ms [-4.3, -2.8]
ZIPA + refiner (hand-tuned) minus ZIPA, no refiner: within 20 ms +24.5 points [+22.5, +26.5]; mean error -10.2 ms [-11.0, -9.4]

Phones each system lined up with a hand label on its own: english-mfa v3.1.0 2,163, v3.0.0 2,293, v2.2.1 2,301, ZIPA (all three rows) 2,437. The MFA models turn a word they do not know into one unknown-word unit, which has no phones to compare.
Time after the ZIPA pass, for 250 s of audio: 0.1 s for the segmentation alone, 1.3 s with the refiner.


### zh phone boundaries, test half: 15140 units on 478 recordings (boundaries every system produced)

| system | side | mean abs error | median | within 10 ms | within 20 ms | within 50 ms |
|---|---|---|---|---|---|---|
| zh-aishell3-pinyin | start | 11.8 ms | 9.8 ms | 51.6 % | 86.1 % | 99.1 % |
| zh-aishell3-pinyin | end | 12.1 ms | 9.7 ms | 52.0 % | 85.3 % | 98.8 % |
| zh-large-pinyin | start | 11.8 ms | 10.0 ms | 49.8 % | 85.1 % | 99.2 % |
| zh-large-pinyin | end | 11.6 ms | 9.9 ms | 50.8 % | 85.9 % | 99.2 % |
| zh-biaobei-pinyin | start | 13.6 ms | 10.8 ms | 45.4 % | 76.1 % | 98.8 % |
| zh-biaobei-pinyin | end | 13.3 ms | 10.2 ms | 47.3 % | 77.2 % | 99.0 % |
| ZIPA, no refiner | start | 17.2 ms | 14.2 ms | 36.4 % | 66.2 % | 97.2 % |
| ZIPA, no refiner | end | 17.1 ms | 13.9 ms | 37.1 % | 67.0 % | 97.2 % |
| ZIPA + refiner (open data) | start | 11.8 ms | 9.0 ms | 54.6 % | 87.7 % | 98.5 % |
| ZIPA + refiner (open data) | end | 11.9 ms | 9.1 ms | 54.2 % | 86.2 % | 98.5 % |
| ZIPA + refiner (hand-tuned) | start | 4.3 ms | 2.3 ms | 91.7 % | 97.1 % | 99.6 % |
| ZIPA + refiner (hand-tuned) | end | 4.5 ms | 2.3 ms | 90.8 % | 96.7 % | 99.5 % |
ZIPA + refiner (open data) minus zh-aishell3-pinyin: within 20 ms +1.2 points [+0.6, +1.8]; mean error -0.1 ms [-0.5, +0.2]
ZIPA + refiner (open data) minus zh-large-pinyin: within 20 ms +1.4 points [+0.9, +1.9]; mean error +0.2 ms [-0.0, +0.4]
ZIPA + refiner (open data) minus zh-biaobei-pinyin: within 20 ms +10.3 points [+9.6, +10.9]; mean error -1.6 ms [-1.8, -1.4]
ZIPA + refiner (open data) minus ZIPA, no refiner: within 20 ms +20.3 points [+19.5, +21.1]; mean error -5.3 ms [-5.5, -5.1]
ZIPA + refiner (hand-tuned) minus zh-aishell3-pinyin: within 20 ms +11.2 points [+10.6, +11.7]; mean error -7.6 ms [-7.9, -7.2]
ZIPA + refiner (hand-tuned) minus zh-large-pinyin: within 20 ms +11.4 points [+10.8, +11.9]; mean error -7.3 ms [-7.5, -7.1]
ZIPA + refiner (hand-tuned) minus zh-biaobei-pinyin: within 20 ms +20.2 points [+19.6, +20.9]; mean error -9.1 ms [-9.3, -8.9]
ZIPA + refiner (hand-tuned) minus ZIPA, no refiner: within 20 ms +30.3 points [+29.5, +31.0]; mean error -12.8 ms [-13.0, -12.5]

Units each system lined up with a hand label on its own: zh-aishell3-pinyin 15,295, zh-large-pinyin 15,300, zh-biaobei-pinyin 15,299, ZIPA (all three rows) 15,663.
Time after the ZIPA pass, for 2,202 s of audio: 0.9 s for the segmentation alone, 9.9 s with the refiner.

"minus" lines: difference with a 95 % interval from resampling recordings 2,000 times.

## Expected phones from espeak-ng

The tables above take the expected phones from this library's own text front-end, which is Python. sherpa-onnx
already carries espeak-ng for its speech synthesis models, so the same test was run with the phones from
`espeak-ng --ipa` and a short symbol table (`bench/align/espeak_targets.py`): stress and length marks dropped,
the few symbols ZIPA does not have rewritten (ɚ, ᵻ, ɡ in English; the ASCII spellings of aspirated and
retroflex sounds in Mandarin), and Mandarin cut into syllables at the tone marks. The refiner is the same
file, trained on the other front-end's phones. Within 20 ms, start / end, on the boundaries every system produced:

| | English (2,095 phones, 79 recordings) | Mandarin (14,903 units, 473 recordings) |
|---|---|---|
| best MFA model (english-mfa v3.0.0, zh-aishell3-pinyin) | 81.2 % / 83.9 %, 13.7 / 13.5 ms | 86.2 % / 85.4 %, 11.8 / 12.1 ms |
| ZIPA, no refiner | 61.6 % / 64.0 %, 20.7 / 20.0 ms | 61.2 % / 60.0 %, 20.0 / 20.8 ms |
| ZIPA + refiner (open data) | 80.7 % / 83.2 %, 13.8 / 13.1 ms | 87.5 % / 86.0 %, 12.4 / 12.4 ms |

Against the best MFA model the refiner is at -0.6 points [-2.3, +1.3] in English (level) and +1.0 points
[+0.4, +1.6] in Mandarin, so the result does not depend on the text front-end. In English espeak-ng gave
phones for every word (2,430 lined up with a hand label). In Mandarin 20 of the 500 test sentences were left
out because the syllable cut did not give one syllable per character, and espeak-ng reads some characters
with the wrong reading; a pinyin lexicon, which the MFA Mandarin models already use, avoids both.

## Languages the refiner was not trained on

The first refiner is told which two phones meet at an edge by their ZIPA token, so a phone that was not in its
training data means nothing to it. A second one (`models/zipa_refiner_feat.*`, 23,489 weights, 109 KB) gets the
same two phones as articulatory features that exist in every language: vowel or consonant, height, backness and
rounding, manner, voicing, place group, sibilance. Same network, same training data, same recipe.

**English and Mandarin** (espeak-ng phones, the boundaries every system produced, within 20 ms start / end, mean error):

| | English (2,095 phones) | Mandarin (14,903 units) |
|---|---|---|
| best MFA model | 81.2 % / 83.9 %, 13.7 / 13.5 ms | 86.2 % / 85.4 %, 11.8 / 12.1 ms |
| ZIPA, no refiner | 61.6 % / 64.0 %, 20.7 / 20.0 ms | 61.2 % / 60.0 %, 20.0 / 20.8 ms |
| ZIPA + refiner, tokens | 80.7 % / 83.2 %, 13.8 / 13.1 ms | 87.5 % / 86.0 %, 12.4 / 12.4 ms |
| ZIPA + refiner, features | 81.5 % / 83.2 %, 13.1 / 12.9 ms | 88.5 % / 85.9 %, 12.0 / 12.5 ms |

Against the best MFA model the feature refiner is at -0.2 points [-1.6, +1.3] in English and +1.4 points
[+0.8, +2.0] in Mandarin. Nothing is lost by the change.

**One language held out** (same test sets; the refiner saw only the other language in training):

| | Mandarin test | English test |
|---|---|---|
| ZIPA, no refiner | 61.2 % / 60.0 % | 61.5 % / 64.0 % |
| trained on the other language, tokens | 78.4 % / 76.5 % | 58.1 % / 57.1 % |
| trained on the other language, features | 79.1 % / 77.0 % | 65.7 % / 63.9 % |
| trained on both, features | 88.5 % / 85.9 % | 81.0 % / 82.9 % |

Trained on English alone it recovers about two thirds of the gain on Mandarin. Trained on Mandarin alone it
does almost nothing for English: Mandarin syllables have no consonant clusters and few codas, so most English
edges are of a kind it never saw. Training data in one language is not enough; the mix matters.

**VoxAngeles** (Chodroff et al. 2024, CC BY-NC 4.0, used for measuring only): single words from the UCLA
Phonetics Lab Archive with audited IPA transcriptions and manually corrected phone boundaries. The expected
phones are the audited transcription. 4,218 words, 17,117 phones, 89 languages, none of them English or
Mandarin, none seen by the refiner (ZIPA itself was trained on some of them).

| | start within 20 ms | end within 20 ms | between two phones of a word, within 20 ms | mean error there |
|---|---|---|---|---|
| ZIPA, no refiner | 61.9 % | 57.1 % | 61.3 % | 31.1 ms |
| ZIPA + refiner, tokens | 70.9 % | 59.9 % | 71.5 % | 29.0 ms |
| ZIPA + refiner, features | 78.0 % | 66.3 % | 79.1 % | 23.8 ms |
| ZIPA + refiner, features, trained on English only | 76.3 % | 66.4 % | 77.2 % | 25.0 ms |
| MFA output the hand correction started from | 71.1 % | 72.6 % | 80.1 % | 16.6 ms |

The feature refiner has the larger share within 20 ms than ZIPA alone in 81 of the 89 languages, and than the
token refiner in 82. What to read with care:

- The last row is favoured. The annotators corrected that MFA output, so every
  boundary they left alone counts as exact for it.
- The first start and the last end of a word are where the recording was cut, and that is where the errors are
  large (the end column). The middle column leaves them out.
- The choice between tokens and features was made after seeing these tables. On English and Mandarin the two
  are within noise of each other; the difference that decided it is the one on VoxAngeles.

## More training languages, and a split of the other-language test

Two changes to the feature refiner, and a cleaner way to measure them.

1. **Pauses.** In training, every edge had a phone on both sides. In a real recording the first and the last
   phone of an utterance, and any phone next to a pause, have silence on one side. The refiner is now told so:
   when the neighbouring phone is more than 30 ms away, the neighbour is given as silence, in training and in use.
2. **Six more training languages.** German, French, Spanish, Russian, Korean and Czech, from the FLEURS
   development sets (CC BY 4.0). The target boundaries come from the sherpa-onnx `ForcedAligner` with the MFA
   acoustic model and dictionary of each language (MontrealCorpusTools/mfa-models, CC BY 4.0), repackaged the
   way `scripts/mfa/*/run.sh` does it (`mk_mfa_lang.py`). The expected phones are the teacher's own IPA phones,
   so none of this needs a text front end of ours (`prep_teacher.py`). At most 30,000 examples per file, 20
   epochs, same network: 23,489 weights, 109 KB (`models/zipa_refiner_multi.*`).

VoxAngeles was cut in two by language before any of this (a hash of the language code): 48 languages to
develop on and 41 kept aside. Every choice below was made on the first half. The second half was scored once,
with the version that was chosen.

**Development half** (2,218 words, 9,174 phones, 48 languages; within 20 ms):

| | start | end | between two phones of a word |
|---|---|---|---|
| ZIPA, no refiner | 62.3 % | 57.5 % | 61.5 % |
| refiner, 2 languages (the one above) | 77.8 % | 66.2 % | 79.0 % |
| refiner, 2 languages, pauses | 77.8 % | 68.0 % | 79.2 % |
| refiner, 8 languages, pauses | 79.2 % | 71.8 % | 81.0 % |
| refiner, 9 languages (with Turkish), pauses | 76.0 % | 71.2 % | 80.0 % |
| MFA output the hand correction started from | 71.2 % | 72.6 % | 80.1 % |

**Held-out half** (2,000 words, 7,943 phones, 41 languages, scored once):

| | start within 20 ms | end within 20 ms | between two phones of a word, within 20 ms | mean error there |
|---|---|---|---|---|
| ZIPA, no refiner | 61.4 % | 56.7 % | 61.1 % | 32.9 ms |
| refiner, 2 languages (the one above) | 78.2 % | 66.3 % | 79.2 % | 25.7 ms |
| refiner, 8 languages, pauses | 79.8 % | 72.3 % | 82.2 % | 22.8 ms |
| MFA output the hand correction started from | 70.9 % | 72.6 % | 80.1 % | 16.9 ms |

The 8-language refiner has the larger share within 20 ms than ZIPA alone in 40 of the 41 languages, and than
the favoured MFA row in 31 of 41.

**English and Mandarin with the same model** (espeak-ng phones, the boundaries every system produced, within
20 ms start / end, mean error):

| | English (2,095 phones) | Mandarin (14,903 units) |
|---|---|---|
| best MFA model | 81.2 % / 83.9 %, 13.7 / 13.5 ms | 86.2 % / 85.4 %, 11.8 / 12.1 ms |
| ZIPA + refiner, 2 languages | 81.5 % / 83.2 %, 13.1 / 12.9 ms | 88.5 % / 85.9 %, 12.0 / 12.5 ms |
| ZIPA + refiner, 8 languages, pauses | 81.7 % / 83.4 %, 12.8 / 12.3 ms | 88.5 % / 86.3 %, 11.5 / 12.0 ms |

Against the best MFA model: +0.0 points [-1.4, +1.5] in English, +1.7 points [+1.1, +2.2] in Mandarin. Adding
six languages cost nothing in the two it started with.

What did not help, and what is still weak:

- Turkish. Only three of the FLEURS recordings had no word outside the MFA dictionary, so the training
  material was cut into stretches the teacher knew (`split_teacher.py`). Its labels agree least with ZIPA and
  the run that included them scored lower on the development half, so it was left out. Hausa, Vietnamese,
  Swedish, Swahili and Portuguese could not be used: the aligner cannot load those MFA models.
- A network twice as wide, and training without the cap of 30,000 examples per file, changed nothing beyond
  the run-to-run difference of about one point.
- The very last edge of a word spoken on its own. On the held-out half it is within 20 ms 43 % of the time,
  with or without the refiner. The older refiner made that edge worse; this one no longer does, and that is
  the whole of the fix so far. The first edge of a word is at 73 %, from 62 %.
- The test is still single words. There are no hand-labelled sentences in these languages here.

## Sentences in German, and example files (2026-12-09)

The maintainer of sherpa-onnx asked for sentence-level results in Chinese, English and German, and for TextGrid
examples. The English and Mandarin tests above are already whole sentences. German is new here.

**Pauses.** The segmentation takes a pause from two signs: energy (35 dB under the loud level of the
recording), and the model, a stretch where no frame within 80 ms gives the phones more than 1 % of the
probability (`act` in `zalign.segment`; `ALIGN_ACT=off` leaves energy alone). In a noisy room a pause is not
quiet enough for energy to find it, which matters on long recordings such as FLEURS. The setting was chosen on
FLEURS training recordings in German and Spanish, on the development halves of TIMIT and Databaker and on the
development half of VoxAngeles. A looser one (5 % of the probability) cut the fading end of Mandarin syllables
on the development half and was not used.

**A check that needs no reference** (`quiet_in_words.py`): seconds of quiet audio inside word intervals, per
hour of audio. Quiet is a run of 200 ms or more under the recording's own threshold between its noise and its
speech (Otsu's method on frame energy). German, 96 FLEURS test sentences:

| system | quiet audio inside words, seconds per hour | recordings with more than 0.5 s |
|---|---|---|
| MFA model (german_mfa v3.0.0) | 173 | 22 of 96 |
| ZIPA + refiner | 96 | 16 of 96 |

**English and Mandarin, same settings** (test halves, hand labels, same recordings as above):

| | English (TIMIT sample) | Mandarin (Databaker) |
|---|---|---|
| Best MFA model, phones | 80.6 % / 83.8 %, 15.4 / 14.9 ms | 86.2 % / 85.4 %, 11.8 / 12.1 ms |
| ZIPA + refiner, phones | 80.9 % / 83.2 %, 12.9 / 12.1 ms | 88.8 % / 86.4 %, 11.1 / 11.9 ms |
| Best MFA model, word starts / ends | 64.6 % / 66.4 %, 20.3 / 23.0 ms | |
| ZIPA + refiner, word starts / ends | 66.8 % / 65.1 %, 19.7 / 21.3 ms | |

Share within 20 ms and mean error, start / end. English phones: 2,280 on 80 sentences (more than
above, because only one MFA model is in the comparison here and the count is of the boundaries every system
produced; that is also why its own numbers differ a little); English words: 605 on 71 sentences with
TIMIT's hand-made word times. Against the MFA model: -0.1 points [-1.8, +1.7] in English, +1.8 points
[+1.2, +2.4] in Mandarin. These are within a point of the table further up, which was made without the model's pause sign and
without the short-phone rule below.

**German sentences** (`eval_agree.py`). No openly licensed German corpus with hand-made phone boundaries was
found (the Kiel Corpus and PhonDat are licensed through their archives). What can be measured is the distance
from the MFA model, packaged for sherpa-onnx the way its `scripts/mfa` does. That model is also the refiner's
teacher for German, on other sentences (FLEURS train); these are 400 FLEURS test sentences. The MFA dictionary
lacks a word in 304 of them, which leaves 96 (20 minutes); ZIPA aligned all 400. The expected phones are the
library's German front-end.

| | boundaries | ZIPA, CTC only | ZIPA + refiner |
|---|---|---|---|
| phone boundaries inside a word | 14,430 | 63.8 %, median 15.0 ms | 84.5 %, median 5.6 ms |
| word starts | 2,025 | 46.9 %, median 25.0 ms | 74.3 %, median 7.7 ms |
| word ends | 2,025 | 46.2 %, median 25.0 ms | 70.9 %, median 8.7 ms |

Share within 20 ms of the MFA model's boundary, and the median distance. This is agreement, not accuracy: where
the two differ by a lot, the table above says the MFA model is the one with a pause inside a word more often.

**Example files** (`results/align_examples/`, made by `align_textgrid.py`): a TextGrid from ZIPA with the
refiner and one from the MFA model for the English and Chinese examples of the sherpa-onnx documentation
(`en.wav`, `zh.wav` of its model packages) and for the shortest German test sentence the MFA dictionary covers
(`de.wav`, FLEURS, CC BY 4.0). German word times are within 0.02 s of the MFA model's, English within 0.08 s.

**Short phones.** The refiner places every edge on its own, and two edges that cross would leave a phone with
no length. A phone the refiner leaves shorter than 10 ms keeps the edges of the first pass (`KEEP` in
`refine.py`). On the development sets that is level or slightly better everywhere; 15 ms and more cost
accuracy, because some real phones are that short. A cap on how far the refiner may move an edge was also
tried and made the development sets worse.

## The refiner on Kaldi filterbank features (2026-12-12)

The refiner above reads a log-mel spectrogram computed by `feats.py` itself. sherpa-onnx computes its
features with kaldi-native-fbank, so a refiner that is to run inside it should read those.
`models/zipa_refiner_knf.*` is that version: the same network, training recordings, targets and settings
as `zipa_refiner_multi`, with the 32 log-mel bins taken from kaldi-native-fbank (16 kHz, 25 ms frames every
5 ms, povey window, pre-emphasis 0.97, `snip_edges` off, no dither, 60 to 7,600 Hz, mean removed per
recording). `ALIGN_FEAT=knf` selects these features in `feats.py`.

**What was tried, on the development sets only.** The default filterbank range (20 Hz to 400 Hz under
Nyquist), no pre-emphasis, a Hanning window, 40 samples of padding in front, twice the epochs, twice the
examples per file, examples made with the pause rule on, and the 60 to 7,600 Hz range. The score is the
mean of the 15 development figures below (within 20 ms, %).

| setup | runs | mean score | range over runs |
|---|---|---|---|
| `zipa_refiner_multi` (own features) | 1 | 81.1 | |
| Kaldi features, default range | 3 | 80.7 | 80.4 to 81.0 |
| Kaldi features, 60 to 7,600 Hz | 4 | 81.2 | 80.4 to 81.9 |
| the four 60 to 7,600 Hz runs averaged into one model | | 81.6 | |

Runs that differ only in the random seed differ by up to 1.5 points, mostly in the English word edges (a
few hundred words). So no single run was picked. `zipa_refiner_knf` is the mean of the log-probabilities of
all four 60 to 7,600 Hz runs, in one file (`refine.py` loads a list of networks as one; the ONNX file holds
all four, 403 kB, 93,956 parameters).

**Development sets, within 20 ms (%), `zipa_refiner_multi` → `zipa_refiner_knf`.**

| set | figure | multi | knf |
|---|---|---|---|
| English (TIMIT sample, dev half) | phone starts / ends | 82.9 / 83.5 | 83.3 / 83.7 |
| | word starts / ends | 72.2 / 70.9 | 72.2 / 69.0 |
| Mandarin (BZNSYP, dev half) | phone starts / ends | 86.9 / 85.3 | 87.8 / 86.1 |
| German (FLEURS dev, against MFA) | inside words / word starts / word ends | 87.7 / 77.8 / 74.7 | 87.6 / 79.9 / 76.5 |
| French | inside words / word starts / word ends | 92.8 / 84.5 / 77.7 | 93.4 / 86.9 / 81.3 |
| Spanish | inside words / word starts / word ends | 91.4 / 84.9 / 81.0 | 91.5 / 87.0 / 83.2 |

**Test sets, scored once with this model** (expected phones from espeak-ng; English 2,280 phones on 80
recordings and 605 words, Mandarin 14,903 phones on 473 recordings, German 96 FLEURS test sentences against
the MFA model).

| set | figure | multi | knf |
|---|---|---|---|
| English | phone starts / ends within 20 ms | 80.9 / 83.2 % | 80.8 / 83.6 % |
| | word starts / ends within 20 ms | 66.8 / 65.1 % | 65.5 / 65.3 % |
| | against english-mfa v3.0.0, within 20 ms | level | −0.0 points [−1.7, +1.9]; mean error −2.7 ms [−7.9, +0.1] |
| Mandarin | phone starts / ends within 20 ms | 88.8 / 86.4 % | 89.6 / 87.5 % |
| | against the MFA model, within 20 ms | +1.7 points | +2.8 points [+2.2, +3.4] |
| German | inside words / word starts / word ends within 20 ms | 84.5 / 74.3 / 70.9 % | 85.1 / 75.6 / 72.1 % |
| | quiet audio inside words, seconds per hour (MFA model: 173) | 97 | 97 |

Seven of the nine accuracy figures are higher, English phone starts are level (−0.1) and English word
starts are 1.3 points lower on 605 words, which is inside what one training seed moves on the development
half. The Mandarin gain (about one point on 14,903 phones) is the clearest. The test sets had been scored
once before with a Kaldi-feature model (the default range, a single run: English phones 80.4 / 83.8,
Mandarin 89.0 / 86.8, German 84.6 / 75.2 / 71.8); that run was not used to choose anything.

Not redone with this model: the tests on languages outside the eight (VoxAngeles, above) and the TextGrid
example files, which are from `zipa_refiner_multi`. Averaging four networks makes the refiner step about
three times slower (4.6 s against 1.5 s for the 250 s English test half, next to the ZIPA pass).

## What to keep in mind

- The English test is small: 79 sentences, 2,101 phones. The open-data refiner and english-mfa v3.0.0 are
  not distinguishable on it.
- The Mandarin hand-tuned row is the same speaker in training and test. It shows what hand labels of one
  voice buy for that voice, nothing more. On 240 AISHELL-3 recordings of other speakers its boundaries agree
  with the MFA model less often than the open-data refiner's do (77.5 % against 92.1 % within 20 ms); there
  are no hand labels there to say which is right.
- The refiner is trained on eight languages, with another aligner's output as the target, not hand labels. On
  languages outside those eight it has been measured on single words only (VoxAngeles, above), not on sentences.
- Hand labels are what moves the numbers. Full TIMIT or Buckeye, under a licence that allows it, is the
  obvious next step for English.

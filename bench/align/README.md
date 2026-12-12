# Phone boundaries from ZIPA

Research code behind `results/align_boundaries.md`: how well ZIPA's output places phone boundaries, compared
with the forced aligner in sherpa-onnx (MFA GMM models), on hand-labelled English and Mandarin.

Order of a run (paths are relative to a working folder that holds `dl/`, `fa/`, `cache/`, `out/`, `train/`, `models/`):

1. `mk_timit.py`, `mk_bznsyp.py`, `mk_libri.py`: manifests. Test data: the TIMIT sample that ships with NLTK
   (CC BY-NC-SA) and every tenth sentence of Databaker BZNSYP (non-commercial). Training data: LibriSpeech
   dev-clean and dev-other (CC BY 4.0), AISHELL-3 (Apache 2.0).
2. `run_mfa.py`: sherpa-onnx `ForcedAligner` with a model of its `fa-models` release.
3. `prep.py`: ZIPA log-posteriors and the expected phones of each recording.
4. `mk_train.py`, `train.py`: examples and training of the boundary refiner (`refiner.py`, 26,785 weights).
5. `final_eval.py`: the tables. `espeak_targets.py`: the same test with the expected phones from espeak-ng.
   `export_and_checks.py`: ONNX export, timing.

`zalign.py` is the segmentation, `feats.py` the refiner's inputs, `labels.py` the label mapping used for scoring.
`mk_voxangeles.py`, `vox_eval.py`: the test on 89 other languages (VoxAngeles, CC BY-NC 4.0, not included).
`mk_mfa_lang.py`, `mk_fleurs.py`, `prep_teacher.py`, `split_teacher.py`: training data in further languages, with
the sherpa-onnx aligner and an MFA model of the language as the teacher. `vox_diag.py`: errors by position in the word.
`models/zipa_refiner_multi.*` is the current refiner (articulatory features, pauses marked, eight languages:
`COND=feat GAP=0.03 CAP=30000`); `models/zipa_refiner_feat.*` is the same network trained on English and Mandarin only;
`models/zipa_refiner_open.*` is the first one (phones as tokens). All three were trained on open data only. The variant that was also tuned on the
hand-labelled development halves is not included, because that data is non-commercial; `train.py` rebuilds it.
`models/zipa_refiner_knf.*` is the same refiner on the filterbank of kaldi-native-fbank, as sherpa-onnx computes it
(`ALIGN_FEAT=knf`; four training runs averaged in one file; `SEED` in `train.py` sets the run). Numbers: results/align_boundaries.md.
`mk_fleurs_split.py`, `eval_agree.py`, `quiet_in_words.py`: sentences without hand labels (German): distance from the
MFA model and quiet audio inside words. `align_textgrid.py`: one recording and its text to a TextGrid.

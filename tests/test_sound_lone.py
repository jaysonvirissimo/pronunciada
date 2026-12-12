"""The sound model for a one-word prompt (pronunciada/sound_lone.py)."""
import json
from pathlib import Path

import numpy as np
import pytest

from pronunciada import sound_lone as SL

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "site" / "samples"


def _have_model() -> bool:
    from pronunciada.acoustic import model_cached

    return model_cached(precision="q4")


def test_file_matches_the_code():
    P = SL._load()                                                          # noqa: SLF001
    assert P is not None
    assert tuple(P["features"]) == SL.FEATURES
    n = len(SL.FEATURES)
    assert P["mu"].shape == P["sd"].shape == P["len"]["w"].shape == P["str"]["w"].shape == (n,)
    assert set(P["langs"]) == set(SL.LANGS)


def test_features_and_logits():
    P = SL._load()                                                          # noqa: SLF001
    W = {"word_frames": np.array([12.0]), "wl_mean": np.array([1.0])}       # the other word statistics are missing
    X = SL.features(P["features"], W, [2.0, -1.0, 3.0], [1.0, 0.5, 4.0], [1.8, 0.6, 2.0], 1.5, 2.5, 7.0)
    assert X.shape == (3, len(SL.FEATURES))
    col = {k: X[:, i] for i, k in enumerate(SL.FEATURES)}
    assert list(col["first"]) == [1, 0, 0] and list(col["last"]) == [0, 0, 1]
    assert list(col["s_zs"]) == [1.0, -1.0, 3.0]                            # strict is capped at lenient
    assert list(col["prev_zl"]) == [2.0, 2.0, -1.0] and list(col["next_zl"]) == [-1.0, 3.0, 3.0]
    assert col["w_zs"][0] == 1.5 and col["frames_per_phone"][0] == 4.0
    zl, zs = SL.logits(P, X)
    assert zl.shape == zs.shape == (3,) and np.all(np.isfinite(zl)) and np.all(zs <= zl)
    assert zl[1] < zl[0] and zl[1] < zl[2]                                  # the weak sound stays the weakest


def test_switch(monkeypatch):
    assert SL.params("en") is not None and SL.params("zh") is None
    monkeypatch.setenv("PRONUNCIADA_SOUND_LONE", "0")
    assert SL.params("en") is None


@pytest.mark.skipif(not SAMPLES.is_dir() or not _have_model(), reason="needs the sample clips and the cached 52 MB model")
def test_only_the_sounds_of_a_one_word_prompt_change():
    from pronunciada import Scorer
    from pronunciada.audio import load_audio

    meta = json.loads((SAMPLES / "en-learner-1.json").read_text(encoding="utf-8"))["meta"]
    sc = Scorer("en", threads=1)
    wav = load_audio(str(SAMPLES / "en-learner-1.mp3"))
    lone = sc.sound_lone
    assert lone is not None
    try:
        sent_new = sc.score(wav, meta["text"])
        w = max(sent_new.words, key=lambda x: len(x.phones))
        clip = wav[max(0, int((w.start - 0.05) * 16000)): int((w.end + 0.05) * 16000)]
        clip = np.concatenate([np.zeros(4000, np.float32), clip, np.zeros(4000, np.float32)])
        one_new = sc.score(clip, w.text)
        sc.sound_lone = None
        sent_old = sc.score(wav, meta["text"])
        one_old = sc.score(clip, w.text)
    finally:
        sc.sound_lone = lone
    assert [p.prob for x in sent_new.words for p in x.phones] == [p.prob for x in sent_old.words for p in x.phones]
    assert one_new.prob == one_old.prob and one_new.words[0].prob == one_old.words[0].prob
    assert one_new.words[0].score == one_old.words[0].score
    new, old = [p.prob for p in one_new.words[0].phones], [p.prob for p in one_old.words[0].phones]
    assert new != old and all(0.0 < v < 1.0 for v in new)
    assert [p.score for p in one_new.words[0].phones] == [p.score for p in one_old.words[0].phones]

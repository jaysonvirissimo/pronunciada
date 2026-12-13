"""Scoring while the speaker is still talking (pronunciada/live.py)."""
import json
from pathlib import Path

import numpy as np
import pytest

from pronunciada import live as L

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "site" / "samples"


def _have_model() -> bool:
    from pronunciada.acoustic import model_cached

    return model_cached(precision="q4")


def _table(frames, V=6):
    """An emission table (tokens, blank, any speech) from a list of token ids, None = silence."""
    tab = np.full((len(frames), V + 2), -12.0)
    for t, k in enumerate(frames):
        if k is None:
            tab[t, V], tab[t, V + 1] = -0.01, -8.0
        else:
            tab[t, k], tab[t, V], tab[t, V + 1] = -0.05, -6.0, -0.01
    return tab


def test_track_follows_the_text_and_stops_where_the_audio_stops():
    tab = _table([None, 1, None, 2, None, None, 3, None])
    first, last, peak = L.track(tab, [1, 2, 3, 4, 5])
    assert first == {0: 1, 1: 3, 2: 6} and last == {0: 1, 1: 3, 2: 6}        # sounds 4 and 5 are not reached
    assert all(v > -1 for v in peak.values())


def test_track_steps_past_a_sound_said_another_way():
    tab = _table([None, 1, None, 5, None, 3, None])                          # the second sound is another one
    first, _, peak = L.track(tab, [1, 2, 3])
    assert set(first) == {0, 1, 2} and first[1] == 3
    assert peak[1] < L.CLEAR < peak[0]


def test_track_on_silence_reaches_nothing():
    first, _, _ = L.track(_table([None] * 20), [1, 2, 3])
    assert first == {}


pytestmark_model = pytest.mark.skipif(not SAMPLES.is_dir() or not _have_model(),
                                      reason="needs the sample clips and the cached 52 MB model")


@pytest.fixture(scope="module")
def clip():
    from pronunciada import Scorer
    from pronunciada.audio import load_audio

    meta = json.loads((SAMPLES / "en-learner-1.json").read_text(encoding="utf-8"))["meta"]
    return Scorer("en", threads=1), load_audio(str(SAMPLES / "en-learner-1.mp3")), meta["text"]


def _run(sc, wav, text, chunk=1600, **kw):
    live = sc.live(text, **kw)
    seen = []
    for a in range(0, len(wav), chunk):
        seen.append([w.correct for w in live.feed(wav[a: a + chunk]).words])
    return live, seen


@pytestmark_model
def test_marks_are_kept_and_the_end_is_the_normal_result(clip):
    sc, wav, text = clip
    live, seen = _run(sc, wav, text)
    assert not any(seen[0])
    for a, b in zip(seen, seen[1:]):
        assert all(y or not x for x, y in zip(a, b))                         # a mark is never taken back
    assert sum(seen[-1]) >= 3                                                # words were marked before the end
    res = live.finish()
    ref = sc.score(wav, text)
    assert [w.prob for w in res.words] == [w.prob for w in ref.words] and res.prob == ref.prob
    assert [w.correct for w in live.result.words] == [w.prob >= 0.5 for w in res.words]
    for early, w in zip(seen[-1], res.words):
        if early:
            assert w.prob >= 0.5


@pytestmark_model
def test_chunk_size_and_integer_samples_do_not_matter(clip):
    sc, wav, text = clip
    a, sa = _run(sc, wav, text, chunk=1600, budget=0)
    b, sb = _run(sc, (wav * 32767).astype(np.int16), text, chunk=800, budget=0)
    assert sa[-1] == sb[-1]
    assert a.finish().prob == pytest.approx(b.finish().prob, abs=0.02)


@pytestmark_model
def test_scoring_a_clip_live_leaves_its_normal_score_alone(clip):
    sc, wav, text = clip
    before = sc.score(wav, text)
    _run(sc, wav, text)
    after = sc.score(wav, text)
    assert [p.prob for w in before.words for p in w.phones] == [p.prob for w in after.words for p in w.phones]


@pytestmark_model
def test_another_text_marks_next_to_nothing(clip):
    sc, wav, _ = clip
    _, seen = _run(sc, wav, "Seventeen purple monkeys quietly organized the international conference")
    assert sum(seen[-1]) <= 1


@pytestmark_model
def test_silence_and_bad_input(clip):
    sc, wav, text = clip
    live, seen = _run(sc, np.zeros(32000, np.float32), text)
    assert not any(seen[-1])
    with pytest.raises(ValueError):
        sc.live(text).feed(np.zeros((10, 2), np.float32))
    assert sc.live(text).feed(np.zeros(0, np.float32)).duration == 0.0
    d = live.result.to_dict()
    assert set(d) == {"duration", "words"} and set(d["words"][0]) == {"text", "correct"} and json.dumps(d)

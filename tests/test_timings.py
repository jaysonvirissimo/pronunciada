"""pronunciada.timings: word and sound times of a recording, and a playback range for each word.

The tests of clip_ranges need nothing. The others run on the sample clips of site/samples and are
skipped without them or without the 52 MB model in the cache (PRONUNCIADA_REQUIRE_MODEL=1 runs them)."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from pronunciada.timing import clip_ranges

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "site" / "samples"
NAMES = sorted(p.stem for p in SAMPLES.glob("*.json"))
_SCORERS: dict = {}


def _have_model() -> bool:
    if os.environ.get("PRONUNCIADA_REQUIRE_MODEL") == "1":
        return True
    from pronunciada.acoustic import model_cached

    return model_cached(precision="q4")


needs_model = pytest.mark.skipif(not SAMPLES.is_dir() or not _have_model(),
                                 reason="needs the sample clips and the cached 52 MB model")


def _scorer(lang):
    from pronunciada import Scorer

    if lang not in _SCORERS:
        _SCORERS[lang] = Scorer(lang, threads=1)
    return _SCORERS[lang]


def _sample(name):
    meta = json.loads((SAMPLES / f"{name}.json").read_text(encoding="utf-8"))["meta"]
    return meta["lang"], meta["text"], str(SAMPLES / f"{name}.mp3")


# ----------------------------------------------------------------------------- playback ranges

def test_clip_is_the_word_plus_padding_and_stays_in_the_recording():
    words = [(0.02, 0.50), (0.50, 0.90), (0.90, 1.40)]
    c = clip_ranges(words, 1.42, padding=0.05, short_word=0.0)
    assert c[0] == (0.0, pytest.approx(0.55), 0, 0)            # cannot start before the recording
    assert c[1] == (pytest.approx(0.45), pytest.approx(0.95), 1, 1)
    assert c[2] == (pytest.approx(0.85), 1.42, 2, 2)           # cannot run past its end


def test_clip_does_not_cross_a_pause_into_the_next_word():
    words = [(0.10, 0.50), (0.52, 0.90)]                       # 20 ms of pause between them
    c = clip_ranges(words, 1.0, padding=0.05, short_word=0.0, max_cross=0.0)
    assert c[0][1] == pytest.approx(0.52)
    assert c[1][0] == pytest.approx(0.50)


def test_a_short_word_is_played_with_a_neighbor():
    words = [(0.10, 0.50), (0.50, 0.56), (0.56, 1.00)]         # the middle word is 60 ms long
    c = clip_ranges(words, 1.2, padding=0.0, short_word=0.12)
    assert c[1][2:] == (1, 2) and c[1][:2] == (pytest.approx(0.50), pytest.approx(1.00))
    assert c[0][2:] == (0, 0) and c[2][2:] == (2, 2)
    last = clip_ranges([(0.10, 0.50), (0.50, 0.56)], 1.0, padding=0.0, short_word=0.12)
    assert last[1][2:] == (0, 1)                               # no next word: joined with the one before
    alone = clip_ranges([(0.10, 0.16)], 1.0, padding=0.0, short_word=0.12)
    assert alone[0][2:] == (0, 0)                              # nothing to join with
    off = clip_ranges(words, 1.2, padding=0.0, short_word=0.0)
    assert off[1][2:] == (1, 1)


def test_a_word_that_was_not_found_has_no_clip_and_is_not_joined():
    words = [(0.10, 0.50), None, (0.80, 0.86)]
    c = clip_ranges(words, 1.0, padding=0.02, short_word=0.12)
    assert c[1] is None
    assert c[2][2:] == (2, 2)                                  # a pause before it: not joined across the gap
    assert c[0][2:] == (0, 0)


# ----------------------------------------------------------------------------- on recordings

@needs_model
@pytest.mark.parametrize("name", NAMES)
def test_times_are_ordered_and_match_score_word_for_word(name):
    lang, text, path = _sample(name)
    sc = _scorer(lang)
    res = sc.timings(path, text)
    scored = sc.score(path, text)
    assert [w.text for w in res.words] == [w.text for w in scored.words]
    assert [len(w.sounds) for w in res.words] == [len(w.phones) for w in scored.words]
    assert res.fits is True and 0.0 <= res.found <= 1.0
    last = 0.0
    for i, w in enumerate(res.words):
        if not w.found:
            assert w.start is None and w.end is None and w.clip_start is None
            continue
        assert 0.0 <= w.start < w.end <= res.duration
        assert w.start >= last - 1e-6
        last = w.end
        assert 0.0 <= w.clip_start <= w.start and w.end <= w.clip_end <= res.duration
        a, b = w.clip_words
        assert a <= i <= b
        t = w.start
        for s in w.sounds:
            if s.start is not None:
                assert t - 1e-6 <= s.start <= s.end <= w.end + 1e-6
                t = s.end
    json.dumps(res.to_dict())


@needs_model
def test_timings_do_not_change_a_score():
    lang, text, path = _sample("en-clean")
    sc = _scorer(lang)
    before = sc.score(path, text)
    sc.timings(path, text)
    after = sc.score(path, text)
    assert before.prob == after.prob
    assert [w.prob for w in before.words] == [w.prob for w in after.words]


@needs_model
def test_the_wrong_text_does_not_fit():
    lang, _, path = _sample("en-clean")
    sc = _scorer(lang)
    res = sc.timings(path, "Seventeen purple elephants quietly negotiated a mortgage in Luxembourg yesterday")
    assert res.fits is False
    silent = sc.timings(np.zeros(32000, np.float32), "hello there")
    assert silent.fits is False and not any(w.found for w in silent.words)
    assert all(w.clip_start is None for w in silent.words)


@needs_model
def test_a_word_that_was_not_said_has_no_time():
    lang, text, path = _sample("en-learner-1")
    sc = _scorer(lang)
    words = text.split()
    extra = " ".join(words[:2] + ["sunny"] + words[2:])
    res = sc.timings(path, extra)
    assert res.words[2].text.lower() == "sunny"
    assert res.words[2].found is False and res.words[2].start is None
    assert res.fits is True
    plain = sc.timings(path, text)
    rest = [w for i, w in enumerate(res.words) if i != 2]
    for a, b in zip(rest, plain.words):                        # the other words keep their times
        if a.found and b.found:
            assert abs(a.start - b.start) < 0.06 and abs(a.end - b.end) < 0.06
    unchecked = sc.timings(path, extra, check=False)
    assert unchecked.fits is None and unchecked.words[2].found is True


@needs_model
def test_padding_and_short_word_arguments():
    lang, text, path = _sample("en-clean")
    sc = _scorer(lang)
    tight = sc.timings(path, text, padding=0.0, short_word=0.0)
    wide = sc.timings(path, text, padding=0.2, short_word=0.0)
    for a, b in zip(tight.words, wide.words):
        assert (a.start, a.end) == (b.start, b.end)
        assert a.clip_words == b.clip_words and a.clip_words[0] == a.clip_words[1]
        assert b.clip_start <= a.clip_start and a.clip_end <= b.clip_end
    assert tight.words[0].clip_start == tight.words[0].start


@needs_model
def test_one_call_function_and_bytes_input():
    import pronunciada

    lang, text, path = _sample("en-clean")
    res = pronunciada.timings(Path(path).read_bytes(), text, lang, threads=1)
    assert isinstance(res, pronunciada.TimingResult)
    assert res.words and all(isinstance(w, pronunciada.WordTiming) for w in res.words)


def test_timing_module_imports_without_torch():
    import subprocess
    import sys

    code = "import sys, pronunciada, pronunciada.timing; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT,
                         env={"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin"})
    assert out.stdout.strip() == "False", out.stderr


def test_a_sound_is_described_by_how_it_is_made():
    from pronunciada import transitions as X

    pause, p, b = X.describe(None), X.describe("p"), X.describe("b")
    assert pause[-1] == 1 and p[-1] == 0 and not np.array_equal(p, b)
    assert np.array_equal(X.describe("ɡ"), X.describe("g"))               # two spellings of one sound
    assert X.describe("tʃ")[-3] == 1 and X.describe("t")[-3] == 0         # two parts, one part
    assert X.describe("☃")[-2] == 1                                       # unknown symbol


def test_decoding_finds_the_planted_changes():
    from pronunciada import transitions as X

    T, word = 200, [0, 0, 1]                                              # a b | pause | c
    pp, ps, sp = (np.full((k, T), -8.0, np.float32) for k in (3, 4, 3))
    sp[0, 40] = pp[1, 80] = ps[2, 120] = sp[2, 150] = ps[3, 180] = 8.0
    on, en = X._decode(pp, ps, sp, np.zeros(T, np.float32), word)
    assert np.allclose(on, [0.2, 0.4, 0.75], atol=0.006) and np.allclose(en, [0.4, 0.6, 0.9], atol=0.006)
    assert X._decode(pp[:, :8], ps[:, :8], sp[:, :8], np.zeros(8, np.float32), word) is None


@needs_model
def test_a_long_recording_done_in_pieces_gives_the_same_times(monkeypatch):
    from pronunciada import transitions as X
    from pronunciada.audio import load_audio

    lang, text, path = _sample("en-clean")
    sc, wav = _scorer(lang), load_audio(path)
    n = int(np.ceil(25 * 16000 / len(wav)))
    long, words = np.concatenate([wav] * n), " ".join([text.rstrip(".")] * n)
    a = sc.timings(long, words, check=False)
    monkeypatch.setattr(X, "WHOLE", 1e9)
    b = sc.timings(long, words, check=False)
    d = [abs(x.start - y.start) for x, y in zip(a.words, b.words) if x.found and y.found]
    assert len(d) == len(a.words) and np.percentile(d, 95) < 0.02


@needs_model
def test_times_without_the_inner_layers():
    """A model file that does not give its inner layers still gives times, from the first two steps."""
    from pronunciada import timing
    from pronunciada.audio import load_audio

    lang, text, path = _sample("en-clean")
    sc, wav = _scorer(lang), load_audio(path)
    ref = sc.g2p(text)
    old = timing.align(sc.am.posteriors(wav), ref, wav)
    lp, layers = sc.am.posteriors_and_layers(wav, ["enc0", "enc1", "enc5"])
    assert np.array_equal(lp, sc.am.posteriors(wav))
    new = timing.align(lp, ref, wav, layers=layers)
    assert [x is None for x in old] == [x is None for x in new] and old != new

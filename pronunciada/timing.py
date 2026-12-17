"""Word and sound times of a recording of a known text, and a playback range for each word.

    res = pronunciada.timings("clip.wav", "The quick brown fox", "en")
    for w in res.words:
        print(w.text, w.start, w.end, w.clip_start, w.clip_end)

This is a separate path from scoring and changes no score. The per-sound spans of `score()` are the
one or two frames where the speech model's output peaks; they are right for scoring and are not the
extent of a sound. Here every frame is given to a sound:

1. Segmentation (`segment`). One pass of the speech model, without the language adapter. The blank
   probability is removed from every 20 ms frame and the rest renormalized; a left-to-right Viterbi
   over the expected sounds gives every frame to a sound, with an optional pause at the ends and
   between words (from the frame energy and from the model's own output).
2. Refinement (`refine`). A small network (data/timing/refiner_knf.onnx, trained on open data only)
   reads 325 ms around every sound edge: 32 mel bands every 5 ms from kaldi-native-fbank and the
   model's probabilities of the sound on each side, and places the edge on a 5 ms grid or finer.
3. Second opinion (`transitions.py`). A network that reads the whole recording places the same edges
   in its own way. The reported edge is the average of the two, which is better than either.
4. Playback ranges (`clip_ranges`). Each word's range is its time plus padding; a short word is
   played together with a neighboring word.

The numbers behind the constants are in results/timings.md. Only NumPy, ONNX Runtime and
kaldi-native-fbank are used.
"""
from __future__ import annotations

import threading
import time

import numpy as np

from .types import SoundTiming, TimingResult, WordTiming

SAMPLE_RATE = 16000
FRAME = 0.02              # step of the speech model's output
CENTRE = 0.035            # time of the center of output frame 0
STEP = 0.005              # grid of the refiner
HALF = 32                 # the refiner reads 2 * HALF + 1 steps around an edge
NMEL = 32
SIL_THR, SIL_W = -35.0, 4.0        # pause from energy: dB below the recording's loud level, and the slope
ACT = (0.08, -2.0, 0.3)            # pause from the model: seconds around a frame, log10 threshold, slope
GAP = 0.03                # sounds further apart than this have a pause between them (the refiner was trained so)
JOIN = 0.02               # after refinement, neighbors closer than this share one edge
KEEP = 0.01               # a sound the refiner leaves shorter than this keeps its first-pass edges
MIN_SOUND = 0.005

# Playback ranges. Chosen on the development halves of the hand-labelled sets (results/timings.md).
PADDING = 0.03            # seconds added on each side of a word
MAX_CROSS = 0.0           # with a pause next to the word, how far the range may reach past the pause
SHORT_WORD = 0.12         # a word shorter than this is played with a neighboring word
MAX_GROUP = 3             # at most this many words in one range
MIN_FOUND = 0.5           # below this share of words found, the recording does not fit the text

_SESSION = None
_LOCK = threading.Lock()


def _session():
    global _SESSION
    with _LOCK:
        if _SESSION is None:
            from importlib import resources

            import onnxruntime as ort

            so = ort.SessionOptions()
            so.intra_op_num_threads = 1
            so.inter_op_num_threads = 1
            so.log_severity_level = 3
            data = resources.files("pronunciada").joinpath("data/timing/refiner_knf.onnx").read_bytes()
            _SESSION = ort.InferenceSession(data, so, providers=["CPUExecutionProvider"])
    return _SESSION


# ----------------------------------------------------------------------------- targets

def flat_target(ref):
    """Reference -> (tokens [(token id, sound index)], sounds [(ipa, word index)])."""
    from .text.ipa import token_ids

    tid = token_ids()
    toks, sounds = [], []
    for pi, p in enumerate(ref.phones):
        sounds.append((p.ipa, p.word))
        for ch in p.ipa:
            if ch in tid:
                toks.append((tid[ch], pi))
    return toks, sounds


# ----------------------------------------------------------------------------- segmentation

def _energy_db(wav: np.ndarray, n: int, win: float = 0.025) -> np.ndarray:
    k = int(win * SAMPLE_RATE)
    c = (CENTRE + FRAME * np.arange(n)) * SAMPLE_RATE
    cs = np.concatenate([[0.0], np.cumsum(wav.astype(np.float64) ** 2)])
    a = np.clip((c - k / 2).astype(int), 0, len(wav))
    b = np.clip((c + k / 2).astype(int), 0, len(wav))
    e = (cs[b] - cs[a]) / np.maximum(b - a, 1)
    return 10 * np.log10(e + 1e-10)


def segment(lp: np.ndarray, toks, sounds, wav: np.ndarray, skip_words=()):
    """First-pass times: [(start, end) or None] per sound. lp: [T, V] log-posteriors of the speech
    model (no adapter); toks, sounds: flat_target(); skip_words: word indices left out of the path
    (words that were not said). None: the sound has no token, its word was left out, or the
    recording has fewer frames than the text has sounds."""
    skip = set(skip_words)
    keep = [i for i, (_, pi) in enumerate(toks) if sounds[pi][1] not in skip]
    out: list = [None] * len(sounds)
    L = np.asarray(lp, dtype=np.float32)
    n = len(L)
    K = len(keep)
    if n == 0 or K == 0:
        return out
    pb = np.minimum(np.exp(L[:, :1]), 1 - 1e-6)
    nb = L - np.log1p(-pb)                                      # renormalized without blank
    e = _energy_db(wav, n)
    e = e - np.percentile(e, 95)
    x = (e - SIL_THR) / SIL_W
    k = max(1, int(round(ACT[0] / FRAME)))
    m = 1 - np.minimum(np.exp(L[:, 0]), 1 - 1e-6)
    pad = np.pad(m, k, mode="edge")
    v = np.max(np.lib.stride_tricks.sliding_window_view(pad, 2 * k + 1), 1)
    x = np.minimum(x, (np.log10(v + 1e-9) - ACT[1]) / ACT[2])
    sp = -np.log1p(np.exp(-x))                                  # log P(speech), log P(pause)
    si = -np.log1p(np.exp(x))
    ids = np.array([toks[i][0] for i in keep])
    word = [sounds[toks[i][1]][1] for i in keep]
    E = np.maximum(nb[:, ids], -12.0) + sp[:, None]
    wend = [i == K - 1 or word[i] != word[i + 1] for i in range(K)]
    S = 2 * K + 1                                               # even: optional pause, odd: token
    em = np.full((n, S), -1e9, np.float32)
    em[:, 1::2] = E
    em[:, 0] = si
    for i in range(K):
        if wend[i]:
            em[:, 2 * i + 2] = si
    NEG = -1e18
    d = np.full(S, NEG)
    d[0] = em[0, 0]
    d[1] = em[0, 1]
    bp = np.zeros((n, S), np.int8)
    cols = np.arange(S)
    for g in range(1, n):
        p1 = np.concatenate([[NEG], d[:-1]])
        p2 = np.concatenate([[NEG, NEG], d[:-2]])
        p2[0::2] = NEG                                          # only a pause may be skipped
        cand = np.stack([d, p1, p2])
        b = cand.argmax(0)
        d = cand[b, cols] + em[g]
        bp[g] = b
    if max(d[S - 1], d[S - 2]) <= NEG / 2:                      # more sounds than frames
        return out
    s = S - 1 if d[S - 1] >= d[S - 2] else S - 2
    path = np.empty(n, int)
    for g in range(n - 1, -1, -1):
        path[g] = s
        s -= int(bp[g, s])
    t0 = CENTRE - 0.5 * FRAME                                   # start of frame 0
    span: dict = {}
    for j, i in enumerate(keep):
        w = np.flatnonzero(path == 2 * j + 1)
        if len(w):
            pi = toks[i][1]
            a, b = t0 + FRAME * w[0], t0 + FRAME * (w[-1] + 1)
            span[pi] = (span[pi][0], b) if pi in span else (a, b)
    for pi, se in span.items():
        out[pi] = se
    return out


# ----------------------------------------------------------------------------- refinement

def melspec(wav: np.ndarray) -> np.ndarray:
    """[frames, 32] log-mel every 5 ms from kaldi-native-fbank (25 ms povey window, pre-emphasis
    0.97, 60 to 7600 Hz, no dither, snip_edges off), the mean over the recording removed."""
    import kaldi_native_fbank as knf

    o = knf.FbankOptions()
    o.frame_opts.samp_freq = SAMPLE_RATE
    o.frame_opts.dither = 0.0
    o.frame_opts.snip_edges = False
    o.frame_opts.frame_shift_ms = 5.0
    o.frame_opts.frame_length_ms = 25.0
    o.frame_opts.preemph_coeff = 0.97
    o.frame_opts.window_type = "povey"
    o.mel_opts.num_bins = NMEL
    o.mel_opts.low_freq = 60.0
    o.mel_opts.high_freq = 7600.0
    f = knf.OnlineFbank(o)
    f.accept_waveform(SAMPLE_RATE, np.asarray(wav, np.float32).tolist())
    f.input_finished()
    n = f.num_frames_ready
    m = np.empty((n, NMEL), np.float32)
    for i in range(n):
        m[i] = f.get_frame(i)
    return m - m.mean(0, keepdims=True)


def _queries(spans, sounds):
    """[(sound index, side, first estimate, left token, right token)]; side 0 = start, 1 = end.
    Token 0 (blank) stands for a pause or the end of the recording."""
    from .text.ipa import token_ids

    tid = token_ids()
    idx = [i for i, s in enumerate(spans) if s]
    tk = [[tid[c] for c in sounds[i][0] if c in tid] for i in idx]
    out = []
    for n, i in enumerate(idx):
        me = tk[n]
        if not me:
            continue
        prev = tk[n - 1] if n else [0]
        nxt = tk[n + 1] if n + 1 < len(idx) else [0]
        if n and spans[i][0] - spans[idx[n - 1]][1] > GAP:
            prev = [0]
        if n + 1 < len(idx) and spans[idx[n + 1]][0] - spans[i][1] > GAP:
            nxt = [0]
        out.append((i, 0, spans[i][0], (prev or [0])[-1], me[0]))
        out.append((i, 1, spans[i][1], me[-1], (nxt or [0])[0]))
    return out


def _position(logits: np.ndarray) -> np.ndarray:
    """Mean of the distribution within 3 steps of its mode."""
    z = logits.astype(np.float64)
    z = z - z.max(1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(1, keepdims=True)
    k = p.argmax(1)
    idx = np.arange(p.shape[1])[None]
    m = np.abs(idx - k[:, None]) <= 3
    return (p * m * idx).sum(1) / (p * m).sum(1)


def refine(lp: np.ndarray, spans, sounds, wav: np.ndarray):
    """Refined times from the first-pass `spans` of segment(): [(start, end) or None] per sound."""
    q = _queries(spans, sounds)
    if not q:
        return list(spans)
    L = np.asarray(lp, dtype=np.float32)
    nb = np.maximum(L - np.log1p(-np.minimum(np.exp(L[:, :1]), 1 - 1e-6)), -12.0)
    mel = melspec(wav)
    X = np.empty((len(q), 2 * HALF + 1, NMEL + 3), np.float32)
    C = np.empty(len(q), int)
    for j, (_, _, b0, left, right) in enumerate(q):
        c = int(round(b0 / STEP))
        g = np.arange(c - HALF, c + HALF + 1)
        k = np.clip(np.round((g * STEP - CENTRE) / FRAME).astype(int), 0, len(L) - 1)
        X[j, :, :NMEL] = mel[np.clip(g, 0, len(mel) - 1)]
        X[j, :, NMEL] = (nb[k, left] if left else L[k, 0]) / 6.0 + 1.0
        X[j, :, NMEL + 1] = (nb[k, right] if right else L[k, 0]) / 6.0 + 1.0
        X[j, :, NMEL + 2] = L[k, 0] / 6.0 + 1.0
        C[j] = c
    ids = np.array([(left, right, side) for (_, side, _, left, right) in q], np.int64)
    pos = _position(_session().run(None, {"x": X, "ids": ids})[0])
    new = {(i, side): (c - HALF + p) * STEP for (i, side, *_), c, p in zip(q, C, pos)}
    idx = [i for i, s in enumerate(spans) if s]
    st = {i: new.get((i, 0), spans[i][0]) for i in idx}
    en = {i: new.get((i, 1), spans[i][1]) for i in idx}
    for a, b in zip(idx, idx[1:]):                  # neighbors may not overlap; small gaps are closed
        if en[a] > st[b] or st[b] - en[a] < JOIN:
            en[a] = st[b] = 0.5 * (en[a] + st[b])
    for k, i in enumerate(idx):                     # two edges that crossed: back to the first pass
        if en[i] - st[i] >= KEEP or spans[i][1] - spans[i][0] < KEEP:
            continue
        st[i], en[i] = spans[i]
        if k:
            a = idx[k - 1]
            if st[i] - en[a] < JOIN and (en[a] > st[i] or spans[i][0] - spans[a][1] < JOIN):
                en[a] = max(st[a], st[i])
        if k + 1 < len(idx):
            b = idx[k + 1]
            if st[b] < en[i] or spans[b][0] - spans[i][1] < JOIN:
                st[b] = en[i]
    for a, b in zip(idx, idx[1:]):
        if en[b] < st[b]:
            en[b] = st[b]
        if en[a] > st[b]:
            en[a] = st[b]
    last = None
    for i in idx:                                   # in order, no overlap, and no sound shorter than MIN_SOUND
        if last is not None and st[i] < last:
            st[i] = last
        if en[i] < st[i] + MIN_SOUND:
            en[i] = st[i] + MIN_SOUND
        last = en[i]
    return [(float(st[i]), float(en[i])) if s else None for i, s in enumerate(spans)]


def align(lp: np.ndarray, ref, wav: np.ndarray, skip_words=(), layers=None):
    """[(start, end) or None] per sound of `ref` (seconds, not yet limited to the recording).

    layers: inner layers of the speech model (transitions.LAYERS). Without them the edges are those of
    segment() and refine() alone."""
    toks, sounds = flat_target(ref)
    spans = refine(lp, segment(lp, toks, sounds, wav, skip_words), sounds, wav)
    return spans if layers is None else _average(lp, layers, wav, sounds, spans, set(skip_words))


def _average(lp, layers, wav, sounds, spans, skip):
    """Edges halfway between `spans` and those of transitions.edges."""
    from . import transitions

    idx = [i for i, (_, w) in enumerate(sounds) if w not in skip]
    if not any(spans[i] for i in idx):
        return spans
    first, last = [], 0.0                           # a sound with no symbol in the model sits at its neighbor
    for i in idx:
        first.append(spans[i] or (last, last))
        last = first[-1][1]
    got = transitions.edges(lp, layers, wav, [sounds[i][0] for i in idx], [sounds[i][1] for i in idx], first)
    if got is None:
        return spans
    out, last = list(spans), 0.0
    for i, a, b in zip(idx, *got):
        if spans[i] is None:
            continue
        s = max(last, 0.5 * (spans[i][0] + float(a)))
        e = max(s + MIN_SOUND, 0.5 * (spans[i][1] + float(b)))
        out[i], last = (s, e), e
    idx = [i for i in idx if out[i]]
    for a, b in zip(idx, idx[1:]):                  # as in refine(): a gap this small is not a pause
        if 0.0 < out[b][0] - out[a][1] < JOIN:
            c = 0.5 * (out[a][1] + out[b][0])
            out[a], out[b] = (out[a][0], c), (c, out[b][1])
    return out


# ----------------------------------------------------------------------------- playback ranges

def clip_ranges(words, duration: float, padding: float = PADDING, short_word: float = SHORT_WORD,
                max_cross: float = MAX_CROSS, max_group: int = MAX_GROUP):
    """Playback range of each word. words: [(start, end) or None]; -> [(clip_start, clip_end,
    first word index, last word index) or None].

    The range is the word plus `padding` on each side. Where a pause separates the word from its
    neighbor, the range stays within the pause (it may reach `max_cross` into the neighbor). A word
    shorter than `short_word` is joined with the next word that follows it without a pause, else
    with the one before it, until the group is long enough or has `max_group` words."""
    n = len(words)
    found = [i for i in range(n) if words[i]]
    pos = {i: k for k, i in enumerate(found)}
    out: list = [None] * n

    def joined(a: int, b: int) -> bool:               # no pause between found neighbors a < b
        return words[b][0] - words[a][1] < 1e-6

    for i in found:
        lo = hi = pos[i]
        while words[found[hi]][1] - words[found[lo]][0] < short_word and hi - lo + 1 < max_group:
            if hi + 1 < len(found) and joined(found[hi], found[hi + 1]):
                hi += 1
            elif lo > 0 and joined(found[lo - 1], found[lo]):
                lo -= 1
            else:
                break
        a, b = found[lo], found[hi]
        s, e = words[a][0], words[b][1]
        cs, ce = s - padding, e + padding
        if lo > 0 and not joined(found[lo - 1], a):
            cs = max(cs, words[found[lo - 1]][1] - max_cross)
        if hi + 1 < len(found) and not joined(b, found[hi + 1]):
            ce = min(ce, words[found[hi + 1]][0] + max_cross)
        cs, ce = max(0.0, cs), min(duration, ce)
        out[i] = (cs, max(cs, ce), a, b)
    return out


# ----------------------------------------------------------------------------- public

def _reference(scorer, text):
    from .types import Reference

    if isinstance(text, Reference):
        ref = text
    else:
        from .text import prepare_text

        text = prepare_text(text, scorer.lang)
        if scorer.g2p is None:
            if scorer._g2p_error is not None:
                raise ImportError(str(scorer._g2p_error)) from scorer._g2p_error
            raise ValueError("this Scorer has no text front-end (frontend=False): pass a Reference")
        ref = scorer.g2p(text)
    ref.validate()
    if not ref.phones:
        raise ValueError(f"no sounds in {getattr(ref, 'text', text)!r}")
    return ref


def _said(scorer, wav: np.ndarray, ref, dur: float, warnings: list):
    """The scorer's own checks, on the scorer's own inputs: (fits, [word was said], audio check).
    Same rules as Scorer.score: the text is too long for the audio, none of the text's sounds was
    heard, and per word the omission model behind WordResult.omitted."""
    from . import features as F
    from . import scorer as S
    from .align import score_reference

    aq = None
    if scorer.audio_check:
        from . import quality as Q

        aq = Q.check(wav, len(ref.syllables), scorer.lang)
    lpa = scorer._posteriors(wav, {})[0]
    ev = score_reference(lpa, ref)
    n_words = len(ref.words)
    if not np.isfinite(ev.L_can) or ev.L_can <= -1e5:
        warnings.append("the text is too long for the audio (the expected sounds cannot all fit)")
        return False, [False] * n_words, aq
    tab = F.phone_table(lpa, ref, ev, scorer.native, dur)
    nh = S._not_heard(lpa, tab, len(ref.phones))
    if nh and scorer._carriers(wav):
        lpa0 = scorer._posteriors(wav, {}, use_carriers=False)[0]
        ev0 = score_reference(lpa0, ref)
        nh = S._not_heard(lpa0, F.phone_table(lpa0, ref, ev0, scorer.native, dur), len(ref.phones))
    if nh and S._clear_speech(wav, aq, len(ref.syllables), scorer.lang):
        nh = False
    if nh:
        warnings.append("none of the text's sounds was heard (noise or silence)")
        if aq is not None:
            aq["issues"] = list(aq["issues"]) + ["not_heard"]
            aq["retry_recommended"] = True
        return False, [False] * n_words, aq
    if scorer.omit_cal:
        said = [S._present_prob(scorer.omit_cal, tab["llr_del"][w.phones[0]:w.phones[1]]) >= 0.5
                for w in ref.words]
    else:
        said = [True] * n_words
    return True, said, aq


def timings(scorer, audio, text, *, padding: float | None = None, short_word: float | None = None,
            check: bool = True) -> TimingResult:
    """Scorer.timings: see there."""
    from .audio import load_audio
    from .scorer import MIN_AUDIO_S, SILENCE_PEAK, _max_audio_s

    t_all = time.perf_counter()
    timing: dict = {}
    warnings: list[str] = []
    ref = _reference(scorer, text)
    warnings += list(ref.warnings)
    wav = load_audio(audio)
    dur = len(wav) / SAMPLE_RATE
    lim = _max_audio_s()
    if lim and dur > lim:
        from .audio import AudioError

        raise AudioError(f"audio is {dur:.0f} s long; the limit is {lim:g} s. Set PRONUNCIADA_MAX_AUDIO_S")
    if dur < MIN_AUDIO_S:
        warnings.append(f"audio is very short ({dur:.2f} s)")
    silent = len(wav) == 0 or float(np.max(np.abs(wav))) < SILENCE_PEAK
    if silent:
        warnings.append("audio is silent")
    n_words = len(ref.words)
    fits, said, aq = None, [True] * n_words, None
    if check:
        t = time.perf_counter()
        fits, said, aq = _said(scorer, wav, ref, dur, warnings)
        timing["check"] = (time.perf_counter() - t) * 1e3
    spans: list = [None] * len(ref.phones)
    if not silent and len(wav) and any(said):
        t = time.perf_counter()
        from .transitions import LAYERS

        lp, layers = scorer.am.posteriors_and_layers(wav, [k for k, _ in LAYERS])
        timing["model"] = (time.perf_counter() - t) * 1e3
        t = time.perf_counter()
        spans = align(lp, ref, wav, skip_words=[i for i, ok in enumerate(said) if not ok],
                      layers=layers)
        timing["align"] = (time.perf_counter() - t) * 1e3
    words_se: list = []
    for w in ref.words:
        got = [spans[i] for i in range(*w.phones) if spans[i]]
        words_se.append((min(max(got[0][0], 0.0), dur), min(max(got[-1][1], 0.0), dur)) if got else None)
    clips = clip_ranges(words_se, dur, PADDING if padding is None else max(0.0, float(padding)),
                        SHORT_WORD if short_word is None else max(0.0, float(short_word)))
    r = lambda x: round(float(x), 4)                 # noqa: E731
    out = []
    for wi, w in enumerate(ref.words):
        se, cl = words_se[wi], clips[wi]
        sounds = []
        for i in range(*w.phones):
            s = spans[i]
            sounds.append(SoundTiming(ref.phones[i].ipa, None if s is None else r(min(max(s[0], 0.0), dur)),
                                      None if s is None else r(min(max(s[1], 0.0), dur))))
        out.append(WordTiming(text=w.text, found=se is not None,
                              start=None if se is None else r(se[0]), end=None if se is None else r(se[1]),
                              clip_start=None if cl is None else r(cl[0]), clip_end=None if cl is None else r(cl[1]),
                              clip_words=None if cl is None else (cl[2], cl[3]), sounds=sounds))
    share = float(np.mean([w.found for w in out])) if out else 0.0
    if check:
        if fits and share < MIN_FOUND:
            fits = False
            warnings.append(f"{sum(not w.found for w in out)} of {len(out)} words were not heard: "
                            "the recording does not seem to be of this text")
    elif share == 0.0:
        fits = False
    timing["total"] = (time.perf_counter() - t_all) * 1e3
    return TimingResult(lang=scorer.lang, text=ref.text, duration=r(dur), fits=fits, found=share, words=out,
                        warnings=warnings, audio=aq, timing_ms={k: round(v, 3) for k, v in timing.items()})

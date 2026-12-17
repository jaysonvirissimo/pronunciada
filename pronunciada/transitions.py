"""Second opinion on sound edges for `pronunciada.timings`.

`timing.align` places each edge from the 325 ms around it. The network here
(data/timing/transitions.onnx, 0.8 M weights, open data only) reads the whole recording and places
all edges together. The reported edge is the average of the two, which beat either one alone
(results/timings.md). NumPy, ONNX Runtime and kaldi-native-fbank only. Not used for scoring.
"""
from __future__ import annotations

import functools
import threading
import unicodedata

import numpy as np

SAMPLE_RATE = 16000
STEP = 0.005                       # grid of the network
FRAME, CENTRE = 0.02, 0.035        # the speech model's output: step, and the center of frame 0
NMEL = 40
LAYERS = (("enc0", 1.05), ("enc1", 0.62), ("enc5", 0.094))      # layers read, and their scale
WIN = 4                            # an edge collects the weight within +- 4 steps
WHOLE = 20.0                       # seconds; a longer recording is done in pieces of PIECE
PIECE = 12.0
CONTEXT = 2                        # words of context on each side of a piece
NEG = -1e9

MODS = ("ː", "ʰ", "ʼ", "ʷ", "ʲ", "ˠ", "ˤ", "̃", "̩", "̥", "̚", "˞", "̪")
SAME = {"ɡ": "g", "ɚ": "ə˞", "ɝ": "ɜ˞", "ʦ": "ts", "ʣ": "dz", "ʧ": "tʃ", "ʤ": "dʒ", "ʨ": "tɕ", "ʥ": "dʑ",
        "ɫ": "l", "ʱ": "ʰ", "’": "ʼ", "ɧ": "ʃ", "ʩ": "s", "ʪ": "s", "ʫ": "z", "ʞ": "k", "ɺ": "ɾ", "ʄ": "ɟ",
        "ʇ": "ǀ", "ʗ": "ǃ", "ʖ": "ǁ", "ᵐ": "m", "ⁿ": "n", "ᵑ": "ŋ", "ȵ": "ɲ"}

_NET = None
_LOCK = threading.Lock()


def _net():
    """(session, [tokens, K] description of every symbol of the speech model)"""
    global _NET
    with _LOCK:
        if _NET is None:
            from importlib import resources

            import onnxruntime as ort

            so = ort.SessionOptions()
            so.intra_op_num_threads = 2
            so.inter_op_num_threads = 1
            so.log_severity_level = 3
            so.enable_mem_pattern = False
            d = resources.files("pronunciada").joinpath("data/timing")
            with d.joinpath("transitions_tokens.npz").open("rb") as f:
                table = np.load(f)["table"].astype(np.float32)
            _NET = (ort.InferenceSession(d.joinpath("transitions.onnx").read_bytes(), so,
                                         providers=["CPUExecutionProvider"]), table)
    return _NET


@functools.lru_cache(maxsize=4096)
def describe(ipa: str | None) -> np.ndarray:
    """Description of a sound from its IPA symbol; None: a pause."""
    from .text.ipa import token_ids

    T = _net()[1]
    k = T.shape[1]
    f = np.zeros(3 * k + len(MODS) + 3, np.float32)
    if ipa is None:
        f[-1] = 1
        return f
    tid = token_ids()
    d = "".join(SAME.get(c, c) for c in unicodedata.normalize("NFD", ipa))
    d = "".join(SAME.get(c, c) for c in unicodedata.normalize("NFD", d))
    base = [tid[c] for c in d if c in tid and T[tid[c], 0] == 0 and T[tid[c], k - 2] == 0]
    nfc = unicodedata.normalize("NFC", d)
    if not base and "ç" in nfc:
        base = [tid["ç"]]
    if not base:
        f[-2] = 1
        return f
    if nfc.startswith("ç"):
        base[0] = tid["ç"]
    f[:k], f[k:2 * k], f[2 * k:3 * k] = T[base[0]], T[base[-1]], T[base].mean(0)
    for i, m in enumerate(MODS):
        f[3 * k + i] = float(m in d)
    f[-3] = float(len(base) > 1)
    return f


def _mel(wav: np.ndarray) -> np.ndarray:
    """[steps, NMEL]; row g is centered on g * STEP."""
    import kaldi_native_fbank as knf

    o = knf.FbankOptions()
    fo, mo = o.frame_opts, o.mel_opts
    fo.samp_freq, fo.dither, fo.snip_edges, fo.window_type = SAMPLE_RATE, 0.0, False, "hanning"
    fo.frame_shift_ms, fo.frame_length_ms = STEP * 1000, 20.0
    mo.num_bins, mo.low_freq, mo.high_freq = NMEL, 60.0, 7600.0
    o.energy_floor = 0.0
    f = knf.OnlineFbank(o)
    f.accept_waveform(SAMPLE_RATE, np.concatenate([np.zeros(40, np.float32), np.asarray(wav, np.float32)]))
    f.input_finished()
    m = np.stack([f.get_frame(i) for i in range(f.num_frames_ready)]).astype(np.float32)
    m = np.maximum(m, m.max() - 18.0)
    return (m - np.percentile(m, 90, axis=0, keepdims=True).astype(np.float32)) / 3.0 + 1.0


def _scores(lp, layers, wav, ipa, word):
    """Scores on the 5 ms grid: sound k-1 into k, k-1 into a pause, a pause into k ([K, T], [K + 1, T],
    [K, T]), and of staying in a pause [T]."""
    m = _mel(wav)
    g = np.clip((np.arange(len(m)) * STEP - CENTRE) / FRAME, 0, len(lp) - 1)
    i = np.floor(g).astype(np.int64)
    h = np.concatenate([layers[k] / s for k, s in LAYERS], 1)
    h = np.clip(np.round(h * 32), -127, 127).astype(np.float32) / 32
    sil = describe(None)
    new = [k == 0 or word[k] != word[k - 1] for k in range(len(word))]
    return _net()[0].run(None, {
        "mel": m, "enc": h, "lp": np.maximum(np.asarray(lp, np.float32), -60.0), "i": i,
        "j": np.minimum(i + 1, len(lp) - 1), "w": (g - i).astype(np.float32),
        "ph": np.stack([sil] + [describe(p) for p in ipa] + [sil]), "ws": np.array(new, np.float32)})


def _decode(pp, ps, sp, es, word):
    """Start and end of every sound [K], or None when the recording is too short for the text."""
    K, T = pp.shape
    st: list = []                                   # states: None = pause, k = sound k
    for k in range(K):
        if k == 0 or word[k] != word[k - 1]:
            st.append(None)
        st.append(k)
    st.append(None)
    n = len(st)
    if T < 2 * n:
        return None
    em = np.zeros((T, n))
    one = np.full((T, n), NEG)                      # entering state j at t from state j - 1
    two = np.full((T, n), NEG)                      # ... from state j - 2, over a pause that is not there
    nxt = 0
    for j, k in enumerate(st):
        if k is None:
            em[:, j] = es
            if j:
                one[:, j] = ps[nxt]
            continue
        nxt = k + 1
        if j and st[j - 1] is None:
            one[:, j] = sp[k]
            if j > 1:
                two[:, j] = pp[k]
        elif j:
            one[:, j] = pp[k]
    one += em
    two += em
    la = np.logaddexp
    A = np.full((T, n), NEG)
    A[0, :2] = em[0, :2]
    for t in range(1, T):
        p, a = A[t - 1], A[t]
        a[:] = p + em[t]
        la(a[1:], p[:-1] + one[t, 1:], out=a[1:])
        la(a[2:], p[:-2] + two[t, 2:], out=a[2:])
    B = np.full((T, n), NEG)
    B[-1, -2:] = 0
    for t in range(T - 2, -1, -1):
        p, b = B[t + 1], B[t]
        b[:] = p + em[t + 1]
        la(b[:-1], p[1:] + one[t + 1, 1:], out=b[:-1])
        la(b[:-2], p[2:] + two[t + 1, 2:], out=b[:-2])
    Z = la(A[-1, -1], A[-1, -2])
    if not Z > NEG / 2:
        return None
    m1, m2 = np.zeros((T, n)), np.zeros((T, n))     # weight of entering state j at t
    m1[1:, 1:] = np.exp(np.minimum(A[:-1, :-1] + one[1:, 1:] + B[1:, 1:] - Z, 0))
    m2[1:, 2:] = np.exp(np.minimum(A[:-1, :-2] + two[1:, 2:] + B[1:, 2:] - Z, 0))
    ker = np.ones(2 * WIN + 1)

    def place(q, default):
        if q.sum() <= 0.01:
            return default
        g = int(np.convolve(q, ker, "same").argmax())
        a, b = max(0, g - WIN), min(T, g + WIN + 1)
        return float((q[a:b] * np.arange(a, b)).sum() / max(q[a:b].sum(), 1e-9)) * STEP

    on, en = np.zeros(K), np.zeros(K)
    for j, k in enumerate(st):
        if k is not None:
            on[k] = place(m1[:, j] + m2[:, j], 0.0)
            en[k] = place(m1[:, j + 1] + (m2[:, j + 2] if j + 2 < n else 0), T * STEP)
    on = np.maximum.accumulate(on)
    en[:-1] = np.minimum(en[:-1], on[1:])
    return on, np.maximum(en, on)


def edges(lp, layers, wav, ipa, word, first=None):
    """(starts, ends) in seconds of the sounds `ipa` (word[k]: index of the word of sound k), or None.

    lp, layers: output of the speech model and its inner layers. first: [(start, end)] per sound from
    timing.align, used to cut a recording longer than WHOLE seconds into pieces."""
    dur = len(wav) / SAMPLE_RATE
    if dur < 0.1 or not ipa:
        return None
    if dur <= WHOLE or first is None:
        return _decode(*_scores(lp, layers, wav, ipa, word), word)
    heads = [k for k in range(len(word)) if k == 0 or word[k] != word[k - 1]] + [len(word)]
    on, en = np.zeros(len(ipa)), np.zeros(len(ipa))
    w0, nw = 0, len(heads) - 1
    while w0 < nw:
        w1 = w0 + 1
        while w1 < nw and first[heads[w1 + 1] - 1][1] - first[heads[w0]][0] <= PIECE:
            w1 += 1
        a, b = max(0, w0 - CONTEXT), min(nw, w1 + CONTEXT)
        lo = 0.0 if a == 0 else 0.5 * (first[heads[a] - 1][1] + first[heads[a]][0])
        hi = dur if b == nw else 0.5 * (first[heads[b] - 1][1] + first[heads[b]][0])
        f0 = min(int(round(lo / FRAME)), len(lp) - 1)          # cut on a frame of the speech model
        f1 = min(max(int(round(hi / FRAME)), f0 + 1), len(lp))
        s = slice(heads[a], heads[b])
        got = None
        x = wav[int(round(f0 * FRAME * SAMPLE_RATE)):int(round(hi * SAMPLE_RATE))]
        if len(x) >= 0.1 * SAMPLE_RATE:
            got = _decode(*_scores(lp[f0:f1], {k: v[f0:f1] for k, v in layers.items()}, x, ipa[s], word[s]),
                          word[s])
        if got is None:
            return None
        keep = slice(heads[w0], heads[w1])
        for dst, src in zip((on, en), got):
            dst[keep] = src[heads[w0] - heads[a]:heads[w1] - heads[a]] + f0 * FRAME
        w0 = w1
    on = np.maximum.accumulate(on)
    en[:-1] = np.minimum(en[:-1], on[1:])
    return on, np.maximum(en, on)

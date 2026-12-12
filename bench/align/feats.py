"""Features and queries of the boundary refiner."""
import os
import numpy as np
import zalign
from labels import ipa39, match, SIL

STEP = 0.005; HALF = 32; NMEL = 32

def _melfb(n_fft=512, sr=16000, n=NMEL, lo=60.0, hi=7600.0):
    mel = lambda f: 1127.0 * np.log1p(f / 700.0); inv = lambda m: 700.0 * (np.exp(m / 1127.0) - 1)
    pts = inv(np.linspace(mel(lo), mel(hi), n + 2)); f = np.arange(n_fft // 2 + 1) * sr / n_fft
    fb = np.zeros((n, len(f)), np.float32)
    for i in range(n):
        a, b, c = pts[i:i + 3]
        fb[i] = np.clip(np.minimum((f - a) / (b - a), (c - f) / (c - b)), 0, None)
    return fb
FB = _melfb(); WIN = np.hanning(400).astype(np.float32)

FEAT = os.environ.get("ALIGN_FEAT", "own")     # "knf": the filterbank of kaldi-native-fbank, as sherpa-onnx computes it
KNF = dict(preemph=0.97, window="povey", low=60.0, high=7600.0, pad=0, bins=NMEL)   # the settings of models/zipa_refiner_knf
KNF.update({k: (v if k == "window" else float(v)) for k, v in (x.split("=") for x in os.environ.get("ALIGN_KNF", "").split(",") if x)})

def _knf(wav):
    """Mel bins every 5 ms from kaldi-native-fbank (25 ms window, no dither, snip_edges off), mean-normalised per
    recording. `pad`: samples of silence put in front, so that with 40 frame g is centred at g * 5 ms."""
    import kaldi_native_fbank as knf
    o = knf.FbankOptions(); o.frame_opts.samp_freq = 16000; o.frame_opts.dither = 0.0; o.frame_opts.snip_edges = False
    o.frame_opts.frame_shift_ms = 5.0; o.frame_opts.frame_length_ms = 25.0; o.mel_opts.num_bins = int(KNF["bins"])
    o.frame_opts.preemph_coeff = KNF["preemph"]; o.frame_opts.window_type = KNF["window"]
    o.mel_opts.low_freq = KNF["low"]; o.mel_opts.high_freq = KNF["high"]
    x = np.asarray(wav, np.float32)
    if KNF["pad"]: x = np.concatenate([np.zeros(int(KNF["pad"]), np.float32), x])
    f = knf.OnlineFbank(o); f.accept_waveform(16000, x.tolist()); f.input_finished()
    m = np.stack([f.get_frame(i) for i in range(f.num_frames_ready)]).astype(np.float32)
    return m - m.mean(0, keepdims=True)

def melspec(wav):
    """log-mel on a 5 ms grid; step g is centred at g * 5 ms. Mean-normalised per recording."""
    if FEAT == "knf": return _knf(wav)
    n = len(wav) // 80 + 1
    x = np.concatenate([np.zeros(200, np.float32), wav.astype(np.float32), np.zeros(600, np.float32)])
    idx = np.arange(n)[:, None] * 80 + np.arange(400)[None]
    fr = x[idx]; fr = fr - fr.mean(1, keepdims=True)
    p = np.abs(np.fft.rfft(fr * WIN, 512)) ** 2
    m = np.log(p @ FB.T + 1e-6)
    return (m - m.mean(0, keepdims=True)).astype(np.float32)

def tracks(z, shifts=(0, 1, 2, 3), centre=0.035):
    L, t0, step = zalign.grid(z, shifts, centre)
    nb = L - np.log1p(-np.minimum(np.exp(L[:, :1]), 1 - 1e-6))
    return L, np.maximum(nb, -12.0), t0, step

def queries(ph, gap=None):
    """ph: [(start, end, ipa, word) or None] -> [(phone index, side, b0, left token, right token)]; side 0 = start, 1 = end.
    With `gap` (seconds): a neighbour that the segmentation put further away than that is not a neighbour, the
    edge is against silence (token 0)."""
    idx = [i for i, p in enumerate(ph) if p]
    tk = lambda s: [zalign.TID[c] for c in s if c in zalign.TID]
    out = []
    for n, i in enumerate(idx):
        me = tk(ph[i][2]); prev = tk(ph[idx[n - 1]][2]) if n else [0]; nxt = tk(ph[idx[n + 1]][2]) if n + 1 < len(idx) else [0]
        if not me: continue
        if gap is not None and n and ph[i][0] - ph[idx[n - 1]][1] > gap: prev = [0]
        if gap is not None and n + 1 < len(idx) and ph[idx[n + 1]][0] - ph[i][1] > gap: nxt = [0]
        out.append((i, 0, ph[i][0], (prev or [0])[-1], me[0]))
        out.append((i, 1, ph[i][1], me[-1], (nxt or [0])[0]))
    return out

def window(mel, L, nb, t0, step, b0, left, right, half=HALF):
    """-> [2 * half + 1, NMEL + 3] features centred at b0, and the grid step of the centre."""
    c = int(round(b0 / STEP)); g = np.arange(c - half, c + half + 1)
    m = mel[np.clip(g, 0, len(mel) - 1)]
    k = np.clip(np.round((g * STEP - t0) / step).astype(int), 0, len(L) - 1)
    tr = np.stack([nb[k, left] if left else L[k, 0], nb[k, right] if right else L[k, 0], L[k, 0]], 1) / 6.0 + 1.0
    return np.concatenate([m, tr], 1).astype(np.float32), c

def teacher_times(ph, mfa_phones, cls=ipa39):
    """Start and end of each ZIPA phone according to the other aligner (None where the two phone strings do not line up)."""
    idx = [i for i, p in enumerate(ph) if p]; mp = [p for p in mfa_phones if p[2] not in SIL]
    pairs = match([cls(ph[i][2]) for i in idx], [cls(p[2]) for p in mp])
    out = {}
    for a, b in pairs: out[idx[a]] = (mp[b][0], mp[b][1])
    return out

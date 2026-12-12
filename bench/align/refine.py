"""Apply the refiner to a ZIPA segmentation."""
import os, numpy as np, torch
import feats, zalign
from refiner import *
_M = {}
KEEP = float(os.environ.get("REFINE_KEEP", "0.01"))   # a phone the refiner leaves shorter than this (s) keeps its first-pass edges; 0 = off
class Mean(torch.nn.Module):
    """Several refiners as one: the mean of their log-probabilities (a file that holds a list of them, or paths joined with ',')."""
    def __init__(self, ms):
        super().__init__(); self.ms = torch.nn.ModuleList(ms); self.gap = ms[0].gap
    def forward(self, x, ids):
        return torch.stack([torch.log_softmax(m(x, ids), 1) for m in self.ms]).mean(0)

def load(path):
    if path not in _M:
        sds = [s for p in path.split(",") for s in (lambda o: o if isinstance(o, list) else [o])(torch.load(p, map_location="cpu"))]
        ms = [from_state(s) for s in sds]
        _M[path] = ms[0] if len(ms) == 1 else Mean(ms).eval()
    return _M[path]

def refine(model_path, z, ph, wav, passes=2, shifts=(0, 1, 2, 3)):
    m = load(model_path); mel = feats.melspec(wav); L, nb, t0, step = feats.tracks(z, shifts)
    ph = list(ph)
    for _ in range(passes):
        q = feats.queries(ph, float(m.gap) if hasattr(m, 'gap') else None)
        if not q: break
        F = [feats.window(mel, L, nb, t0, step, b0, lt, rt) for (_, _, b0, lt, rt) in q]
        x = torch.from_numpy(np.stack([f for f, _ in F])); ids = torch.tensor([(lt, rt, s) for (_, s, _, lt, rt) in q])
        with torch.no_grad(): pos = position(m(x, ids)).numpy()
        new = {}
        for (i, side, *_), (_, c), p in zip(q, F, pos): new[(i, side)] = (c - HALF + p) * feats.STEP
        idx = [i for i, p in enumerate(ph) if p]
        st = {i: new.get((i, 0), ph[i][0]) for i in idx}; en = {i: new.get((i, 1), ph[i][1]) for i in idx}
        for a, b in zip(idx, idx[1:]):                       # neighbours may not overlap; tiny gaps are closed
            if en[a] > st[b] or st[b] - en[a] < 0.02: en[a] = st[b] = 0.5 * (en[a] + st[b])
        if KEEP:                                             # the refiner places each edge on its own; two that cross crush a phone
            for k, i in enumerate(idx):
                if en[i] - st[i] >= KEEP or ph[i][1] - ph[i][0] < KEEP: continue
                st[i], en[i] = ph[i][0], ph[i][1]
                if k and st[i] - en[idx[k - 1]] < 0.02: en[idx[k - 1]] = max(st[idx[k - 1]], st[i]) if en[idx[k - 1]] > st[i] or ph[i][0] - ph[idx[k - 1]][1] < 0.02 else en[idx[k - 1]]
                if k + 1 < len(idx) and (st[idx[k + 1]] < en[i] or ph[idx[k + 1]][0] - ph[i][1] < 0.02): st[idx[k + 1]] = en[i]
            for a, b in zip(idx, idx[1:]):
                if en[b] < st[b]: en[b] = st[b]
                if en[a] > st[b]: en[a] = st[b]
        for i in idx:
            if en[i] < st[i] + 0.005: en[i] = st[i] + 0.005
        ph = [(st[i], en[i]) + tuple(p[2:]) if p else None for i, p in enumerate(ph)]
    return ph

import sys, numpy as np, torch
from refiner import *
import os; SIG = float(os.environ.get("SIG", "1.0")); SEED = int(os.environ.get("SEED", "0")); torch.manual_seed(SEED); np.random.seed(SEED)
data = sys.argv[1].split(","); out = sys.argv[2]; epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 20
maxdev = float(sys.argv[4]) if len(sys.argv) > 4 else 1e9      # keep examples where teacher and ZIPA differ by at most this (steps)
CAP = int(os.environ.get("CAP", "0")); rs = np.random.default_rng(0); Xs, Is, Ys = [], [], []
for p in data:                                                 # CAP: at most that many examples of each file (a language each)
    d = np.load(p); y = d["Y"]; k = np.flatnonzero(np.abs(y) <= maxdev)
    if CAP and len(k) > CAP: k = np.sort(rs.choice(k, CAP, replace=False))
    Xs.append(d["X"][k]); Is.append(d["I"][k].astype(np.int64)); Ys.append(y[k]); print(p, len(k), flush=True)
X = np.concatenate(Xs); I = np.concatenate(Is); Y = np.concatenate(Ys); del Xs
W = X.shape[1] // 2; JIT = 14
dev = "mps" if torch.backends.mps.is_available() else "cpu"
init = sys.argv[5] if len(sys.argv) > 5 else None; peak = float(sys.argv[6]) if len(sys.argv) > 6 else 3e-3
m = Refiner()
if init: m.load_state_dict(torch.load(init, map_location="cpu"))
m = m.to(dev); opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-2)
n = len(X); bs = min(512, max(64, n // 20)); steps = epochs * (n // bs); sched = torch.optim.lr_scheduler.OneCycleLR(opt, peak, total_steps=steps)
print("examples", n, "device", dev, flush=True)
Xt = torch.from_numpy(X); It = torch.from_numpy(I); Yt = torch.from_numpy(Y)
pos = torch.arange(2 * HALF + 1)[None].float()
for ep in range(epochs):
    perm = torch.randperm(n); tot = 0.0
    for b in range(n // bs):
        k = perm[b * bs:(b + 1) * bs]; y = Yt[k]
        # random placement of the window, so that "the middle" carries no information; the target stays inside
        lo = torch.clamp(y - (HALF - 2), min=-JIT).ceil(); hi = torch.clamp(y + (HALF - 2), max=JIT).floor()
        j = (lo + torch.rand(len(k)) * (hi - lo + 1)).floor().clamp(-JIT, JIT).long()
        gi = (W + j)[:, None] + torch.arange(-HALF, HALF + 1)[None]
        x = Xt[k][torch.arange(len(k))[:, None], gi].float()
        tgt = torch.exp(-0.5 * ((pos - (y - j + HALF)[:, None]) / SIG) ** 2); tgt = tgt / tgt.sum(1, keepdim=True)
        logit = m(x.to(dev), It[k].to(dev))
        loss = -(tgt.to(dev) * torch.log_softmax(logit, 1)).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item()
    print(ep, round(tot / (n // bs), 4), flush=True)
torch.save(m.state_dict(), out)

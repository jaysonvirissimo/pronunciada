"""Check nani_shim against onnxruntime on every possible input (6 columns, each category plus unknown).

    python check_nani.py <folder with nani_shim.py and nani_params.json> <pyopenjtalk>/yomi_model [--write]

--write stores the inputs where onnxruntime gets an exact tie in nani_params.json ("ties").
"""
import sys, itertools, json, numpy as np, onnxruntime as ort
here, P = sys.argv[1], sys.argv[2]
sys.path.insert(0, here); import nani_shim
m = ort.InferenceSession(P + "/nani_model.onnx")
p = json.load(open(here + "/nani_params.json")); width = [len(c) for c in p["cats"]]; offs = np.cumsum([0] + width)
def onehot(idx):
    o = np.zeros((len(idx), offs[-1]), np.float32)
    for c in range(6):
        k = idx[:, c]; ok = k < width[c]; o[np.nonzero(ok)[0], offs[c] + k[ok]] = 1
    return o
grid = np.array(list(itertools.product(*[range(w + 1) for w in width])), dtype=np.int32)
ref = np.concatenate([m.run(None, {"input": onehot(grid[i:i + 200000])})[0] for i in range(0, len(grid), 200000)]).argmax(1)
acc = np.zeros((len(grid), 2))
for s in range(0, len(grid), 500000):
    X = onehot(grid[s:s + 500000])
    for feat, val, yes, no, leaf in p["trees"]:
        feat = np.array(feat); val = np.array(val); yes = np.array(yes); no = np.array(no)
        lw = np.zeros((len(feat), 2))
        for k, w in leaf.items(): lw[int(k)] = w
        node = np.zeros(len(X), np.int64)
        while True:
            f = feat[node]; live = f >= 0
            if not live.any(): break
            xv = X[np.nonzero(live)[0], f[live]]
            node[live] = np.where(xv <= val[node[live]], yes[node[live]], no[node[live]])
        acc[s:s + 500000] += lw[node]
d = acc[:, 1] - acc[:, 0]; plain = (d > 0).astype(int)
bad = np.nonzero(plain != ref)[0]
ties = [np.nonzero(onehot(grid[b:b + 1])[0])[0].tolist() for b in bad]
print("inputs", len(grid), "| plain comparison differs from onnxruntime on", len(bad), "| all of them class 0 there:", bool((ref[bad] == 0).all()))
if "--write" in sys.argv:
    p["ties"] = ties; json.dump(p, open(here + "/nani_params.json", "w"), ensure_ascii=False)
print("listed in the file:", sorted(p.get("ties", [])) == sorted(ties))
sm = nani_shim.InferenceSession("nani_model.onnx")
idx = np.concatenate([np.random.default_rng(0).choice(len(grid), 5000, replace=False), np.argsort(np.abs(d))[:300], bad])
got = sm.run(None, {"input": onehot(grid[idx])})[0]
print("row code on", len(idx), "inputs (random, the 300 closest calls, the ties): different", int((np.argmax(got, 1) != ref[idx]).sum()))

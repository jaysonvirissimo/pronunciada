"""Stand-in for onnxruntime.InferenceSession, for the two small models inside pyopenjtalk-plus that pick
the reading of 何 (a one-hot encoder and a random forest). It evaluates the same parameters, exported to
nani_params.json by export_nani.py (cpp/wasm/text/), in plain Python, so the Japanese reader runs where onnxruntime's
Python package is not available (Pyodide)."""
import json
import os

import numpy as np

_PARAMS = None


def _params():
    global _PARAMS
    if _PARAMS is None:
        with open(os.path.join(os.path.dirname(__file__), "nani_params.json"), encoding="utf-8") as f:
            _PARAMS = json.load(f)
    return _PARAMS


class InferenceSession:
    def __init__(self, path, providers=None, **kw):
        self.kind = "enc" if "enc" in os.path.basename(str(path)) else "model"
        p = _params()
        if self.kind == "enc":
            self.cats = [{c: i for i, c in enumerate(col)} for col in p["cats"]]
            self.width = [len(col) for col in p["cats"]]
        else:
            self.trees = p["trees"]
            self.ties = {tuple(t) for t in p["ties"]}

    def run(self, _outputs, feed):
        x = feed["input"]
        if self.kind == "enc":
            out = np.zeros((len(x), sum(self.width)), dtype=np.float32)
            for r, row in enumerate(x):
                off = 0
                for c, v in enumerate(row):
                    i = self.cats[c].get(str(v))
                    if i is not None:
                        out[r, off + i] = 1.0
                    off += self.width[c]
            return [out]
        out = np.zeros((len(x), 2), dtype=np.float32)
        for r, row in enumerate(x):
            p0 = p1 = 0.0
            for feat, val, yes, no, leaf in self.trees:
                n = 0
                while feat[n] >= 0:
                    n = yes[n] if row[feat[n]] <= val[n] else no[n]
                w = leaf[str(n)]
                p0 += w[0]
                p1 += w[1]
            # onnxruntime sums in single precision. Its answer (the larger of the two) is the same as
            # this double-precision sum on all 6,039,264 possible inputs but the ones listed in "ties",
            # where it gets an exact tie and so answers class 0 (check_nani.py).
            if tuple(i for i, v in enumerate(row) if v) in self.ties:
                p0 = p1 = 0.5
            out[r] = (p0, p1)
        return [out]

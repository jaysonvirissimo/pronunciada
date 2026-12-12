"""The sound model for a one-word prompt (pronunciada/data/calib/sound_lone.json).

    python -m bench.shortword.sound_lone_fit cv        # speaker-held-out check, nothing written
    python -m bench.shortword.sound_lone_fit fit       # fit on all train words and write the file
    python -m bench.shortword.sound_lone_fit test      # the held-out words, with the written file

Data: speechocean762 TRAIN words cut out of their sentence and scored alone
(bench/shortword/learner_cut.py, learner_cut2_en_train_full.json), with the experts' 0-2 rating of every
sound. Labels: lenient ok = rating above 1.0, strict ok = rating at least 1.8. Model: two logistic
regressions on pronunciada.sound_lone.FEATURES. Reported: good (>= 1.8) against poor (<= 1.0) sounds.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bench.shortword.carriers import WORK, auc
from pronunciada import sound_lone as SL

OUT = Path("pronunciada/data/calib/sound_lone.json")
CLIP, C_REG = 4.0, 0.3


def rows(path: str, cond: str):
    X, hp, grp, base, wid = [], [], [], [], []
    for k, d in enumerate(json.loads((WORK / path).read_text())):
        o = d.get(cond)
        n = len(d["human_phones"])
        if not o or not (n == len(o["phones"]) == len(o["s_reg"]) == len(o["s_zl"]) == len(o["s_zs"])):
            continue
        X.append(SL.features(SL.FEATURES, o["W"], o["s_zl"], o["s_zs"], o["s_reg"], o["zl"], o["zs"], o["reg"]))
        hp += d["human_phones"]
        grp += [d["speaker"]] * n
        base += o["phones"]
        wid += [k] * n
    return np.concatenate(X), np.asarray(hp, float), np.asarray(grp), np.asarray(base, float), np.asarray(wid)


def fit(X, hp):
    from sklearn.linear_model import LogisticRegression

    mu, sd = np.nanmean(X, 0), np.nanstd(X, 0) + 1e-6
    Z = np.clip(np.where(np.isfinite(X), (X - mu) / sd, 0.0), -CLIP, CLIP)
    P = {"features": list(SL.FEATURES), "mu": mu, "sd": sd, "clip": CLIP, "langs": list(SL.LANGS)}
    for name, y in (("len", hp > 1.0), ("str", hp >= 1.8)):
        m = LogisticRegression(C=C_REG, max_iter=5000).fit(Z, y)
        P[name] = {"w": m.coef_[0].astype(np.float64), "b": float(m.intercept_[0])}
    return P


def prob(P, X, s: float = 0.5):
    from pronunciada import calibrate as C

    zl, zs = SL.logits(P, X)
    return C.sigmoid(C.blend_logit(zl, zs, s))


def cv_probs(X, hp, grp):
    from sklearn.model_selection import GroupKFold

    p = np.zeros(len(hp))
    for tr, te in GroupKFold(5).split(X, hp, grp):
        p[te] = prob(fit(X[tr], hp[tr]), X[te])
    return p


def shift_for(p, base, hp) -> float:
    """Added to both log-odds so that as many good sounds fall below 0.5 as with the shipped sound model
    (the gain then shows as fewer poor sounds accepted). From speaker-held-out predictions."""
    from pronunciada import calibrate as C

    g = hp >= 1.8
    return float(-np.quantile(C.logit(np.clip(p[g], 1e-6, 1 - 1e-6)), float((base[g] < 0.5).mean())))


def report(name, p, hp, grp=None):
    g, b = hp >= 1.8, hp <= 1.0
    line = (f"{name:28s} AUC {auc(p[g], p[b]):.3f}  r {np.corrcoef(p, hp)[0, 1]:.3f}  good below 0.5 {(p[g] < .5).mean() * 100:4.1f} %"
            f"  poor at 0.5 or more {(p[b] >= .5).mean() * 100:4.1f} %")
    if grp is not None:                                        # paired bootstrap over speakers is done by the caller
        pass
    print(line, flush=True)
    return auc(p[g], p[b])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("cv", "fit", "test"))
    a = ap.parse_args(argv)
    if a.step in ("cv", "fit"):
        X, hp, grp, base, _ = rows("learner_cut2_en_train_full.json", "off")
        print("train sounds", len(hp), "good", int((hp >= 1.8).sum()), "poor", int((hp <= 1.0).sum()), "speakers", len(set(grp)))
    if a.step == "cv":
        from pronunciada import calibrate as C

        p = cv_probs(X, hp, grp)
        sh = shift_for(p, base, hp)
        report("shipped sound model", base, hp)
        report("lone sound model (cv)", p, hp)
        report(f"  with the shift ({sh:+.2f})", C.sigmoid(C.logit(np.clip(p, 1e-6, 1 - 1e-6)) + sh), hp)
    elif a.step == "fit":
        P = fit(X, hp)
        P["shift"] = round(shift_for(cv_probs(X, hp, grp), base, hp), 4)
        print("shift", P["shift"])
        P["mu"], P["sd"] = [round(float(v), 6) for v in P["mu"]], [round(float(v), 6) for v in P["sd"]]
        for k in ("len", "str"):
            P[k]["w"] = [round(float(v), 6) for v in P[k]["w"]]
        OUT.write_text(json.dumps(P, indent=1) + "\n")
        print("wrote", OUT)
    else:
        P = SL._load()                                                      # noqa: SLF001
        X, hp, grp, base, _ = rows("learner_cut2_en_test_ab.json", "old")
        p = prob(P, X)
        a0, a1 = report("shipped sound model", base, hp), report("lone sound model", p, hp)
        rng = np.random.default_rng(0)
        spk = sorted(set(grp))
        idx = {s: np.flatnonzero(grp == s) for s in spk}
        g, b = hp >= 1.8, hp <= 1.0
        d = []
        for _ in range(2000):
            j = np.concatenate([idx[s] for s in rng.choice(spk, len(spk))])
            gg, bb = g[j], b[j]
            d.append(auc(p[j][gg], p[j][bb]) - auc(base[j][gg], base[j][bb]))
        lo, hi = np.percentile(d, [2.5, 97.5])
        print(f"AUC difference {a1 - a0:+.3f} [{lo:+.3f}, {hi:+.3f}] (95 %, speakers resampled), sounds {len(hp)}, speakers {len(spk)}")


if __name__ == "__main__":
    main()

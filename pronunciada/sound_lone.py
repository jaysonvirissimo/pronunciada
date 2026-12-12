"""The sound model for a one-word prompt (data/calib/sound_lone.json).

The shipped sound model was trained on sounds of words inside sentences. On a word recorded on its
own its probabilities rank poor sounds less well: on speechocean762 words cut out of their sentences,
the area under the curve of expert-rated good against poor sounds falls from 0.95 inside the sentence
to 0.90 alone, and half of the poor sounds score 0.5 or more. For a prompt of one word each sound's
lenient and strict log-odds come from this model instead: two logistic regressions on numbers the
scorer already has (the shipped sound model's outputs for the sound and its neighbors, where the
sound sits in the word, and the word's own statistics), fitted on the cut-out speechocean762 train
words with their expert sound ratings: bench/shortword/sound_lone_fit.py, results/shortword_sounds.md.
Prompts of two or more words are untouched.

Switch: PRONUNCIADA_SOUND_LONE=0 (the sentence-trained sound model for every prompt).
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

LANGS = ("en", "de", "es", "fr", "pt", "ru", "ja")      # as word_lone: the languages with real single-word checks
WORD_KEYS = ("wl_mean", "wl_min", "ws_mean", "ws_min", "wr_mean", "wr_min", "word_mean_llr_sub",
             "word_min_llr_sub", "word_mean_llr_del", "word_min_llr_del", "word_share_del")
FEATURES = ("s_zl", "s_zs", "s_reg", "first", "last", "log_n", "pos", "prev_zl", "next_zl", "prev_reg", "next_reg",
            "w_zl", "w_zs", "w_reg", "frames_per_phone", "d_zl", "d_reg") + WORD_KEYS


@lru_cache(maxsize=None)
def _load() -> dict | None:
    p = Path(__file__).parent / "data" / "calib" / "sound_lone.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    for k in ("mu", "sd"):
        d[k] = np.asarray(d[k], np.float64)
    for k in ("len", "str"):
        d[k]["w"] = np.asarray(d[k]["w"], np.float64)
    return d


def params(lang: str) -> dict | None:
    if os.environ.get("PRONUNCIADA_SOUND_LONE", "1").strip().lower() in ("0", "off", "false", "no"):
        return None
    d = _load()
    return d if d is not None and lang in d.get("langs", LANGS) else None


def features(names, W: dict, s_zl, s_zs, s_reg, w_zl: float, w_zs: float, w_reg: float) -> np.ndarray:
    """[sounds, inputs] for the sounds of the one word of the prompt, in `names` order. W: the word
    table (features.word_table) of a one-word reference, arrays of length 1 or plain numbers; s_zl,
    s_zs, s_reg: the shipped sound model's lenient / strict log-odds and 0-2 score per sound; w_zl,
    w_zs, w_reg: the shipped word model's log-odds and 0-10 accuracy."""
    zl = np.asarray(s_zl, np.float64)
    zs = np.minimum(np.asarray(s_zs, np.float64), zl)
    reg = np.asarray(s_reg, np.float64) if s_reg is not None else np.full(len(zl), np.nan)
    n = len(zl)
    g = lambda k: float(np.asarray(W[k], np.float64).reshape(-1)[0]) if k in W else float("nan")  # noqa: E731
    i = np.arange(n)
    nb = lambda a, d: np.where((i + d >= 0) & (i + d < n), a[np.clip(i + d, 0, n - 1)], a)        # noqa: E731
    v = {"s_zl": zl, "s_zs": zs, "s_reg": reg, "first": (i == 0).astype(float), "last": (i == n - 1).astype(float),
         "log_n": np.full(n, np.log(max(n, 1))), "pos": i / max(n - 1, 1),
         "prev_zl": nb(zl, -1), "next_zl": nb(zl, 1), "prev_reg": nb(reg, -1), "next_reg": nb(reg, 1),
         "w_zl": np.full(n, float(w_zl)), "w_zs": np.full(n, float(min(w_zs, w_zl))), "w_reg": np.full(n, float(w_reg)),
         "frames_per_phone": np.full(n, g("word_frames") / max(n, 1)),
         "d_zl": zl - zl.mean(), "d_reg": reg - np.nanmean(reg) if np.isfinite(reg).any() else reg}
    return np.stack([v[k] if k in v else np.full(n, g(k)) for k in names], 1)


def logits(P: dict, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(lenient, strict) log-odds per sound; strict is capped at lenient. A missing input counts as average."""
    z = (X - P["mu"]) / P["sd"]
    z = np.clip(np.where(np.isfinite(z), z, 0.0), -P["clip"], P["clip"])
    sh = float(P.get("shift", 0.0))                 # sets how often a good sound falls below 0.5 (see the fit script)
    zl = z @ P["len"]["w"] + P["len"]["b"] + sh
    return zl, np.minimum(z @ P["str"]["w"] + P["str"]["b"] + sh, zl)

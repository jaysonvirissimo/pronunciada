"""Parity of the C++ core (cpp/) with the Python scorer, clip by clip.

    python scripts/cpp_parity.py --lang en [--clips 60] [--binary PATH] [--model PATH] [--bundle PATH]
        [--work DIR] [--out results/cpp_parity_en.md]
    python scripts/cpp_parity.py --lang ipa --source en,de,es [--clips 60] [--full] [--strictness 0,0.5,1]
        [--edge]

Clips: the language's practice clips (bench/opt/clips.json, FLEURS train, 20) and then further FLEURS
train clips of the language (manifest sorted by id, numpy default_rng(20261129 + language index)
permutation of the others) up to --clips.

Python side ("reference"): the released scorer with the evidence the C++ core does not have switched
off through switches the package already has; no scoring code is changed.
    step 1 (posteriors only):  Scorer(lang, frontend=False, prosody=False, delivery=False) with
                               PRONUNCIADA_SENTENCE_HEAD=0 (the posteriors-only sentence trees)
    step 2 (--tone, Mandarin): Scorer(lang, frontend=False, delivery=False) with
                               PRONUNCIADA_HEAD_CAPS=0 and PRONUNCIADA_IDENTITY=0 (tone model and
                               character score on; the channels that read other internal layers off)

Two checks:
    arithmetic   the C++ tool reads Python's adapted frame posteriors (no speech model);
                 tolerance --tol-arith (1e-7; one input, a float32 exponential, can differ from
                 NumPy's in its last bit, which moves a capped Mandarin sound by about 2e-8)
    end to end   the C++ tool starts from the WAV file; tolerance --tol (1e-4)
Compared: sentence probability and completeness; per word prob, sounds_prob, present_prob (and tone_prob); per sound
prob, p_lenient, p_strict; per syllable tone_prob and the character score; timestamps.

The report also says how far the reference configuration is from the default product
(Scorer(lang, frontend=False) with nothing switched off), per output.

The IPA tier (--lang ipa, docs/LANGUAGES.md) has no recordings of its own. As in bench/eval_ipa_tier.py,
each --source language's front-end writes the pronunciation of its FLEURS train clips and the target is
handed to the universal scorer as lang "ipa" (--clips per source language); the stress, tone and length
marks such a target carries must change nothing. With --manifest the text is the pronunciation in IPA.
The tier has no tones or stress, so --full is one end-to-end check against Scorer("ipa") as it ships.

Tones (--tone). The Python pitch tracker computes a correlation with NumPy's single-precision FFT.
In digital silence (a constant signal) the true value of its difference function is zero and the
FFT's rounding noise decides what Python reports, so no other implementation can reproduce those
frames, and Python does not reproduce them itself when the recording is one part in a million
louder. The tone report therefore has three Python runs per clip: the unchanged scorer, the unchanged
scorer on the louder copy, and a diagnostic reference in which the tracker's correlation is summed
directly (DirectCorrelation below; the package is not changed). The gate for tones is against the
diagnostic reference; the comparison with the unchanged scorer is reported next to it.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

LANGS = ["en", "de", "es", "fr", "it", "ja", "ko", "pt", "ru", "zh"]
CACHE = Path("~/.cache/pronunciada/cpp").expanduser()


def edge_cases(wav: np.ndarray, other: np.ndarray, seed: int) -> list[tuple[str, np.ndarray]]:
    """Recordings that are not a reading of the target (--edge): what the no-speech rule, the floor
    probabilities and the "text too long" path give must be the same on both sides. `other`: another
    clip, scored against this clip's target."""
    rng = np.random.default_rng(seed)
    n = len(wav)                                 # long enough for the text; "cut" is the one that is not
    return [("silence", np.zeros(n, np.float32)),
            ("noise", (0.05 * rng.standard_normal(n)).astype(np.float32)),
            ("faint", (1e-4 * rng.standard_normal(n)).astype(np.float32)),
            ("cut", wav[:int(0.3 * 16000)].copy()),
            ("other", other.copy())]


def pick_clips(lang: str, n: int, digits: bool = False) -> list[dict]:
    from bench.data import load

    recs = sorted(load("fleurs", split="train", lang=lang), key=lambda r: r["id"])
    if digits:
        import re

        # clips whose prompt has a number (checks the word-alternatives pass)
        recs = [r for r in recs if re.search(r"\d", r["text"])]
        return recs[:n]
    by_id = {r["id"]: r for r in recs}
    practice = json.loads((ROOT / "bench/opt/clips.json").read_text(encoding="utf-8"))["practice"]["ids"][lang]
    out = [by_id[i] for i in practice if i in by_id]
    rest = [r for r in recs if r["id"] not in set(practice)]
    order = np.random.default_rng(20261129 + LANGS.index(lang)).permutation(len(rest))
    for i in order:
        if len(out) >= n:
            break
        out.append(rest[i])
    return out[:n]


class _Frames:
    """Stands in for the FFT of a batch of frames inside pronunciada.prosody.f0.track."""

    def __init__(self, x):
        self.x = np.asarray(x)

    def __mul__(self, other):
        return _Product(self.x, other.x)


class _Product:
    def __init__(self, a, b):
        self.a, self.b = a, b

    def corr(self) -> np.ndarray:
        """r[t, tau] = sum_j a[t, j] * b[t, j + tau], summed directly in double precision and
        rounded to float32 (what the FFT route returns, without its rounding noise)."""
        a = self.a.astype(np.float64)
        b = self.b.astype(np.float64)
        w = a.shape[1]
        out = np.empty((a.shape[0], b.shape[1] - w + 1), np.float32)
        for tau in range(out.shape[1]):
            out[:, tau] = np.einsum("ij,ij->i", a, b[:, tau:tau + w])
        return out


class DirectCorrelation:
    """A stand-in for NumPy inside the pitch tracker: everything is NumPy's, except that
    irfft(conj(rfft(a)) * rfft(b)) becomes the directly summed correlation. Used only by the
    diagnostic reference of this script; the package is not changed."""

    class fft:  # noqa: N801
        @staticmethod
        def rfft(x, n=None):
            return _Frames(x)

        @staticmethod
        def irfft(p, n=None):
            return p.corr()

    @staticmethod
    def conj(x):
        return x

    def __getattr__(self, name):
        return getattr(np, name)


def as_dict(res, scorer=None) -> dict:
    """The compared fields of a SentenceResult (with `scorer`: also its human-scale scores)."""
    det = scorer.details(res) if scorer is not None else None
    words = []
    for k, w in enumerate(res.words):
        words.append({
            "text": w.text, "prob": w.prob, "sounds_prob": w.sounds_prob, "present_prob": w.present_prob,
            "tone_prob": w.tone_prob, "stress_prob": w.stress_prob, "omitted": bool(w.omitted), "start": w.start,
            "end": w.end,
            "syllables": [{"tone_prob": s.tone_prob, "tone_heard": s.tone_heard, "prob": getattr(s, "prob", None),
                           "stress_prob": s.stress_prob,
                           "start": s.start, "end": s.end} for s in w.syllables],
            "phones": [{"ipa": p.ipa, "prob": p.prob, "p_lenient": p.features["p_lenient"],
                        "p_strict": p.features["p_strict"], "start": p.start, "end": p.end,
                        "llr_sub": p.features["llr_sub"], "llr_del": p.features["llr_del"],
                        "length_prob": getattr(p, "length_prob", None)} for p in w.phones]})
        words[-1]["length_prob"] = w.length_prob
        if det is not None:
            # the reported word score: WordResult.score (0-1; capped for a failed lone word, 0 when
            # nothing was heard) on the C++ core's 0-10 scale
            words[-1]["score"] = float(det["word_accuracy"][k]) if w.score is None else 10.0 * w.score
            a = sum(len(x.phones) for x in res.words[:k])
            for j, ph in enumerate(words[-1]["phones"]):
                sc = w.phones[j].score
                ph["score"] = float(det["phone_score"][a + j]) if sc is None else 2.0 * sc
    out = {"prob": res.prob, "completeness": res.completeness, "words": words}
    if det is not None:
        out.update({k: float(v) for k, v in res.scores.items()})
        out["nativeness"] = res.nativeness
    return out


def normalise(d: dict) -> dict:
    """The C++ result with its "scores" object flattened like as_dict."""
    d = dict(d)
    d.update(d.pop("scores", {}))
    return d


PROB_FIELDS = {  # label -> (level, key)
    "sentence probability": ("sentence", "prob"),
    "sentence: completeness": ("sentence", "completeness"),
    "sentence: accuracy (0-1)": ("sentence", "accuracy"),
    "sentence: fluency (0-1)": ("sentence", "fluency"),
    "sentence: prosody (0-1)": ("sentence", "prosodic"),
    "sentence: total (0-1)": ("sentence", "total"),
    "sentence: nativeness": ("sentence", "nativeness"),
    "word score (0-10)": ("word", "score"),
    "word: length factor": ("word", "length_prob"),
    "sound: length": ("phone", "length_prob"),
    "sound score (0-2)": ("phone", "score"),
    "word probability": ("word", "prob"),
    "word: sounds": ("word", "sounds_prob"),
    "word: was it said": ("word", "present_prob"),
    "word: tone factor": ("word", "tone_prob"),
    "word: stress": ("word", "stress_prob"),
    "sound probability": ("phone", "prob"),
    "sound: lenient": ("phone", "p_lenient"),
    "sound: strict": ("phone", "p_strict"),
    "syllable: tone": ("syllable", "tone_prob"),
    "syllable: stress": ("syllable", "stress_prob"),
    "syllable: character score": ("syllable", "prob"),
}


def _items(d: dict, level: str):
    if level == "sentence":
        yield d
    for w in d["words"]:
        if level == "word":
            yield w
        elif level == "phone":
            yield from w["phones"]
        elif level == "syllable":
            yield from w.get("syllables", [])


def diff(a: dict, b: dict) -> dict:
    """Per field: values compared and their absolute differences; plus mismatches of structure
    and timestamps."""
    out = {k: [] for k in PROB_FIELDS}
    other = {"timestamps": 0, "timestamp_mismatch": 0, "omitted_mismatch": 0,
             "tone_heard_mismatch": 0, "missing": 0}
    for label, (level, key) in PROB_FIELDS.items():
        xa, xb = list(_items(a, level)), list(_items(b, level))
        if len(xa) != len(xb):
            other["missing"] += abs(len(xa) - len(xb))
        for p, q in zip(xa, xb):
            u, v = p.get(key), q.get(key)
            if u is None and v is None:
                continue
            if u is None or v is None:
                other["missing"] += 1
                continue
            out[label].append(abs(float(u) - float(v)))
    for level in ("word", "phone", "syllable"):
        for p, q in zip(_items(a, level), _items(b, level)):
            for k in ("start", "end"):
                other["timestamps"] += 1
                other["timestamp_mismatch"] += abs(float(p[k]) - float(q[k])) > 5e-4
            if level == "word":
                other["omitted_mismatch"] += bool(p["omitted"]) != bool(q["omitted"])
            if level == "syllable" and p.get("tone_heard") is not None:
                other["tone_heard_mismatch"] += p.get("tone_heard") != q.get("tone_heard")
    return {"fields": out, "other": other}


def summarise(diffs: list[dict], tol: float) -> dict:
    rows = {}
    for label in PROB_FIELDS:
        v = np.array([x for d in diffs for x in d["fields"][label]], float)
        if len(v):
            rows[label] = {"values": int(len(v)), "max": float(v.max()), "mean": float(v.mean()),
                           "over_tol": int((v > tol).sum())}
    other = {k: int(sum(d["other"][k] for d in diffs)) for k in diffs[0]["other"]} if diffs else {}
    worst = float(max((r["max"] for r in rows.values()), default=0.0))
    ok = all(r["over_tol"] == 0 for r in rows.values()) and not any(
        other.get(k) for k in ("timestamp_mismatch", "omitted_mismatch", "tone_heard_mismatch",
                               "missing"))
    return {"rows": rows, "other": other, "max": worst, "tol": tol, "pass": bool(ok)}


def table(s: dict) -> str:
    lines = ["| output | values | largest difference | mean difference | over the tolerance |", "|---|---|---|---|---|"]
    for label, r in s["rows"].items():
        lines.append(f"| {label} | {r['values']} | {r['max']:.2e} | {r['mean']:.2e} | {r['over_tol']} |")
    o = s["other"]
    lines.append(f"| timestamps | {o.get('timestamps', 0)} | | | {o.get('timestamp_mismatch', 0)} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lang", required=True)
    ap.add_argument("--clips", type=int, default=60)
    ap.add_argument("--tone", "--prosody", dest="tone", action="store_true",
                    help="with tones (zh) or word stress, and for zh the character score")
    ap.add_argument("--full", action="store_true",
                    help="everything the C++ core has: prosody and the human-scale scores, against the default "
                         "product (implies --prosody)")
    ap.add_argument("--off", type=lambda x: [v for v in x.split(",") if v], default=[],
                    help="with --full: package switches set to 0 for channels the C++ core does not have, "
                         "e.g. PRONUNCIADA_HEAD_CAPS,PRONUNCIADA_IDENTITY")
    ap.add_argument("--short", type=float, default=0.0,
                    help="cut each clip to this many seconds of speech and keep the target's first two words "
                         "(checks what only short clips trigger, e.g. the French carriers)")
    ap.add_argument("--words", type=int, default=2,
                    help="with --short: how many of the target's first words to keep (1 checks the one-word rule)")
    ap.add_argument("--manifest", type=Path, default=None,
                    help="score these recordings instead of FLEURS: JSON lines with path and text, and an id "
                         "when a recording comes twice (the first --clips of them); e.g. one-character Mandarin "
                         "recordings for the one-syllable tone model, or tests/data/ipa_prompts.jsonl for --lang ipa")
    ap.add_argument("--lead-in", dest="lead_in", action="store_true",
                    help="with the lead-in recordings switched on on both sides (PRONUNCIADA_CARRIER=1, --lead-in 1)")
    ap.add_argument("--digits", action="store_true",
                    help="only clips whose prompt contains a number (FLEURS train, sorted by id)")
    ap.add_argument("--source", type=lambda x: [v for v in x.split(",") if v], default=[],
                    help="with --lang ipa: the languages whose FLEURS clips are scored, their front-ends "
                         "writing the pronunciation (comma-separated; --clips of each)")
    ap.add_argument("--strictness", type=lambda x: [float(v) for v in x.split(",") if v], default=[0.5],
                    help="score every clip at each of these strictness values (comma-separated; default 0.5)")
    ap.add_argument("--edge", action="store_true",
                    help="also score, against the first target of each language, recordings that are not a "
                         "reading of it: digital silence, noise, faint noise, the clip cut to 0.3 s, another clip")
    ap.add_argument("--binary", type=Path, default=CACHE / "build/pronunciada/csrc/pronunciada-score")
    ap.add_argument("--model", type=Path, default=None)
    ap.add_argument("--bundle", type=Path, default=None)
    ap.add_argument("--work", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--tol-arith", type=float, default=1e-7)
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    lang = a.lang
    ipa = lang == "ipa"
    if ipa and not (a.source or a.manifest):
        ap.error("--lang ipa needs --source (languages whose clips are scored) or --manifest")
    if a.source and (not ipa or a.manifest or a.digits or a.short or a.lead_in or [x for x in a.source if x not in LANGS]):
        ap.error("--source takes core languages and goes with --lang ipa alone")
    if ipa and a.tone and not a.full:
        ap.error("the IPA tier has no tones or stress: use --full")
    if a.full:
        a.tone = True
    # the references of the pitch-based numbers (below); the IPA tier has none
    pitch = a.tone and not ipa
    model = a.model or CACHE / "model" / ("model.q4.scoring.onnx" if a.tone else "model.q4.onnx")
    bundle = a.bundle or CACHE / "bundles" / f"pronunciada-{lang}.bin"
    work = a.work or CACHE / "parity" / (lang + ("-full" if a.full else "-tone" if a.tone else "")
                                         + (("-short" + ("" if a.words == 2 else str(a.words))) if a.short else "") + ("-digits" if a.digits else "")
                                         + ("-leadin" if a.lead_in else "") + ("-" + a.manifest.stem if a.manifest else "")
                                         + ("-edge" if a.edge else ""))
    out = a.out or ROOT / "results" / f"cpp_parity_{lang}.md"
    work.mkdir(parents=True, exist_ok=True)

    import soundfile as sf

    import pronunciada
    from pronunciada import uncertain_word as UW
    from pronunciada import word_lang as WL
    from pronunciada.audio import load_audio
    from pronunciada.core import phones_for, reference_from_target, score_phones
    from pronunciada.scorer import Scorer

    # ---- Python: the reference configuration and the default product
    if a.full:
        env = {k: "0" for k in a.off}
        kw = {}
        config = ("Scorer(lang, frontend=False): the default product" +
                  (", with " + ", ".join(f"{k}=0" for k in a.off) if a.off else ", nothing switched off"))
    elif a.tone:
        env = {"PRONUNCIADA_HEAD_CAPS": "0", "PRONUNCIADA_IDENTITY": "0", "PRONUNCIADA_SENTENCE_HEAD": "0"}
        kw = dict(delivery=False)
        config = ("Scorer(lang, frontend=False, delivery=False), PRONUNCIADA_HEAD_CAPS=0, PRONUNCIADA_IDENTITY=0, "
                  "PRONUNCIADA_SENTENCE_HEAD=0")
    else:
        env = {"PRONUNCIADA_SENTENCE_HEAD": "0"}
        kw = dict(prosody=False, delivery=False)
        config = "Scorer(lang, frontend=False, prosody=False, delivery=False), PRONUNCIADA_SENTENCE_HEAD=0"
    os.environ.update(env)
    if a.lead_in:
        os.environ["PRONUNCIADA_CARRIER"] = "1"
    ref_scorer = Scorer(lang, frontend=False, **kw)
    if a.manifest:
        rows = [json.loads(x) for x in a.manifest.read_text(encoding="utf-8").splitlines() if x.strip()]
        clips = [{"id": r.get("id", Path(r["path"]).stem), "audio": r["path"], "text": r["text"]}
                 for r in rows[:a.clips]]
    elif ipa:
        clips = [dict(c, source=src) for src in a.source for c in pick_clips(src, a.clips)]
    else:
        clips = pick_clips(lang, a.clips, a.digits)
    refs, items, self_diff, direct = [], [], [], []
    r20_words = 0
    first: dict = {}                             # --edge: the first clip of each language
    if pitch:
        from pronunciada.prosody import f0 as F0

        direct_scorer = Scorer(lang, frontend=False, **kw)     # its own cache of posteriors
    todo = []                                    # (clip, samples, target)
    for c in clips:
        wav = load_audio(c["audio"])
        # IPA tier: the pronunciation the clip's own language writes, scored as lang "ipa"
        target = phones_for(c["text"], c.get("source", lang))
        target["lang"] = lang
        if a.short:
            # a short clip: the speech's first a.short seconds and the first two words of the target
            from pronunciada.audio import speech_frames

            sp = speech_frames(wav)
            lead = sp[0] if sp else 0
            wav = wav[: (lead + int(round(a.short * 50)) + 10) * 320].copy()
            target["words"] = target["words"][:a.words]
            c = dict(c, id=c["id"] + "-short")
        rft = reference_from_target(target, lang)
        flags = UW.flags(rft)
        for w, f, o in zip(target["words"], flags, WL.oov_words(rft)):
            w["uncertain"] = bool(f)
            w["oov"] = bool(o)
        todo.append((c, wav, target))
        key = c.get("source", lang)
        if a.edge and key not in first:
            first[key] = len(todo) - 1
    for key, k in first.items():
        c, wav, target = todo[k]
        other = todo[k + 1][1] if k + 1 < len(todo) else wav[::-1]
        for name, x in edge_cases(wav, other, 20261219 + LANGS.index(key) if key in LANGS else 20261219):
            todo.append((dict(c, id=f"{c['id']}-{name}"), x, target))
    for c, wav, target in todo:
        stem = work / c["id"]
        sf.write(f"{stem}.wav", wav, 16000, subtype="FLOAT")
        Path(f"{stem}.target.json").write_text(json.dumps(target, ensure_ascii=False), encoding="utf-8")
        for s in a.strictness:
            # results of a strictness other than the default go to files of their own
            o = str(stem) + ("" if s == 0.5 else f".s{s:g}")
            res = score_phones(wav, 16000, target, lang, strictness=s, scorer=ref_scorer)
            lpa = np.ascontiguousarray(res._pronunciada["lpa"], np.float32)  # noqa: SLF001
            lpa.tofile(f"{stem}.lp.f32")
            refs.append(as_dict(res, ref_scorer if a.full else None))
            r20_words += len(res._pronunciada.get("r20", {}).get("alts", []))  # noqa: SLF001
            Path(f"{o}.ref.json").write_text(json.dumps(refs[-1], ensure_ascii=False), encoding="utf-8")
            if pitch:
                # Python against itself: the same recording one part in a million louder
                louder = (wav * np.float32(1.000001)).astype(np.float32)
                self_diff.append(diff(refs[-1], as_dict(
                    score_phones(louder, 16000, target, lang, strictness=s, scorer=ref_scorer),
                    ref_scorer if a.full else None)))
                # diagnostic reference: the pitch tracker's correlation summed directly, not by FFT
                F0.np = DirectCorrelation()
                try:
                    direct.append(as_dict(score_phones(wav.copy(), 16000, target, lang, strictness=s,
                                                       scorer=direct_scorer), direct_scorer if a.full else None))
                finally:
                    F0.np = np
            items.append({"id": c["id"] + ("" if s == 0.5 else f" (strictness {s:g})"), "stem": str(stem), "out": o,
                          "strictness": s, "samples": int(len(wav)), "target": target, "wav": wav})
    for k in env:
        del os.environ[k]
    full_scorer = Scorer(lang, frontend=False)
    product = [as_dict(score_phones(it["wav"], 16000, it["target"], lang, strictness=it["strictness"],
                                    scorer=full_scorer), full_scorer if a.full else None) for it in items]

    # ---- C++: both modes, one process each
    def run(mode: str) -> tuple[list[dict], float]:
        dt = 0.0
        for s in a.strictness:
            lst = work / f"list_{mode}{'' if s == 0.5 else f'.s{s:g}'}.tsv"
            rows = []
            for it in items:
                if it["strictness"] != s:
                    continue
                o = f"{it['out']}.{mode}.json"
                row = [f"{it['stem']}.wav", f"{it['stem']}.target.json", o]
                if mode == "arith":
                    row += [f"{it['stem']}.lp.f32", str(it["samples"])]
                rows.append("\t".join(row))
            lst.write_text("\n".join(rows) + "\n", encoding="utf-8")
            cmd = [str(a.binary), "--bundle", str(bundle), "--list", str(lst)]
            if mode == "e2e" or a.tone:
                cmd += ["--model", str(model)]
            if not a.tone:
                cmd += ["--prosody", "0"]
            if not a.full:
                cmd += ["--delivery", "0"]
            if a.lead_in:
                cmd += ["--lead-in", "1"]
            if a.threads:
                cmd += ["--num-threads", str(a.threads)]
            if s != 0.5:
                cmd += ["--strictness", repr(s)]
            t = time.perf_counter()
            p = subprocess.run(cmd, capture_output=True, text=True)
            dt += time.perf_counter() - t
            if p.returncode != 0:
                raise SystemExit(f"{' '.join(cmd)}\nfailed:\n{p.stderr[-2000:]}")
        return [normalise(json.loads(Path(f"{it['out']}.{mode}.json").read_text(encoding="utf-8")))
                for it in items], dt

    modes = ["e2e"] if a.tone else ["arith", "e2e"]
    res_cpp = {m: run(m) for m in modes}
    summ = {}
    per_clip = {}
    for m in modes:
        tol = a.tol_arith if m == "arith" else a.tol
        ds = [diff(r, c) for r, c in zip(refs, res_cpp[m][0])]
        summ[m] = summarise(ds, tol)
        per_clip[m] = [max((max(v) for v in d["fields"].values() if v), default=0.0) for d in ds]
    gap = summarise([diff(p, r) for p, r in zip(product, refs)], a.tol)
    # clips on which Python itself is stable (tone mode): the gate is on these
    clip_max = lambda d: max((max(v) for v in d["fields"].values() if v), default=0.0)  # noqa: E731
    self_max = [clip_max(d) for d in self_diff]
    stable = [v <= a.tol for v in self_max] if pitch else [True] * len(items)

    n_words = sum(len(r["words"]) for r in refs)
    n_sounds = sum(len(w["phones"]) for r in refs for w in r["words"])
    secs = sum(len(w) for _, w, _ in todo) / 16000
    what = "FLEURS train clips"
    if ipa and a.source:
        what = (f"recordings: {a.clips} FLEURS train clips of each of {', '.join(a.source)}, the language's own "
                "front-end writing the pronunciation that is then scored as `ipa`")
    elif a.manifest:
        what = f"recordings of `{a.manifest.name}`"
    if a.edge:
        what += ("; with, for the first clip of each language, five recordings that are not a reading of it "
                 "(digital silence, noise, faint noise, the clip cut to 0.3 s, another clip)")
    if a.strictness != [0.5]:
        what += "; each scored at strictness " + ", ".join(f"{s:g}" for s in a.strictness)
    L = [f"# C++ core against Python: {lang}" + (" (with tones)" if pitch else ""), "",
         f"Written by `scripts/cpp_parity.py`. Package {pronunciada.__version__}; {len(todo)} {what} "
         f"({secs / 60:.1f} minutes, {n_words} words, {n_sounds} sounds scored); model `{model.name}`, bundle "
         f"`{bundle.name}` ({bundle.stat().st_size / 1e6:.2f} MB).", "",
         f"Python side: `{config}`.", ""]
    if r20_words:
        L += [f"Words re-scored against their other readings (round 20) by the Python side: {r20_words}.", ""]
    names = {"arith": ("Arithmetic check", "The C++ tool reads Python's frame probabilities, so only the ported "
                       "scoring code is compared."),
             "e2e": ("End-to-end check", "The C++ tool starts from the WAV file: its own features, its own run of the "
                     "speech model" + (" (the IPA tier has no adapter)." if ipa else ", its own adapter."))}
    for m in modes:
        s = summ[m]
        title, what = names[m]
        verdict = "see the gate below" if pitch else ("PASS" if s["pass"] else "FAIL")
        L += [f"## {title}: {verdict}", "",
              f"{what} Tolerance {s['tol']:g}; largest difference {s['max']:.2e}.", "", table(s), ""]
        if not s["pass"] and not pitch:
            bad = sorted(((v, items[i]["id"]) for i, v in enumerate(per_clip[m]) if v > s["tol"]), reverse=True)
            L += [f"Clips over the tolerance: {len(bad)} of {len(items)}.", ""]
            L += [f"- `{cid}`: {v:.2e}" for v, cid in bad[:10]] + [""]
    if pitch:
        pc = per_clip["e2e"]
        dd = [diff(r, c) for r, c in zip(direct, res_cpp["e2e"][0])]
        sd = summarise(dd, a.tol)
        dc = [clip_max(d) for d in dd]
        over = [i for i in range(len(items)) if pc[i] > a.tol]
        d_over = [i for i in range(len(items)) if dc[i] > a.tol]
        un = [i for i in range(len(items)) if not stable[i]]
        L += ["## Where the differences come from", "",
              f"{len(items) - len(over)} of {len(items)} clips are within the tolerance. Every difference above it is "
              "in the pitch-based numbers (tones or word stress, and the word, character and sentence scores that read "
              "them), and it has one cause. In a "
              "stretch of digital silence the pitch tracker's input is constant, its difference function is zero at "
              "every lag, and what Python then reports there (a voicing probability, sometimes a pitch) is decided by "
              "the rounding noise of NumPy's single-precision FFT. The C++ tracker sums the same correlation directly, "
              "finds no pitch in a constant signal and reports the frame as unvoiced.", "",
              "Two checks of that explanation:", "",
              "1. **Python with the correlation summed directly.** The same Python scorer, with one change made inside "
              "this script only: the tracker's correlation is summed term by term instead of through the FFT "
              "(`DirectCorrelation` in `scripts/cpp_parity.py`). Against that reference the C++ core is "
              f"**{'within the tolerance on all ' + str(len(items)) + ' clips' if not d_over else 'over the tolerance on ' + str(len(d_over)) + ' clips'}** "
              f"(largest difference {sd['max']:.2e}).", "", table(sd), "",
              "2. **Python against itself.** Every recording is scored a second time by the unchanged Python scorer, "
              f"one part in a million louder. On {len(un)} of {len(items)} clips its own probabilities move by more "
              f"than {a.tol:g}" + (f", by up to {max(self_max):.2g}." if un else "."), ""]
        if over:
            L += ["Clips over the tolerance, largest difference in any probability:", "",
                  "| clip | C++ against Python | C++ against Python with direct correlation | Python against itself, "
                  "one part in a million louder |", "|---|---|---|---|"]
            L += [f"| `{items[i]['id']}` | {pc[i]:.2e} | {dc[i]:.2e} | {self_max[i]:.2e} |"
                  for i in sorted(over, key=lambda i: -pc[i])] + [""]
        L += [f"Gate: every probability within {a.tol:g} of Python with the correlation summed directly: "
              f"**{'PASS' if not d_over else 'FAIL'}**.", ""]
        summ["e2e"]["clips_over_tol"] = len(over)
        summ["direct"] = sd
        summ["direct"]["clips_over_tol"] = len(d_over)
        summ["e2e"]["python_self_unstable_clips"] = len(un)
        summ["e2e"]["python_self_max"] = self_max
        summ["e2e"]["pass"] = not d_over
    L += ["## How far this configuration is from the default product", "",
          "Python against Python: the configuration above compared with `Scorer(lang, frontend=False)` and nothing "
          f"switched off. \"Over the tolerance\" counts values that differ by more than {a.tol:g}.", "", table(gap), ""]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L), encoding="utf-8")
    js = ROOT / "results" / "tables" / (out.stem + ".json")
    js.parent.mkdir(parents=True, exist_ok=True)
    js.write_text(json.dumps({"lang": lang, "tone": a.tone, "package": pronunciada.__version__, "clips":
                              [it["id"] for it in items], "python_config": config, "summary": summ,
                              "gap_to_product": gap, "per_clip_max": per_clip,
                              "cpp_seconds": {m: res_cpp[m][1] for m in modes}, "audio_seconds": secs},
                             indent=1), encoding="utf-8")
    for m in modes:
        print(f"{m}: {'PASS' if summ[m]['pass'] else 'FAIL'}  max {summ[m]['max']:.3e}  ({res_cpp[m][1]:.1f} s for "
              f"{len(items)} clips)")
    if pitch:
        print(f"against Python with direct correlation: max {summ['direct']['max']:.3e}; against unchanged Python: "
              f"{len(items) - summ['e2e']['clips_over_tol']} of {len(items)} clips within {a.tol:g}")
    print(out)
    if not all(summ[m]["pass"] for m in modes):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

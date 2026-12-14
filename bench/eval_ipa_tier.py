"""The IPA tier measured on the ten core languages (results/ipa_tier.md).

    python -m bench.eval_ipa_tier fetch
    python -m bench.eval_ipa_tier run   [--workers 4]
    python -m bench.eval_ipa_tier report

lang="ipa" has no language of its own to be tested on, so it is measured where the answer is
known: each core language's own front-end writes the pronunciation, and the universal scorer
(Scorer("ipa"): no adapter, no native statistics, no per-language calibration) scores it. That is
the tier given a careful transcription; a transcription written by hand or by another tool will
do worse.

Native FLEURS test speech (the first 60 of the fetched clips, at most 30 s each) is scored against
the correct reference and against references with two planted errors (bench.corrupt, as
bench.eval_languages). Conditions:

  ipa   the language's own front-end, universal models
  core  the shipped scorer
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np

KINDS = ("phone_sub_near", "phone_sub_far", "phone_del", "phone_ins", "word_swap")
PHONE_KINDS = ("phone_sub_near", "phone_sub_far", "phone_ins", "word_swap")
URL = "https://huggingface.co/api/datasets/google/fleurs/parquet/{config}/test/0.parquet"
# language -> FLEURS config
CORE = {"en": "en_us", "zh": "cmn_hans_cn", "ja": "ja_jp", "es": "es_419", "fr": "fr_fr", "de": "de_de",
        "it": "it_it", "pt": "pt_br", "ru": "ru_ru", "ko": "ko_kr"}
ALL = list(CORE)


def root() -> Path:
    from bench.data.common import cache_root

    d = cache_root() / "ipa_tier"
    d.mkdir(parents=True, exist_ok=True)
    return d


def fetch(lang: str, n: int) -> int:
    from bench.data.common import decode_audio, open_remote_parquet, write_flac

    d = root() / "audio" / lang
    man = d / "manifest.json"
    if man.exists():
        return len(json.loads(man.read_text()))
    d.mkdir(parents=True, exist_ok=True)
    pf = open_remote_parquet(URL.format(config=CORE[lang]))
    recs, seen = [], set()
    # rows come sorted by sentence; batches keep memory small (a row group is the whole file)
    for batch in pf.iter_batches(batch_size=16, columns=["id", "num_samples", "audio", "raw_transcription"]):
        for r in batch.to_pylist():
            if r["num_samples"] / 16000 > 30.0 or r["id"] in seen:      # one speaker per sentence
                continue
            seen.add(r["id"])
            stem = r["audio"]["path"].rsplit("/", 1)[-1].rsplit(".", 1)[0]
            x, sr = decode_audio(r["audio"]["bytes"])
            dur = write_flac(d / f"{stem}.flac", x, sr)
            recs.append({"id": f"{lang}-{stem}", "audio": str(d / f"{stem}.flac"),
                         "text": r["raw_transcription"], "dur": dur})
            if len(recs) >= n:
                break
        if len(recs) >= n:
            break
    man.write_text(json.dumps(recs, ensure_ascii=False))
    return len(recs)


def _fetch_job(a):
    try:
        return a[0], fetch(*a)
    except Exception as e:  # noqa: BLE001
        return a[0], f"{type(e).__name__}: {e}"


_S: dict = {}


def _scorer(kind: str, lang: str):
    from pronunciada.scorer import Scorer

    key = lang if kind == "core" else "ipa"
    if key not in _S:
        _S[key] = Scorer(key, threads=1, frontend=kind == "core")
    return _S[key]


def _pack(res) -> dict:
    c = res._pronunciada  # noqa: SLF001
    return {"p": np.array([p.prob for w in res.words for p in w.phones], np.float32),
            "w": np.array([w.prob for w in res.words], np.float32),
            "om": np.array([w.omitted for w in res.words], bool),
            "s": float(res.prob), "total": float(res.scores.get("total", np.nan)),
            "zl": np.asarray(c["s_zl"], np.float32), "zs": np.asarray(c["s_zs"], np.float32)}


def run_lang(lang: str, cond: str, n: int = 60) -> dict:
    """{utt id: {"clean": pack, "cor": {kind: pack + labels}, "warnings": [...]}}"""
    import copy

    from bench.corrupt import Inventory, NotApplicable, corrupt
    from bench.pipeline.common import stable_seed

    out_path = root() / f"{lang}.{cond}.pkl"
    if out_path.exists():
        return pickle.loads(out_path.read_bytes())
    recs = json.loads((root() / "audio" / lang / "manifest.json").read_text())[:n]
    sc = _scorer(cond, lang)
    from pronunciada.text import get_g2p, prepare_text

    g = get_g2p(lang)
    g2p = lambda t: g(prepare_text(t, lang))  # noqa: E731
    refs = {}
    for r in recs:
        try:
            ref = copy.deepcopy(g2p(r["text"]))
        except ValueError:
            continue
        if cond != "core":
            ref.lang = "ipa"
        refs[r["id"]] = ref
    inv = Inventory.from_references(refs.values())
    out = {}
    for r in recs:
        ref = refs.get(r["id"])
        if ref is None:
            continue
        t = time.perf_counter()
        res = sc.score(r["audio"], ref)
        o = {"clean": _pack(res), "ms": (time.perf_counter() - t) * 1e3, "warnings": list(ref.warnings),
             "n_words": len(ref.words), "cor": {}}
        for kind in KINDS:
            try:
                cor = corrupt(ref, [kind], inv, n_errors=2, seed=stable_seed(r["id"], kind, "ipa-tier-v1"),
                              strict=False)
            except NotApplicable:
                continue
            if not cor.errors:
                continue
            d = _pack(sc.score(r["audio"], cor.ref))
            d["phone_wrong"] = np.asarray(cor.phone_wrong, bool)
            d["word_wrong"] = np.asarray(cor.word_wrong, bool)
            o["cor"][kind] = d
        out[r["id"]] = o
    out_path.write_bytes(pickle.dumps(out))
    return out


def _run_job(a):
    t = time.time()
    try:
        n = len(run_lang(*a))
        return (*a[:2], n, time.time() - t)
    except Exception as e:  # noqa: BLE001
        import traceback

        return (*a[:2], f"{type(e).__name__}: {e}\n{traceback.format_exc()[-600:]}", time.time() - t)


# ----------------------------------------------------------------------------- metrics

def metrics(data: dict) -> dict:
    from bench.metrics import roc_auc

    nat_p = np.concatenate([o["clean"]["p"] for o in data.values()])
    nat_w = np.concatenate([o["clean"]["w"] for o in data.values()])
    nat_s = np.array([o["clean"]["s"] for o in data.values()])
    m = {"utts": len(data), "native_sounds": float(np.mean(nat_p >= 0.5)), "native_words": float(np.mean(nat_w >= 0.5)),
         "native_sentences": float(np.mean(nat_s >= 0.5)), "native_total": float(np.nanmedian([o["clean"]["total"] for o in data.values()])),
         "native_omitted": float(np.mean(np.concatenate([o["clean"]["om"] for o in data.values()]))),
         "no_pron": float(np.mean([sum(w.startswith("no_pron") for w in o["warnings"]) > 0 for o in data.values()])),
         "ms": float(np.median([o["ms"] for o in data.values()]))}
    yp, sp, yw, sw, low = [], [], [], [], []
    for o in data.values():
        for kind, d in o["cor"].items():
            if kind in PHONE_KINDS:
                yp.append(d["phone_wrong"])
                sp.append(1 - d["p"])
            yw.append(d["word_wrong"])
            sw.append(1 - d["w"])
            if d["word_wrong"].any():
                low.append(bool(d["word_wrong"][int(np.argmin(d["w"]))]))
    yp, sp, yw, sw = (np.concatenate(x) for x in (yp, sp, yw, sw))
    m["sound_auc"] = float(roc_auc(yp, sp))
    m["word_auc"] = float(roc_auc(yw, sw))
    m["sound_hit5"] = float(np.mean(sp[yp] > np.quantile(1 - nat_p, 0.95)))
    m["word_hit5"] = float(np.mean(sw[yw] > np.quantile(1 - nat_w, 0.95)))
    m["wrong_words_pass"] = float(np.mean(sw[yw] <= 0.5))
    m["lowest_word"] = float(np.mean(low))
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("fetch", "run", "report"))
    ap.add_argument("--langs", nargs="*", default=ALL)
    ap.add_argument("--n", type=int, default=120, help="clips per language (fetch); run uses the first 60 unless given")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "run" and a.n == 120:
        a.n = 60
    from concurrent.futures import ProcessPoolExecutor

    if a.cmd == "fetch":
        with ProcessPoolExecutor(a.workers) as ex:
            for lang, n in ex.map(_fetch_job, [(x, a.n) for x in a.langs]):
                print(lang, n, flush=True)
    elif a.cmd == "run":
        jobs = [(x, c, a.n) for x in a.langs for c in ("ipa", "core")]
        with ProcessPoolExecutor(a.workers) as ex:
            for r in ex.map(_run_job, jobs):
                print(*r, flush=True)
    else:
        report()


def report() -> None:
    from pronunciada.languages import NAMES

    R = {}
    for p in sorted(root().glob("*.pkl")):
        lang, cond = p.name.split(".")[:2]
        R.setdefault(lang, {})[cond] = metrics(pickle.loads(p.read_bytes()))
    here = Path(__file__).resolve().parents[1]
    (here / "results" / "tables" / "ipa_tier.json").write_text(json.dumps(R, indent=1, sort_keys=True) + "\n")
    f = lambda x: f"{x:.3f}"  # noqa: E731
    cols = ("native_sounds", "native_words", "native_sentences", "sound_auc", "word_auc", "word_hit5", "lowest_word")
    L = [open(here / "results" / "ipa_tier.head.md", encoding="utf-8").read().rstrip(), "",
         "| language | scorer | clips | native sounds | native words | native sentences | sound AUC | word AUC "
         "| word hit @ 5 % | lowest word |", "|---|---|---|---|---|---|---|---|---|---|"]
    for lang in CORE:
        for cond, label in (("core", "core"), ("ipa", "IPA tier")):
            m = R.get(lang, {}).get(cond)
            if m:
                L.append(f"| {NAMES[lang]} ({lang}) | {label} | {m['utts']} | " + " | ".join(f(m[c]) for c in cols) + " |")
    (here / "results" / "ipa_tier.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[-21:]))


if __name__ == "__main__":
    main()

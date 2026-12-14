"""The two tiers of language support (docs/LANGUAGES.md): core and IPA."""
import json
import os

import numpy as np
import pytest

from pronunciada.text import base as B
from pronunciada.text import generic as G
from pronunciada.text.base import normalize_lang, tier

def _show(ref):
    return " | ".join(
        "-".join(" ".join(p.ipa + ("*" if p.is_nucleus else "") for p in ref.phones[slice(*s.phones)])
                 for s in ref.syllables[slice(*w.syllables)]) for w in ref.words)


# ----------------------------------------------------------------------------- codes

def test_region_falls_back_to_the_language():
    assert normalize_lang("es-ES") == "es" and normalize_lang("en_AU") == "en"
    assert normalize_lang("pt-PT") == "pt" and normalize_lang("fr-CA") == "fr" and normalize_lang("de-AT") == "de"
    assert normalize_lang(" EN-us ") == "en" and normalize_lang("zh-TW") == "zh"
    for code in ("zh-HK", "yue", "yue-Hant-HK", "xx", "", "-", "e", "english-us-x"):
        if code == "english-us-x":
            assert normalize_lang(code) == "en"
            continue
        with pytest.raises(ValueError):
            normalize_lang(code)
    with pytest.raises(ValueError, match="Cantonese"):
        normalize_lang("zh-HK")
    with pytest.raises(ValueError):
        normalize_lang(None)


def test_tiers_and_listing():
    from pronunciada.languages import languages

    assert tier("en") == "core" and tier("ipa") == "ipa" and tier("und") == "ipa"
    L = languages()
    assert [x["code"] for x in L[:10]] == list(B.LANGS) and all(x["tier"] == "core" for x in L[:10])
    assert L[-1]["code"] == "ipa" and L[-1]["ready"] is True
    assert len(languages("core")) == 10 and [x["code"] for x in languages("ipa")] == ["ipa"]
    json.dumps(L)
    # no alias of one language is a code or alias of another
    seen = {}
    for x in L:
        for a in x["aliases"]:
            assert seen.setdefault(a, x["code"]) == x["code"], a


# ----------------------------------------------------------------------------- IPA

@pytest.mark.parametrize("ipa,want", [
    ("ˈɦɑloː ˈʋeːrəlt", "ɦ ɑ*-l oː* | ʋ eː*-r ə* l t"),
    ("/bɔ̃.ʒuʁ/", "b ɔ̃*-ʒ u* ʁ"),
    ("[t͡ʃaɪ̯]", "tʃ aɪ*"),
    ("ˈnaɪ.ɪŋ", "n aɪ*-ɪ* ŋ"),                      # the writer's syllables make "aɪ" one sound
    ("əˈbaʊt", "ə*-b aʊ* t"),                       # so does a stress mark
    ("baʊt", "b a*-ʊ* t"),                          # no tie, no mark, no dot: two vowels
    ("stɹɛŋkθs", "s t ɹ ɛ* ŋ k θ s"),
    ("pst vl̩k", "p s* t | v l̩* k"),                 # no vowel: the most sonorous sound carries it
    ("ma˥ ma˧˥", "m a* | m a*"),                    # tone letters are not sounds
    ("a:  aːː", "aː* | aː*"),
    ("ʧ ʤ ɡ ɚ", "tʃ* | dʒ* | g* | ə˞*"),
    ("ia̯ i̯a", "ia* | ia*"),
    ("ɛkstɹə", "ɛ* k s-t ɹ ə*"),                   # consonants join the next vowel while sonority rises
])
def test_ipa_words_sounds_and_syllables(ipa, want):
    ref = G.reference_from_ipa(ipa)
    ref.validate()
    assert _show(ref) == want and not ref.warnings


def test_ipa_stress_text_and_optional_sounds():
    ref = G.reference_from_ipa("ˈhɛl.oʊ wɜːld", "en", "Hello, world!", stress=True)
    assert [w.text for w in ref.words] == ["Hello,", "world!"] and ref.text == "Hello, world!"
    assert [s.stress for s in ref.syllables] == [1, 0, None]
    assert all(s.stress is None for s in G.reference_from_ipa("ˈhɛl.oʊ").syllables)
    assert [s.stress for s in G.reference_from_ipa("ˌɪn.fɚˈmeɪ.ʃən", stress=True).syllables] == [2, 0, 1, 0]
    ref = G.reference_from_ipa("ˈhɛloʊ wɜːld", text="hello")
    assert [w.text for w in ref.words] == ["ˈhɛloʊ", "wɜːld"] and ref.warnings == ["text_words:1!=ipa_words:2"]
    ref = G.reference_from_ipa("lɛt(ə)r")
    assert [(p.ipa, [a for a, _ in p.alts]) for p in ref.phones] == [("l", []), ("ɛ", []), ("t", []), ("ə", [""]), ("r", [])]


def test_ipa_reports_what_it_cannot_use():
    ref = G.reference_from_ipa("ka 3 ¤a")
    assert _show(ref) == "k a* | a*" and ref.warnings == ["no_pron:3", "ipa_dropped:3", "ipa_dropped:¤"]
    for bad in ("", "   ", "ˈ", "...", "こんにちは", "😀", "123", "/ /"):
        with pytest.raises(ValueError, match="no scorable sounds"):
            G.reference_from_ipa(bad)
    with pytest.raises(TypeError):
        G.reference_from_ipa(None)
    with pytest.raises(ValueError, match="too long to be a word"):
        G.reference_from_ipa("ta" * 60)
    # hostile input: marks with nothing to carry them, unbalanced brackets, ties at the edges
    for odd in ("ːːa", "͡a͡", "(a", "a)", "((a))", "a̯", "̯a", "ˈˈˌa..", "a.ˈ", "ʰa", "ã̃̃"):
        G.reference_from_ipa(odd).validate()


def test_phones_from_ipa_target():
    import pronunciada
    from pronunciada.core import reference_from_target

    t = pronunciada.phones_from_ipa("ɣudəˈmɔrɣə", "goedemorgen")
    assert t["lang"] == "ipa" and t["text"] == "goedemorgen" and t["words"][0]["text"] == "goedemorgen"
    assert t["words"][0]["syllables"][0]["stress"] is None
    json.dumps(t)
    reference_from_target(t).validate()
    t = pronunciada.phones_from_ipa("ˈnaɪ.ki", "Nike", lang="en-US")
    assert t["lang"] == "en" and [s["stress"] for s in t["words"][0]["syllables"]] == [1, 0]
    assert pronunciada.phones_from_ipa("bɔ̃ʒuʁ", lang="fr")["words"][0]["syllables"][0]["stress"] is None
    with pytest.raises(ValueError):
        pronunciada.phones_from_ipa("a", lang="xx")


# ----------------------------------------------------------------------------- scoring

@pytest.fixture(scope="module")
def clip():
    from pronunciada.audio import load_audio

    return load_audio(os.path.join(os.path.dirname(__file__), "..", "site", "samples", "fr-native.mp3"))


@pytest.mark.model
def test_ipa_tier_scores_and_shares_one_model(clip):
    import pronunciada
    from pronunciada.scorer import Scorer

    sc = Scorer("ipa", threads=1)
    said = "le pɔʁ sɔ̃ pɔʁtœʁ də la maladi ki ɛ ɑ̃sɥit tʁɑ̃smiz a lɔm paʁ le mustik"
    res = sc.score(clip, said)
    assert res.tier == "ipa" and res.lang == "ipa" and res.nativeness is None
    assert res.to_dict()["tier"] == "ipa" and pronunciada.SentenceResult.from_dict(res.to_dict()).tier == "ipa"
    assert len(res.words) == 16 and all(0.0 <= w.prob <= 1.0 for w in res.words)
    assert all(s.stress_prob is None and s.tone_prob is None for w in res.words for s in w.syllables)
    wrong = sc.score(clip, "ʃi zu tʃa gɔ mi nu kɛ ʒo fy vi ʃɔ̃ gy bœ zi ʒa nø")
    assert np.mean([w.prob for w in res.words]) > np.mean([w.prob for w in wrong.words]) + 0.3
    assert sc.rescore(res, 1.0).tier == "ipa"
    silent = sc.score(np.zeros(16000, np.float32), said)
    assert silent.prob < 0.05 and all(w.omitted for w in silent.words)
    # every IPA scorer shares one acoustic model
    other = Scorer("und", threads=1)
    assert other.am is sc.am and other.adapter is None and other.native is None
    # a core language scored from hand-written IPA uses that language's models
    t = pronunciada.phones_from_ipa(said, lang="fr")
    r = pronunciada.score_phones(clip, 16000, t, "fr", threads=1)
    assert r.tier == "core" and r.lang == "fr"
    with pytest.raises(ValueError, match="scorer language"):
        pronunciada.score_phones(clip, 16000, t, "ipa")


def test_server_answers_501_when_the_front_end_is_missing():
    from pronunciada.server import App, HTTPError

    class NoFrontEnd:
        def score(self, *a, **k):
            raise ImportError("No module named 'sudachipy'")

    app = App(scorer_factory=lambda lang: NoFrontEnd())
    import io

    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, np.zeros(1600, np.float32), 16000, format="WAV")
    with pytest.raises(HTTPError) as e:
        app.score(buf.getvalue(), "こんにちは", "ja", 0.5)
    assert e.value.status == 501 and "sudachipy" in e.value.message and "pronunciada[ja]" in e.value.message

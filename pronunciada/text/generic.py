"""Text front-end of the IPA tier (docs/LANGUAGES.md): the prompt IS the pronunciation, written in
IPA. Any language.

It has no per-language data: no lexicon, no adapter, no calibration (pronunciada.scorer uses the
universal models). ``reference_from_ipa`` is also what ``pronunciada.core.phones_from_ipa`` calls
to give a core language a hand-written pronunciation.
"""
from __future__ import annotations

import re
import unicodedata
from collections import OrderedDict

from ..types import Reference
from . import _eu_common as C
from .base import G2P
from .ipa import FOLD, MODIFIERS, VOWELS, is_valid, symbols

_JOIN = "͜͡‍"          # tie bars and the zero-width joiner
_NONSYL = "̯"                    # non-syllabic mark: the vowel is the glide of a diphthong
_STRESS = {"ˈ": 1, "ˌ": 2}
# symbols outside the model's inventory that have a close neighbour inside it
_EXTRA = {"ᵻ": "ɨ", "ᵿ": "ʊ", "ɫ": "l", ":": "ː", "ʴ": "˞", "ᵊ": "ə", "ǝ": "ə", "ɿ": "ɨ", "ʅ": "ɨ",
          "ⁿ": "n", "ˀ": "ʔ", "ʶ": "ʁ", "ᵐ": "m", "ᵑ": "ŋ", "ɼ": "r", "ȵ": "ɲ", "ȶ": "t", "ȡ": "d",
          "G": "ɢ", "N": "ɴ", "R": "ʀ", "B": "ʙ", "L": "ʟ", "H": "ʜ"}
# written between words or around a transcription; never a sound
_WORD_BREAK = re.compile(r"[\s|‖/\[\]⟨⟩<>,;!?¡¿…«»\"“”„]+")
_TONES = frozenset("˥˦˧˨˩꜀꜁꜂꜃꜄꜅꜆꜇↗↘↑↓⁰¹²³⁴⁵⁶⁷⁸⁹")
MAX_WORD_SOUNDS = 100


def _sound_list(raw: str, dotted: bool, dropped: list[str]):
    """One word of IPA -> (list of C.P, syllable starts given by the writer, optional flags).
    dotted: "." and stress marks open a syllable (IPA convention); otherwise a stress mark only
    marks the next vowel."""
    syms = symbols()
    ps: list[C.P] = []
    breaks: set[int] = set()
    marks: list[list[int]] = []                 # [sounds before the mark, level]
    join = optional = False
    nonsyl: set[int] = set()
    s = unicodedata.normalize("NFD", raw).replace("ç", "ç")
    for ch in s:
        if ch in _STRESS:
            marks.append([len(ps), _STRESS[ch]])
            if dotted:
                breaks.add(len(ps))
            continue
        if ch == ".":
            if dotted:
                breaks.add(len(ps))
            continue
        if ch in _JOIN:
            join = bool(ps)
            continue
        if ch == "(":
            optional = True
            continue
        if ch == ")":
            optional = False
            continue
        if ch == _NONSYL:
            if ps:
                nonsyl.add(len(ps) - 1)
            continue
        if ch in _TONES:
            continue
        out = _EXTRA.get(ch)
        if out is None:
            out = FOLD.get(ch, ch)
        first = True
        for c in out:
            if c not in syms:
                dropped.append(c)
                continue
            if c in MODIFIERS:
                if ps and c not in ps[-1].ipa[1:]:
                    ps[-1].ipa += c
                elif not ps:
                    dropped.append(c)
                continue
            if (join or not first) and ps:
                ps[-1].ipa += c
            else:
                p = C.P(c)
                if optional:
                    p.alts.append(("", C.P_MED))
                ps.append(p)
            join, first = False, False
    # a vowel marked non-syllabic is the glide of a diphthong: one sound with the vowel beside it
    for i in sorted(nonsyl, reverse=True):
        if i >= len(ps) or ps[i].ipa[0] not in VOWELS:
            continue
        if i > 0 and ps[i - 1].ipa[0] in VOWELS and i not in breaks:
            j = i - 1
        elif i + 1 < len(ps) and ps[i + 1].ipa[0] in VOWELS and (i + 1) not in breaks:
            j = i
        else:
            continue
        ps[j].ipa += ps[j + 1].ipa
        ps[j].alts = ps[j].alts if len(ps[j].alts) == len(ps[j + 1].alts) else []
        del ps[j + 1]
        breaks = {b - 1 if b > j + 1 else b for b in breaks}
        for m in marks:
            if m[0] > j + 1:
                m[0] -= 1
    for p in ps:
        p.nucleus = C.is_nucleus_ipa(p.ipa)
    # stress: a mark belongs to the first vowel at or after it; the other vowels are unstressed
    if marks:
        nuclei = [i for i, p in enumerate(ps) if p.nucleus]
        for i in nuclei:
            ps[i].stress = 0
        for pos, level in marks:
            for i in nuclei:
                if i >= pos:
                    ps[i].stress = level
                    break
    return ps, breaks


_SON = {**{c: 1 for c in "ptkbdgqcɟʔɖʈɢɓɗʄɠʛ"}, **{c: 2 for c in "fvszʃʒθðxɣçχʁhɸβɕʑʂʐħʕɦʝɧɬɮ"},
        **{c: 3 for c in "mnɲŋɱɳɴ"}, **{c: 4 for c in "lrɾɹʎɭɻʀɽɺʟ"}, **{c: 5 for c in "jwɥɰʋ"}}


def _son(ipa: str) -> int:
    return 6 if C.is_nucleus_ipa(ipa) else _SON.get(ipa[0], 2)


def _syllables(ps: list, breaks: set[int], merge_vowels: bool) -> list[tuple[int, int, int | None]]:
    """(start, end, stress) of every syllable. The writer's own syllable breaks are kept; between
    two vowels with no break the consonants go to the next syllable while they rise in sonority
    (at least one, at most three)."""
    if merge_vowels and breaks:
        # the writer marked syllables: two vowels side by side inside one are a diphthong
        i = len(ps) - 1
        while i > 0:
            a, b = ps[i - 1], ps[i]
            if a.nucleus and b.nucleus and i not in breaks and is_valid(a.ipa + b.ipa) \
                    and a.ipa[0] in VOWELS and b.ipa[0] in VOWELS and "ː" not in a.ipa:
                a.ipa += b.ipa
                a.stress = a.stress if a.stress else b.stress
                del ps[i]
                breaks = {x - 1 if x > i else x for x in breaks}
            i -= 1
    n = len(ps)
    edges = sorted({0, n} | {b for b in breaks if 0 < b < n})
    bounds = [0]
    for lo, hi in zip(edges, edges[1:]):
        nuc = [i for i in range(lo, hi) if ps[i].nucleus]
        for a, b in zip(nuc, nuc[1:]):
            cl = ps[a + 1:b]
            k = len(cl)
            if cl:
                k = len(cl) - 1
                while k > 0 and len(cl) - k < 3 and _son(cl[k - 1].ipa) < _son(cl[k].ipa):
                    k -= 1
            bounds.append(a + 1 + k)
        if hi < n:
            bounds.append(hi)
    bounds.append(n)
    bounds = sorted(set(bounds))
    # every syllable needs exactly one nucleus: a stretch without a vowel joins its neighbour
    spans = [[a, b] for a, b in zip(bounds, bounds[1:])]
    out: list[list[int]] = []
    for sp in spans:
        if not any(ps[i].nucleus for i in range(*sp)):
            if out:
                out[-1][1] = sp[1]
            else:
                out.append(sp)                      # joined to the next one below
                continue
        elif out and not any(ps[i].nucleus for i in range(*out[-1])):
            out[-1][1] = sp[1]
        else:
            out.append(sp)
    if not any(p.nucleus for p in ps):              # no vowel at all: the most sonorous sound
        best = max(range(n), key=lambda i: _son(ps[i].ipa))
        ps[best].nucleus = True
        out = [[0, n]]
    res = []
    for a, b in out:
        nuc = [i for i in range(a, b) if ps[i].nucleus]
        for extra in nuc[1:]:                       # cannot happen after the split above; be safe
            ps[extra].nucleus = False
        res.append((a, b, ps[nuc[0]].stress))
    return res


def word_from_ipa(raw: str, text: str, span, *, dotted: bool, stress: bool, dropped: list[str]) -> C.W:
    """One word (C.W) from its IPA; no sounds -> a word without phones (the caller skips it)."""
    ps, breaks = _sound_list(raw, dotted, dropped)
    ps = [p for p in ps if is_valid(p.ipa)]
    w = C.W(text, span, ps)
    if not ps:
        return w
    if len(ps) > MAX_WORD_SOUNDS:
        if not dotted:                  # not a word
            w.phones = []
            return w
        raise ValueError(f"a word of {len(ps)} sounds with no space is too long to be a word "
                         f"(limit {MAX_WORD_SOUNDS}): put spaces between the words")
    if not stress:
        for p in ps:
            p.stress = None
    w.syls = _syllables(ps, breaks if dotted else set(), merge_vowels=dotted)
    return w


def split_ipa(ipa: str) -> list[tuple[str, tuple[int, int]]]:
    """The words of an IPA string with their character spans."""
    out, pos = [], 0
    for m in _WORD_BREAK.finditer(ipa):
        if m.start() > pos:
            out.append((ipa[pos:m.start()], (pos, m.start())))
        pos = m.end()
    if pos < len(ipa):
        out.append((ipa[pos:], (pos, len(ipa))))
    return out


def _spaced_words(text: str) -> list[tuple[str, tuple[int, int]]]:
    return [(m.group(), m.span()) for m in re.finditer(r"\S+", text)]


def reference_from_ipa(ipa: str, lang: str = "ipa", text: str | None = None, *, stress: bool = False) -> Reference:
    """A Reference from a pronunciation written in IPA.

    Words are separated by spaces. "." and the stress marks ˈ ˌ start a syllable; without them the
    syllables are found from the sounds. A tie bar (t͡ʃ) or a non-syllabic mark (aɪ̯) makes two
    symbols one sound, "(ə)" a sound that may be left out. Tone letters are ignored. A symbol the
    acoustic model does not have is dropped and named in the warnings ("ipa_dropped:ǃ").
    text: the spelling, shown in the result; used word by word when it has as many words as the IPA.
    stress: keep the stress marks as targets (for a core language that scores stress)."""
    if not isinstance(ipa, str):
        raise TypeError(f"ipa must be a str, got {type(ipa).__name__}")
    warnings: list[str] = []
    items = split_ipa(ipa)
    shown = ipa
    labels = None
    if text is not None and str(text).strip():
        shown = str(text)
        tw = _spaced_words(shown)
        if len(tw) == len(items):
            labels = tw
        else:
            warnings.append(f"text_words:{len(tw)}!=ipa_words:{len(items)}")
            shown = ipa
    words, dropped = [], []
    for k, (raw, span) in enumerate(items):
        t, sp = labels[k] if labels else (raw, span)
        d: list[str] = []
        w = word_from_ipa(raw, t, sp, dotted=True, stress=stress, dropped=d)
        dropped += d
        if not w.phones:
            warnings.append(f"no_pron:{t}")
            continue
        words.append(w)
    for c in OrderedDict.fromkeys(dropped):
        warnings.append(f"ipa_dropped:{c}")
    if not words:
        raise ValueError(f"no scorable sounds in {ipa[:60]!r}: expected a pronunciation in IPA")
    ref = C.assemble(lang, shown, words, warnings)
    ref.validate()
    return ref


class IpaG2P(G2P):
    lang = "ipa"

    def __call__(self, text: str) -> Reference:
        return reference_from_ipa(text, "ipa")

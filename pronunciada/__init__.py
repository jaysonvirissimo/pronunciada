"""pronunciada: on-device multilingual pronunciation scoring built on ZIPA.

    import pronunciada
    scorer = pronunciada.Scorer("en")
    res = scorer.score("clip.wav", "The quick brown fox", strictness=0.5)
    pronunciada.score("clip.wav", "The quick brown fox", "en")
"""
__version__ = "1.3.1"

from .types import (PhoneResult, Reference, SentenceResult, SoundTiming,  # noqa: E402,F401
                    SyllableResult, TimingResult, WordResult, WordTiming)


def score(audio, text, lang: str = "en", strictness: float = 0.5, **kw) -> SentenceResult:
    """One call: score `audio` (path | bytes | (array, rate) | 16 kHz array) against `text`.
    A Scorer is built once per (language, options) and reused; `kw` goes to Scorer()."""
    from .scorer import score as _score
    from .text import normalize_lang

    return _score(audio, text, normalize_lang(lang), strictness=strictness, **kw)


def timings(audio, text, lang: str = "en", *, padding: float | None = None, short_word: float | None = None,
            check: bool = True, **kw) -> TimingResult:
    """Start and end of every word and sound of `text` in `audio`, and a playback range per word
    (Scorer.timings). words[i] is the same word as in score(). The Scorer is the one score() uses for
    the same language and options; `kw` goes to Scorer()."""
    from .scorer import timings as _timings
    from .text import normalize_lang

    return _timings(audio, text, normalize_lang(lang), padding=padding, short_word=short_word, check=check, **kw)


def __getattr__(name):
    # lazy: importing pronunciada stays cheap (no onnxruntime / model load until a Scorer is built)
    if name == "Scorer":
        from . import scorer

        return getattr(scorer, name)
    if name == "AudioError":
        from . import audio

        return audio.AudioError
    if name == "ModelDownloadError":
        from . import acoustic

        return acoustic.ModelDownloadError
    if name in ("score_phones", "phones_for", "phones_from_kana", "phones_from_pinyin", "phones_from_ipa"):  # .core
        from . import core

        return getattr(core, name)
    raise AttributeError(f"module 'pronunciada' has no attribute {name!r}")


__all__ = ["Scorer", "score", "timings", "score_phones", "phones_for", "phones_from_kana", "phones_from_pinyin",
           "phones_from_ipa",
           "SentenceResult", "WordResult", "SyllableResult",
           "PhoneResult", "TimingResult", "WordTiming", "SoundTiming",
           "Reference", "AudioError", "ModelDownloadError", "__version__"]

"""Scoring while the speaker is still talking (experimental).

    live = scorer.live("It was a beautiful day")
    for chunk in microphone:                 # float32 or int16 samples, any chunk size
        state = live.feed(chunk)             # state.words[i].state: pending / correct / likely_wrong / wrong
    result = live.finish()                   # the normal SentenceResult of score() on the whole recording

The speech model hears a whole recording at once, so nothing here is a streaming model. Every
`interval` seconds the audio so far is heard again, and three steps follow:

1. Track. A left-to-right path over the expected sounds whose end is free says which words have
   been said so far. A sound may also match "any speech" at a price, so a mispronounced word does
   not hold the path back. A word counts as said when half of its sounds stand out, or when the
   speaker has clearly started the next word.
2. Score. When a new word is complete, the normal scorer runs on the audio up to that word's end
   with the text up to that word. It reuses the model output of this update, so it costs little.
3. Show. A word scored with nothing after it changes its verdict one time in five; with one
   complete word after it, one time in thirty. So a word is shown as
     correct       at once if it scores CORRECT_NOW or more, else once a word follows it and it scores CORRECT;
     likely_wrong  once a word follows it, at least MIN_WORDS words are heard, and it scores LOW or less;
     wrong         when a second scoring, one word later, is also LOW or less.
   `correct` and `wrong` are kept. `likely_wrong` can still turn into `correct`.

The reading is assumed to go once through the text, start to end. When the speaker restarts,
repeats or says something else, the sounds on the path stop standing out (`match`, the share of the
last RECENT tracked sounds that were heard clearly). Below MATCH_HOLD, or when two words in a row
score low at one look, no new verdict is shown. When it stays below MATCH_LOST, or the path stops
advancing while speech goes on, `lost` is true. `finish()` does not depend on any of this.

Measured on speechocean762 learners, Mandarin, German and Japanese natives: results/live.md.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field

import numpy as np

FRAME, CENTRE = 0.02, 0.035        # the model's output step and the centre of its first frame (s)
INTERVAL = 0.2                     # seconds of new audio between two updates
BUDGET = 0.25                      # updates are spaced so that they use about this share of real time
ANY_SPEECH = -3.0                  # log price of matching a sound to any speech
CLEAR = -3.0                       # a sound stands out when its log probability reaches this
SETTLE = 3                         # frames after the last sound of the last word before it counts as said
PAD = 0.03                         # audio kept after a word's end when the text up to it is scored (s)
CORRECT_NOW, CORRECT, LOW = 0.9, 0.75, 0.25
MIN_WORDS = 3                      # a low score in a prefix shorter than this is not shown (short prompts score worse)
RECENT = 10                        # sounds looked back over for the match below
MATCH_HOLD, MATCH_LOST = 0.4, 0.2   # no new verdict below the first; lost after two updates below the second
LOST_SECONDS, LOST_SOUNDS = 2.0, 15   # no new word for this long while this many sounds were heard: lost


@dataclass
class LiveWord:
    text: str
    state: str = "pending"         # pending | correct | likely_wrong | wrong
    prob: float | None = None      # the latest provisional probability that the word passes; None = not scored yet


@dataclass
class LiveResult:
    words: list[LiveWord] = field(default_factory=list)
    said: int = 0                  # words the speaker has finished, by the tracker's count
    lost: bool = False             # speech goes on but the text is not being followed
    duration: float = 0.0          # seconds of audio received

    def to_dict(self) -> dict:
        return {"said": self.said, "lost": self.lost, "duration": round(self.duration, 3),
                "words": [{"text": w.text, "state": w.state, "prob": None if w.prob is None else round(w.prob, 4)}
                          for w in self.words]}


def track(tab: np.ndarray, tokens: list[int]):
    """Free-end Viterbi over blank, t0, blank, t1, ... on an emission table (align.emission_table).
    Returns (first, last, peak): for every sound the path has reached, its first and last frame and
    the best log probability of the sound itself on those frames."""
    n, V = len(tokens), tab.shape[1] - 2
    S = 2 * n + 1
    ids = np.full(S, V)
    ids[1::2] = tokens
    raw = tab[:, ids]
    em = raw.copy()
    em[:, 1::2] = np.maximum(em[:, 1::2], tab[:, V + 1][:, None] + ANY_SPEECH)
    skip = np.zeros(S, bool)
    skip[3::2] = ids[3::2] != ids[1:-2:2]
    neg = -1e30
    d = np.full(S, neg)
    d[0], d[1] = em[0, 0], em[0, 1]
    back = np.zeros((len(tab), S), np.int8)
    cols = np.arange(S)
    for t in range(1, len(tab)):
        stay, step = d, np.concatenate([[neg], d[:-1]])
        jump = np.where(skip, np.concatenate([[neg, neg], d[:-2]]), neg)
        st = np.stack([stay, step, jump])
        k = st.argmax(0)
        back[t] = k
        d = st[k, cols] + em[t]
    s, first, last = int(d.argmax()), {}, {}
    for t in range(len(tab) - 1, -1, -1):
        if s % 2:
            first[(s - 1) // 2] = t
            last.setdefault((s - 1) // 2, t)
        s -= int(back[t, s])
    peak = {k: float(raw[first[k]: last[k] + 1, 2 * k + 1].max()) for k in first}
    return first, last, peak


def prefix(ref, j: int):
    """The reference cut after word j."""
    from .types import Reference

    w = ref.words[j]
    return Reference(lang=ref.lang, text=ref.text[: w.char_span[1]] if w.char_span[1] else ref.text,
                     words=list(ref.words[: j + 1]), syllables=list(ref.syllables[: w.syllables[1]]),
                     phones=list(ref.phones[: w.phones[1]]), warnings=list(ref.warnings))


class LiveScorer:
    """One reading of one text. Make it with `Scorer.live(text)`; not safe to share between threads."""

    def __init__(self, scorer, text, *, sample_rate: int = 16000, interval: float = INTERVAL, budget: float = BUDGET):
        from .text import prepare_text
        from .text.ipa import token_ids
        from .types import Reference

        self.scorer, self.sample_rate, self.interval, self.budget = scorer, int(sample_rate), float(interval), float(budget)
        if isinstance(text, Reference):
            self.ref = text
        else:
            if scorer.g2p is None:
                raise ValueError("this Scorer has no text front-end (frontend=False): pass a Reference")
            self.ref = scorer.g2p(prepare_text(text, scorer.lang))
        self.ref.validate()
        tid = token_ids()
        self._tokens, owner = [], []
        for p in self.ref.phones:
            for ch in p.ipa:
                if ch in tid:
                    self._tokens.append(tid[ch])
                    owner.append(p.word)
        self._of = [[k for k, w in enumerate(owner) if w == wi] for wi in range(len(self.ref.words))]
        self._chunks: list[np.ndarray] = []
        self._n = 0                              # samples received
        self._at = 0                             # samples at the last update
        self._gap = self.interval                # seconds of new audio the next update waits for
        self._scored = -1                        # last word the text was scored up to
        self._lows: dict[int, int] = {}
        self._progress = 0.0                     # audio time at which a new word was last counted
        self.result = LiveResult(words=[LiveWord(w.text) for w in self.ref.words])
        self._off = 0
        self.match = 1.0                         # share of the last RECENT tracked sounds that stood out
        self.seconds = 0.0                       # computing time spent in updates

    # ------------------------------------------------------------------ audio in
    def _audio(self) -> np.ndarray:
        from .audio import load_audio

        if not self._chunks:
            return np.zeros(0, np.float32)
        if len(self._chunks) > 1:
            self._chunks = [np.concatenate(self._chunks)]
        return load_audio((self._chunks[0], self.sample_rate))

    def feed(self, samples) -> LiveResult:
        """Add audio (mono; float in [-1, 1] or int16) and return the current state. The state changes
        only when enough new audio has arrived for an update; calling with small chunks is fine."""
        x = np.asarray(samples)
        if x.ndim != 1:
            raise ValueError("feed() takes mono samples (a 1-D array)")
        if x.size:
            self._chunks.append(x.astype(np.float32) / 32768.0 if x.dtype.kind in "iu" else x.astype(np.float32))
            self._n += x.size
        self.result.duration = self._n / self.sample_rate
        if (self._n - self._at) / self.sample_rate >= self._gap:
            t0 = time.perf_counter()
            self._update(self._audio())
            took = time.perf_counter() - t0
            self.seconds += took
            self._at = self._n
            self._gap = max(self.interval, took / self.budget) if self.budget > 0 else self.interval
        return self.result

    def finish(self, strictness: float | None = None):
        """The normal result for the whole recording (`Scorer.score`). Every word's live state is then
        set from it."""
        res = self.scorer.score(self._audio(), self.ref, strictness=strictness)
        for w, r in zip(self.result.words, res.words):
            w.prob, w.state = r.prob, ("correct" if r.prob >= 0.5 else "wrong")
        self.result.said, self.result.lost = len(self.result.words), False
        return res

    # ------------------------------------------------------------------ one update
    def _update(self, wav: np.ndarray) -> None:
        from .align import emission_table

        sc, R = self.scorer, self.result
        if len(wav) < 1600 or not self._tokens:
            return
        lp, _, emb = sc._posteriors(wav, {}, use_carriers=False)
        tab = emission_table(lp)
        first, last, peak = track(tab, self._tokens)
        T = len(tab)
        said = -1
        for wi, tk in enumerate(self._of):
            if not tk:
                continue
            nxt = next((self._of[q][0] for q in range(wi + 1, len(self._of)) if self._of[q]), None)
            moved_on = nxt is not None and nxt in first
            if tk[-1] not in first or not (moved_on or T - 1 - first[tk[-1]] >= SETTLE):
                break
            if np.mean([peak[k] >= CLEAR for k in tk]) >= 0.5 or (moved_on and peak[nxt] >= CLEAR and T - 1 - first[nxt] >= 1):
                said = wi
        now = len(wav) / 16000.0
        reached = sorted(first)[-RECENT:]
        self.match = float(np.mean([peak[k] >= CLEAR for k in reached])) if len(reached) >= RECENT else 1.0
        if said + 1 > R.said:
            R.said, self._progress = said + 1, now
        k0 = min(T, int(max(self._progress - CENTRE, 0.0) / FRAME))
        heard = int((tab[k0:, -1] > np.log(0.5)).sum())            # frames with speech since the last new word
        stalled = R.said < len(R.words) and now - self._progress >= LOST_SECONDS and heard >= LOST_SOUNDS
        self._off = self._off + 1 if self.match < MATCH_LOST else 0
        R.lost = stalled or self._off >= 2       # the text is not being followed: said to the caller
        hold = R.lost or self.match < MATCH_HOLD # not sure enough of the place: no new verdict this time
        if hold or said <= self._scored or not (said >= 1 or said == len(R.words) - 1):
            return
        tk = self._of[said]
        end = CENTRE + FRAME * (last[tk[-1]] + 1)
        nxt = next((self._of[q][0] for q in range(said + 1, len(self._of)) if self._of[q]), None)
        cut = end + PAD
        if nxt is not None and nxt in first:
            cut = min(cut, max(end, (end + CENTRE + FRAME * first[nxt]) / 2))
        x = np.ascontiguousarray(wav[: int(min(cut, now) * 16000)])
        self._scored = said
        if sc._cache_size:                       # score() finds this update's model output for the cut audio
            xf = sc.am._features(x)
            n = min(sc.am.num_output_frames(len(xf)), len(lp))
            part = (np.ascontiguousarray(lp[:n]), xf,
                    None if emb is None else {name: np.ascontiguousarray(v[:n]) for name, v in emb.items()})
            key = hashlib.sha1(x.tobytes()).hexdigest() + f":{len(sc._carriers(x))}"
            with sc._cache_lock:
                sc._lp_cache[key] = part
        res = sc.score(x, prefix(self.ref, said))
        probs = [float(w.prob) for w in res.words]
        open_ = [i for i in range(said) if R.words[i].state not in ("correct", "wrong")]
        if sum(probs[i] <= LOW for i in open_) >= 2 and any(probs[i] <= LOW and probs[i + 1] <= LOW for i in open_ if i + 1 < said + 1):
            # two low words in a row at one look: more likely a stumble than two mistakes; show nothing now
            for i in range(said + 1):
                R.words[i].prob = probs[i]
            return
        for i in range(said + 1):
            w, p = R.words[i], probs[i]
            w.prob = p
            if w.state in ("correct", "wrong"):
                continue
            if i == said:
                if p >= CORRECT_NOW:
                    w.state = "correct"
            elif p >= CORRECT:
                w.state = "correct"
            elif p <= LOW:
                self._lows[i] = self._lows.get(i, 0) + 1
                if self._lows[i] >= 2:
                    w.state = "wrong"
                elif said + 1 >= MIN_WORDS:
                    w.state = "likely_wrong"
            elif w.state == "likely_wrong" and p >= 0.5:
                w.state = "pending"

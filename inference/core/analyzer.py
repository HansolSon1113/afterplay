"""AFTERPLAY E5 analyzer: similarity classification + keywords + extractive summary + evidence + similar reports.

Same contract idea as the Lambda service: analyze(text, candidates=None) -> dict.
No generation: summary/evidence are verbatim sentences from the (masked) input.
"""
import json
import os
import re
import unicodedata

import numpy as np

from core.classifier_np import CATS, Classifier
from core.e5_embed import E5
from core import ft_classifier

HERE = os.path.dirname(os.path.abspath(__file__))
SIM_THRESHOLD = float(os.getenv("SIM_THRESHOLD", "0.88"))  # cosine cutoff for similar reports; E5 sims are high overall (unrelated same-game pairs reach ~0.91), measured on pairs_46
SIM_TOP = 5
MAX_CANDIDATES = 24
MAX_KEYWORDS = 3

_HTML = re.compile(r"<[^>]+>")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_PHONE = re.compile(r"(?<!\d)(?:\+?82[-\s]?)?0?1[016789][-\s]?\d{3,4}[-\s]?\d{4}(?!\d)")
_SENT = re.compile(r"(?<=[.!?。])\s+|\n+")


def preprocess(text):
    text = unicodedata.normalize("NFC", text)
    text = _HTML.sub(" ", text)
    text = _EMAIL.sub("[EMAIL]", text)
    text = _PHONE.sub("[PHONE]", text)
    return re.sub(r"[ \t\u00a0]+", " ", text).strip()


class Analyzer:
    """E5 embedding + hybrid (char TF-IDF + E5) logistic-regression category classifier, keywords, extractive summary."""

    def __init__(self, model_file="model_int8.onnx"):
        self.enc = E5(model_file=model_file)
        self.clf = Classifier()          # numpy hybrid: fallback + category centroids (evidence sentence)
        self.ft = ft_classifier.FTClassifier() if ft_classifier.available() else None   # fine-tuned e5-base (preferred)
        self._kiwi = None

    @property
    def kiwi(self):
        if self._kiwi is None:
            from kiwipiepy import Kiwi
            self._kiwi = Kiwi()
        return self._kiwi

    @property
    def centroid(self):
        return self.clf.centroids

    # ---- sentences ------------------------------------------------------
    def sentences(self, text):
        parts = []
        for chunk in _SENT.split(text):
            chunk = chunk.strip()
            if chunk:
                parts.append(chunk)
        return [p for p in parts if p in text][:16]

    # ---- keywords (KeyBERT-style over Kiwi noun phrases) ------------------
    STOP_NOUNS = set("생각 하나 둘 거 것 수 번 개 때 중 곳 점 줄 정도 느낌 진짜 정말 이게 그냥 시간 얘 뭐 좀 쪽 앞 뒤 위 아래 이거 저거 그거 사람 거임 듯".split())
    TAGS = ("NNG", "NNP", "SL")

    @staticmethod
    def _clean(form):
        # Kiwi sometimes glues a particle onto slang nouns ("인벤에"); strip a trailing 에/은/는/이/가 from long tokens
        if len(form) >= 3 and form[-1] in "에은는이가을를도":
            return form[:-1]
        return form

    def _regex_candidates(self, text):
        """Fallback when kiwipiepy is unavailable: Hangul/alnum tokens (+ adjacent bigrams), verbatim from the text."""
        words = [self._clean(w) for w in re.findall(r"[0-9A-Za-z\uac00-\ud7a3]{2,}", text)]
        words = [w for w in words if w not in self.STOP_NOUNS and len(w) >= 2]
        cands, seen = [], set()
        for i, w in enumerate(words):
            for c in (w, (w + " " + words[i + 1]) if i + 1 < len(words) else None):
                if c and c in text and c.lower() not in seen and len(c) <= 64:
                    seen.add(c.lower()); cands.append(c)
        return cands[:MAX_CANDIDATES]

    def keyword_candidates(self, text):
        try:
            kiwi = self.kiwi
        except Exception:  # ImportError or model load failure
            return self._regex_candidates(text)
        toks = [t for t in kiwi.tokenize(text)]
        runs, cur = [], []
        for t in toks:
            if t.tag in self.TAGS and self._clean(t.form) not in self.STOP_NOUNS:
                if cur and t.start > cur[-1].start + cur[-1].len + 1:
                    runs.append(cur); cur = []
                cur.append(t)
            else:
                if cur:
                    runs.append(cur); cur = []
        if cur:
            runs.append(cur)
        cands, seen = [], set()
        for run in runs:
            words = [self._clean(text[t.start:t.start + t.len]) for t in run]
            for n in (3, 2, 1):
                for i in range(len(run) - n + 1):
                    c = words[i]
                    for j in range(1, n):
                        prev, cur = run[i + j - 1], run[i + j]
                        c += ("" if cur.start == prev.start + prev.len else " ") + words[i + j]
                    if c not in text:  # keep keywords verbatim: fall back to the original span
                        c = re.sub(r"\s+", " ", text[run[i].start:run[i + n - 1].start + run[i + n - 1].len])
                    if len(c.replace(" ", "")) < 2 or (c.isascii() and len(c) < 2):
                        continue
                    if c.lower() not in seen and len(c) <= 64:
                        seen.add(c.lower()); cands.append(c)
        return cands[:MAX_CANDIDATES]

    def keywords(self, text, e):
        cands = self.keyword_candidates(text)
        if not cands:
            return []
        C = self.enc.encode(cands)
        rel = C @ e
        picked, picked_idx = [], []
        for _ in range(min(MAX_KEYWORDS, len(cands))):          # MMR: relevance minus redundancy
            best, best_s = None, -9
            for i in range(len(cands)):
                if i in picked_idx:
                    continue
                if any(cands[i] in p or p in cands[i] for p in picked):
                    continue
                red = max((float(C[i] @ C[j]) for j in picked_idx), default=0.0)
                s = 0.7 * float(rel[i]) - 0.3 * red
                if s > best_s:
                    best, best_s = i, s
            if best is None:
                break
            picked_idx.append(best); picked.append(cands[best])
        return picked

    # ---- main -----------------------------------------------------------
    def analyze(self, raw_text, candidates=None):
        """candidates: optional (ids, embeddings[n,384], texts, categories) of stored feedback for similar-report search."""
        text = preprocess(raw_text)
        sents = self.sentences(text) or [text]
        E = self.enc.encode([text] + sents)
        e, S = E[0], E[1:]
        cls = self.ft.classify(text) if self.ft else self.clf.classify(text, e)
        category, needs_review = cls["category"], cls["needs_review"]
        summary = sents[int(np.argmax(S @ e))]                                   # most representative sentence
        evidence = sents[int(np.argmax(S @ self.centroid[CATS.index(category)]))]  # most category-like sentence
        result = {
            "category": category, "category_confidence": cls["category_confidence"], "category_probabilities": cls["probabilities"],
            "needs_review": bool(needs_review), "keywords": self.keywords(text, e),
            "summary": summary, "evidence": evidence, "input": text,
        }
        if candidates is not None:
            ids, emb, texts, cats = candidates
            sims = emb @ e
            top = [i for i in np.argsort(-sims)[:SIM_TOP] if sims[i] >= SIM_THRESHOLD]
            result["similar_feedback"] = [{"id": ids[i], "similarity": round(float(sims[i]), 4),
                                           "category": cats[i], "text": texts[i]} for i in top]
        else:
            result["similar_feedback"] = []
        result["_embedding"] = e
        return result

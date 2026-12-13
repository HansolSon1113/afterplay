"""numpy-only inference for the AFTERPLAY category classifier (no scikit-learn at runtime).

Features = [char_wb(2-4) TF-IDF (sublinear, smooth idf, L2) | E5 embedding * e5_weight]; multinomial logistic regression.
Re-implements scikit-learn's TfidfVectorizer(analyzer="char_wb", ngram_range=(2,4), sublinear_tf=True) exactly.
"""
import json
import math
import os
import re
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CLS_DIR = os.getenv("CLASSIFIER_DIR", os.path.join(HERE, "classifier"))
CATS = ["bug_report", "feature_request", "praise", "other"]
_WS = re.compile(r"\s\s+")


def char_wb_ngrams(text, lo=2, hi=4):
    text = _WS.sub(" ", text.lower())
    out = []
    for w in text.split():
        w = " " + w + " "
        n_w = len(w)
        for n in range(lo, hi + 1):
            offset = 0
            out.append(w[offset:offset + n])
            while offset + n < n_w:
                offset += 1
                out.append(w[offset:offset + n])
            if offset == 0:   # word shorter than n
                break
    return out


class Classifier:
    def __init__(self, directory=None):
        d = directory or CLS_DIR
        z = np.load(os.path.join(d, "classifier.npz"), allow_pickle=False)
        self.coef = z["coef"].astype(np.float32)            # [4, V + 384]
        self.intercept = z["intercept"].astype(np.float32)
        self.centroids = z["centroids"].astype(np.float32)  # [4, 384] class centroids (for evidence ranking)
        self.threshold = float(z["threshold"])
        self.w = float(z["e5_weight"])
        self.V = int(z["vocab_size"])
        self.idf = z["idf"].astype(np.float32)
        with open(os.path.join(d, "tfidf_vocab.json"), encoding="utf-8") as fh:
            vocab = json.load(fh)["vocab"]
        self.index = {g: i for i, g in enumerate(vocab)}

    def tfidf(self, text):
        counts = Counter(g for g in char_wb_ngrams(text) if g in self.index)
        if not counts:
            return np.zeros(0, np.int64), np.zeros(0, np.float32)
        idx = np.fromiter((self.index[g] for g in counts), dtype=np.int64, count=len(counts))
        tf = np.array([1.0 + math.log(c) for c in counts.values()], dtype=np.float32)   # sublinear tf
        val = tf * self.idf[idx]
        norm = float(np.linalg.norm(val))
        return idx, (val / norm if norm > 0 else val)

    def predict_proba(self, text, embedding):
        idx, val = self.tfidf(text)
        z = self.intercept.copy()
        if idx.size:
            z += self.coef[:, idx] @ val
        z += self.coef[:, self.V:] @ (np.asarray(embedding, np.float32) * self.w)
        z -= z.max()
        p = np.exp(z)
        return p / p.sum()

    def classify(self, text, embedding):
        p = self.predict_proba(text, embedding)
        i = int(p.argmax())
        too_short = len(re.sub(r"\s+", "", text)) < 5     # near-empty / emoji-only input: always send to review
        return {"category": CATS[i], "category_confidence": round(float(p[i]), 4),
                "probabilities": {c: round(float(x), 4) for c, x in zip(CATS, p)},
                "needs_review": bool(p[i] < self.threshold or too_short)}

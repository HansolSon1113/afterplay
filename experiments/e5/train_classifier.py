"""Train the AFTERPLAY category classifier: LogReg on [char TF-IDF | E5 embedding], exported for numpy-only inference.

Model/regularisation selection: leave-one-SOURCE-out CV over three sources
  reps (100, human slang) | VAL2 (60, GPT) | TEST2 (60, GPT; already used as a test, now training data)
-> mimics generalisation to a differently written source. Final fit on all 220. TEST3 is NOT touched here.
"""
import json, os, sys, itertools, warnings
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from scipy.sparse import hstack, csr_matrix
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__)); ev = HERE + "/../eval"; ev2 = HERE + "/../eval2"
OUT = HERE + "/handoff/classifier"; os.makedirs(OUT, exist_ok=True)
CATS = ["bug_report", "feature_request", "praise", "other"]
sys.path.insert(0, HERE)
from e5_embed import E5

reps = json.load(open(f"{ev}/representative_100.json", encoding="utf-8")); val = json.load(open(f"{ev2}/val2_60.json", encoding="utf-8")); test = json.load(open(f"{ev2}/test2_60.json", encoding="utf-8"))
texts = [r["text"] for r in reps] + [r["text"] for r in val] + [r["text"] for r in test]
y = np.array([CATS.index(r["category"]) for r in reps] + [CATS.index(r["expected_category"]) for r in val] + [CATS.index(r["expected_category"]) for r in test])
src = np.array([0] * len(reps) + [1] * len(val) + [2] * len(test)); SRC = ["reps", "VAL2", "TEST2"]
E = np.vstack([np.load(f"{ev2}/emb_reps100.npy"), np.load(f"{ev2}/emb_val2.npy"), np.load(f"{ev2}/emb_test2.npy")])
assert E.shape == (220, 384) and len(texts) == 220


def macro(yt, p):
    f = []
    for c in range(4):
        tp = ((yt == c) & (p == c)).sum(); fp = ((yt != c) & (p == c)).sum(); fn = ((yt == c) & (p != c)).sum()
        pr = tp / (tp + fp) if tp + fp else 0; rc = tp / (tp + fn) if tp + fn else 0; f.append(2 * pr * rc / (pr + rc) if pr + rc else 0)
    return float(np.mean(f))


def vec_fit(tr_texts):
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True).fit(tr_texts)


def feats(kind, v, tx, emb, w):
    parts = []
    if kind in ("tfidf", "hybrid"): parts.append(v.transform(tx))
    if kind in ("e5", "hybrid"): parts.append(csr_matrix(emb * w))
    return hstack(parts).tocsr() if len(parts) > 1 else parts[0].tocsr()


configs = ([("e5", C, 1.0) for C in (1, 10, 100, 1000)] + [("tfidf", C, 1.0) for C in (3, 10, 30, 100)]
           + [("hybrid", C, w) for C in (3, 10, 30, 100) for w in (0.5, 1.0, 2.0)])
rows = []
oof_store = {}
for cfg in configs:
    kind, C, w = cfg; f1s, accs = [], []; oof = np.zeros((220, 4))
    for s in range(3):
        tr, te = src != s, src == s
        v = vec_fit([t for t, m in zip(texts, tr) if m]) if kind != "e5" else None
        Xtr = feats(kind, v, [t for t, m in zip(texts, tr) if m], E[tr], w); Xte = feats(kind, v, [t for t, m in zip(texts, te) if m], E[te], w)
        clf = LogisticRegression(C=C, max_iter=3000).fit(Xtr, y[tr]); p = clf.predict(Xte)
        oof[te] = clf.predict_proba(Xte); f1s.append(macro(y[te], p)); accs.append(float((p == y[te]).mean()))
    rows.append((cfg, float(np.mean(f1s)), float(np.min(f1s)), f1s, accs)); oof_store[cfg] = oof
rows.sort(key=lambda r: -r[1])
print("leave-one-source-out CV (macro-F1 by held-out source: reps / VAL2 / TEST2)")
for cfg, m, mn, f1s, accs in rows[:12]:
    print(f"  {cfg[0]:7} C={cfg[1]:<5} w_e5={cfg[2]:<4} mean F1={m:.3f} worst={mn:.3f}  folds={[round(x,3) for x in f1s]}")
best_by = {k: max([r for r in rows if r[0][0] == k], key=lambda r: r[1]) for k in ("e5", "tfidf", "hybrid")}
print("\nbest per family:")
for k, r in best_by.items(): print(f"  {k:7} {r[0]} mean F1={r[1]:.3f} worst={r[2]:.3f}")
# selection rule (fixed in advance): best mean macro-F1; if TF-IDF-only is within 0.01 of the hybrid, prefer the simpler TF-IDF-only
hy, tf_ = best_by["hybrid"], best_by["tfidf"]
choice = tf_ if tf_[1] >= hy[1] - 0.01 else hy
cfg = choice[0]; kind, C, w = cfg
print(f"\nSELECTED: {cfg} (mean leave-one-source-out macro-F1={choice[1]:.3f})")

# needs_review threshold from out-of-fold probabilities (flag ~20% lowest-confidence)
oof = oof_store[cfg]; conf = oof.max(1); pred = oof.argmax(1); wrong = pred != y
thr = float(np.quantile(conf, 0.20)); fl = conf < thr
print(f"OOF: acc={np.mean(~wrong):.3f}; needs_review threshold p<{thr:.3f} flags {fl.mean():.0%}; catches {int((wrong & fl).sum())}/{int(wrong.sum())} errors; wrongly flags {int((~wrong & fl).sum())}/{int((~wrong).sum())} correct")

# final fit on all 220
v = vec_fit(texts) if kind != "e5" else None
X = feats(kind, v, texts, E, w); clf = LogisticRegression(C=C, max_iter=5000).fit(X, y)
print("train accuracy (220, optimistic):", float((clf.predict(X) == y).mean()))
cent = np.stack([E[y == c].mean(0) for c in range(4)]); cent /= np.linalg.norm(cent, axis=1, keepdims=True)
V = len(v.vocabulary_) if v is not None else 0
coef = clf.coef_.astype(np.float32); icpt = clf.intercept_.astype(np.float32)
np.savez(f"{OUT}/classifier.npz", coef=coef, intercept=icpt, centroids=cent.astype(np.float32),
         threshold=np.float32(thr), e5_weight=np.float32(w), vocab_size=np.int32(V),
         idf=(v.idf_.astype(np.float32) if v is not None else np.zeros(0, np.float32)),
         kind=np.array(kind))
if v is not None:
    vocab = [None] * V
    for g, i in v.vocabulary_.items(): vocab[i] = g
    json.dump({"ngram_range": [2, 4], "analyzer": "char_wb", "vocab": vocab}, open(f"{OUT}/tfidf_vocab.json", "w", encoding="utf-8"), ensure_ascii=False)
json.dump({"kind": kind, "C": C, "e5_weight": w, "n_train": 220, "sources": SRC, "needs_review_threshold": thr,
           "cv_mean_macro_f1": choice[1], "cv_worst_macro_f1": choice[2], "cv_folds": dict(zip(SRC, choice[3])),
           "all_configs": [{"cfg": list(r[0]), "mean_f1": r[1], "worst_f1": r[2]} for r in rows], "cats": CATS},
          open(f"{OUT}/classifier_meta.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
# keep sklearn objects for the parity test
import pickle; pickle.dump({"vec": v, "clf": clf, "kind": kind, "w": w, "texts": texts, "E": E, "y": y}, open(f"{HERE}/_sk_model.pkl", "wb"))
print("saved", OUT, "| V =", V)

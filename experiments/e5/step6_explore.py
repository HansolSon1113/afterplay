"""Exploration WITHOUT TEST2: train on one set, evaluate on the other (cross-domain), reps<->VAL2."""
import json, os, sys, warnings
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from scipy.sparse import hstack, csr_matrix
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); ev = HERE + "/../eval"; ev2 = HERE + "/../eval2"
CATS = ["bug_report", "feature_request", "praise", "other"]
reps = json.load(open(f"{ev}/representative_100.json", encoding="utf-8")); val = json.load(open(f"{ev2}/val2_60.json", encoding="utf-8"))
R = np.load(f"{ev2}/emb_reps100.npy"); V = np.load(f"{ev2}/emb_val2.npy")
Rt = [r["text"] for r in reps]; Vt = [r["text"] for r in val]
Rl = np.array([CATS.index(r["category"]) for r in reps]); Vl = np.array([CATS.index(r["expected_category"]) for r in val])

def knn(Etr, ytr, Ete, k):
    S = Ete @ Etr.T; out = np.zeros((S.shape[0], 4))
    for c in range(4): out[:, c] = np.sort(S[:, ytr == c], axis=1)[:, ::-1][:, :k].mean(1)
    return out.argmax(1)
def macro(y, p):
    f = []
    for c in range(4):
        tp = ((y == c) & (p == c)).sum(); fp = ((y != c) & (p == c)).sum(); fn = ((y == c) & (p != c)).sum()
        pr = tp / (tp + fp) if tp + fp else 0; rc = tp / (tp + fn) if tp + fn else 0; f.append(2 * pr * rc / (pr + rc) if pr + rc else 0)
    return float(np.mean(f))
def tf(train_t, test_t):
    v = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True).fit(train_t)   # fit on TRAIN only
    return v.transform(train_t), v.transform(test_t)
def run(name, trT, trE, trY, teT, teE, teY):
    A, B = tf(trT, teT); out = {}
    out["E5 kNN k=3"] = knn(trE, trY, teE, 3); out["E5 kNN k=8"] = knn(trE, trY, teE, 8)
    for C in (1, 10, 100):
        out[f"E5 LogReg C={C}"] = LogisticRegression(C=C, max_iter=2000).fit(trE, trY).predict(teE)
    S = (B @ A.T).toarray(); sc = np.zeros((S.shape[0], 4))
    for c in range(4): sc[:, c] = np.sort(S[:, trY == c], axis=1)[:, ::-1][:, :3].mean(1)
    out["TF-IDF kNN k=3"] = sc.argmax(1)
    out["TF-IDF LogReg C=10"] = LogisticRegression(C=10, max_iter=2000).fit(A, trY).predict(B)
    Xtr = hstack([A, csr_matrix(trE)]).tocsr(); Xte = hstack([B, csr_matrix(teE)]).tocsr()
    out["E5+TF-IDF LogReg C=10"] = LogisticRegression(C=10, max_iter=2000).fit(Xtr, trY).predict(Xte)
    print(f"\n--- {name} ---")
    for k, p in out.items(): print(f"  {k:26} acc={np.mean(p == teY):.3f} macroF1={macro(teY, p):.3f}")
run("train=reps(100, human-written slang)  ->  test=VAL2(60, GPT-written)", Rt, R, Rl, Vt, V, Vl)
run("train=VAL2(60, GPT-written)  ->  test=reps(100, human-written slang)", Vt, V, Vl, Rt, R, Rl)

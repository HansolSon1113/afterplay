"""Score TEST3 ONCE with configurations frozen in advance:
  (1) FINAL  : hybrid LogReg (char TF-IDF + E5), trained on reps+VAL2+TEST2 (220), C=3
  (2) BASE-A : TF-IDF-only LogReg trained on the same 220 (C=3)
  (3) BASE-B : earlier E5 nearest-prototype (100 representatives, k=3)
Usage: python step7_test3.py path/to/TEST3.csv [more.csv ...]
"""
import csv, io, json, os, sys, warnings
import numpy as np
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE + "/handoff"); sys.path.insert(0, HERE)
GUARD = HERE + "/../eval3/TEST3_ALREADY_SCORED.txt"
if os.path.exists(GUARD) and "--force" not in sys.argv:
    sys.exit("TEST3 already scored. Do not re-run / tune on it.")
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from e5_embed import E5
from classifier_np import Classifier, CATS
rows = []
for p in [a for a in sys.argv[1:] if not a.startswith("--")]:
    txt = open(p, "rb").read().decode("utf-8-sig")
    rows += [r for r in csv.DictReader(io.StringIO(txt)) if r.get("text", "").strip()]
assert all(r["category"] in CATS for r in rows), "bad category label"
y = np.array([CATS.index(r["category"]) for r in rows]); texts = [r["text"].strip() for r in rows]
print("TEST3 n =", len(rows), {c: int((y == i).sum()) for i, c in enumerate(CATS)}, "authors:", {a: sum(r.get("author") == a for r in rows) for a in {r.get("author") for r in rows}})
m = E5(model_file="model_int8.onnx"); T = m.encode(texts)

def macro(yt, p):
    f = []
    for c in range(4):
        tp = ((yt == c) & (p == c)).sum(); fp = ((yt != c) & (p == c)).sum(); fn = ((yt == c) & (p != c)).sum()
        pr = tp / (tp + fp) if tp + fp else 0; rc = tp / (tp + fn) if tp + fn else 0; f.append(2 * pr * rc / (pr + rc) if pr + rc else 0)
    return float(np.mean(f)), f
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)); return (c - h) / d, (c + h) / d

clf = Classifier(HERE + "/handoff/classifier")
res = [clf.classify(t, e) for t, e in zip(texts, T)]
pred = np.array([CATS.index(r["category"]) for r in res]); fl = np.array([r["needs_review"] for r in res])
out = {}
def report(name, p, flags=None):
    mf, per = macro(y, p); acc = float((p == y).mean()); lo, hi = wilson(int((p == y).sum()), len(y))
    cm = np.zeros((4, 4), int)
    for a, b in zip(y, p): cm[a, b] += 1
    print(f"\n[{name}] acc={acc:.3f} (95% CI {lo:.2f}-{hi:.2f}) macroF1={mf:.3f} per-class F1={[round(float(x),3) for x in per]}\n{cm}")
    d = {"accuracy": acc, "ci95": [lo, hi], "macro_f1": mf, "per_class_f1": [float(x) for x in per], "confusion": cm.tolist()}
    if flags is not None:
        w = p != y; d.update(needs_review_rate=float(flags.mean()), errors_flagged=int((w & flags).sum()), errors=int(w.sum()), correct_flagged=int((~w & flags).sum()))
        print(f"needs_review rate={flags.mean():.2f}; errors caught {int((w & flags).sum())}/{int(w.sum())}; correct flagged {int((~w & flags).sum())}/{int((~w).sum())}")
    out[name] = d
report("FINAL hybrid LogReg (E5 + char TF-IDF, 220 train)", pred, fl)
auth = np.array([r.get("author", "") for r in rows])
for a_ in sorted(set(auth)):
    k = auth == a_; print(f"   by source {a_:8} n={int(k.sum())} acc={float((pred[k] == y[k]).mean()):.3f} macroF1={macro(y[k], pred[k])[0]:.3f}")
    out.setdefault("by_source", {})[a_] = {"n": int(k.sum()), "accuracy": float((pred[k] == y[k]).mean())}
ch = np.array([r.get("channel", "") for r in rows])
for c_ in sorted(set(ch)):
    k = ch == c_
    if c_: print(f"   by channel {c_:6} n={int(k.sum())} acc={float((pred[k] == y[k]).mean()):.3f}")

# baselines (trained with the same data, same frozen settings)
reps = json.load(open(HERE + "/../eval/representative_100.json", encoding="utf-8")); val = json.load(open(HERE + "/../eval2/val2_60.json", encoding="utf-8")); t2 = json.load(open(HERE + "/../eval2/test2_60.json", encoding="utf-8"))
tr_t = [r["text"] for r in reps] + [r["text"] for r in val] + [r["text"] for r in t2]
tr_y = np.array([CATS.index(r["category"]) for r in reps] + [CATS.index(r["expected_category"]) for r in val] + [CATS.index(r["expected_category"]) for r in t2])
v = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True).fit(tr_t)
report("BASE-A TF-IDF-only LogReg (220 train)", LogisticRegression(C=3, max_iter=3000).fit(v.transform(tr_t), tr_y).predict(v.transform(texts)))
R = np.load(HERE + "/../eval2/emb_reps100.npy"); Rl = np.array([CATS.index(r["category"]) for r in reps])
S = T @ R.T; sc = np.stack([np.sort(S[:, Rl == c], axis=1)[:, ::-1][:, :3].mean(1) for c in range(4)], 1)
report("BASE-B E5 nearest-prototype (100 refs, k=3)", sc.argmax(1))
print("\nmisclassified by FINAL:")
for i in np.where(pred != y)[0]: print(f"  {rows[i].get('id','')} exp={rows[i]['category']} pred={CATS[pred[i]]} conf={res[i]['category_confidence']} review={res[i]['needs_review']} | {texts[i]}")
json.dump({"n": len(rows), "results": out}, open(HERE + "/../eval3/results_test3.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
open(GUARD, "w").write("TEST3 scored once. Do not tune on it.\n")

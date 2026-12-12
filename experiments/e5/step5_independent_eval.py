"""Step 5: independent evaluation protocol.

A. VAL2 (tuning set): evaluate with the 100 representatives; compare k.
B. Final reference set = 100 representatives + VAL2 (160). k and the needs_review margin are chosen by
   leave-one-out on these 160 ONLY.
C. TEST2 is scored ONCE: (i) 100-rep config with the pre-set k=3, (ii) final 160-rep config, (iii) TF-IDF baseline.
No setting is changed after TEST2 has been scored. A guard file prevents accidental re-runs.
"""
import json, os, sys
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CATS = ["bug_report", "feature_request", "praise", "other"]
GUARD = os.path.join(HERE, "..", "eval2", "TEST2_ALREADY_SCORED.txt")
if os.path.exists(GUARD) and "--force" not in sys.argv:
    sys.exit("TEST2 was already scored (see eval2/results_step5.json). Refusing to re-run.")

ev = os.path.join(HERE, "..", "eval"); ev2 = os.path.join(HERE, "..", "eval2")
reps = json.load(open(f"{ev}/representative_100.json", encoding="utf-8"))
val = json.load(open(f"{ev2}/val2_60.json", encoding="utf-8")); test = json.load(open(f"{ev2}/test2_60.json", encoding="utf-8"))
R = np.load(f"{ev2}/emb_reps100.npy") if os.path.exists(f"{ev2}/emb_reps100.npy") else None
from e5_embed import E5
m = E5(model_file="model_int8.onnx")
if R is None:
    R = m.encode([r["text"] for r in reps]); np.save(f"{ev2}/emb_reps100.npy", R)
V = np.load(f"{ev2}/emb_val2.npy"); T = np.load(f"{ev2}/emb_test2.npy")
Rl = np.array([CATS.index(r["category"]) for r in reps]); Vl = np.array([CATS.index(r["expected_category"]) for r in val]); Tl = np.array([CATS.index(r["expected_category"]) for r in test])


def class_scores(S, lab, k, loo=False):
    S = S.copy()
    if loo: np.fill_diagonal(S, -1.0)
    out = np.zeros((S.shape[0], 4))
    for c in range(4):
        out[:, c] = np.sort(S[:, lab == c], axis=1)[:, ::-1][:, :k].mean(1)
    return out


def metrics(y, p):
    f1s, per = [], {}
    for c in range(4):
        tp = int(((y == c) & (p == c)).sum()); fp = int(((y != c) & (p == c)).sum()); fn = int(((y == c) & (p != c)).sum())
        pr = tp / (tp + fp) if tp + fp else 0; rc = tp / (tp + fn) if tp + fn else 0
        f = 2 * pr * rc / (pr + rc) if pr + rc else 0
        per[CATS[c]] = {"precision": round(pr, 3), "recall": round(rc, 3), "f1": round(f, 3), "support": int((y == c).sum())}
        f1s.append(f)
    return float((y == p).mean()), float(np.mean(f1s)), per


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def margin_of(sc):
    s = np.sort(sc, axis=1)[:, ::-1]; return s[:, 0] - s[:, 1]


def choose_margin(sc, y):
    pred = sc.argmax(1); mg = margin_of(sc); best = None
    for q in (0.05, 0.1, 0.15, 0.2, 0.25):
        t = float(np.quantile(mg, q)); fl = mg < t
        caught = ((pred != y) & fl).sum() / max(1, (pred != y).sum())
        if best is None or caught > best[1]: best = (t, float(caught))
    return best[0]


# ---------- A. VAL2 with 100 reps ----------
print("=== A. VAL2 (tuning set), 100 representatives ===")
SVR = V @ R.T
valA = {}
for k in (1, 2, 3, 5, 8):
    a, f, _ = metrics(Vl, class_scores(SVR, Rl, k).argmax(1)); valA[k] = (a, f); print(f"  k={k}: acc={a:.3f} macroF1={f:.3f}")

# ---------- B. final 160 reference set ----------
R2 = np.vstack([R, V]); R2l = np.concatenate([Rl, Vl])
S22 = R2 @ R2.T
loo2 = {}
for k in (1, 2, 3, 5, 8, 10):
    a, f, _ = metrics(R2l, class_scores(S22, R2l, k, loo=True).argmax(1)); loo2[k] = (a, f)
    print(f"  LOO on 160 refs k={k}: acc={a:.3f} macroF1={f:.3f}")
k2 = max(loo2, key=lambda k: (loo2[k][1], -k)); mg2 = choose_margin(class_scores(S22, R2l, k2, loo=True), R2l)
print(f"  final config: k={k2}, margin<{mg2:.4f}")
k1, mg1 = 3, 0.0034  # pre-set from the earlier 100-rep LOO (analyzer defaults)

# ---------- C. TEST2, scored once ----------
print("\n=== C. TEST2 (scored once) ===")
res = {}
def score_test(name, refs, lab, k, mg):
    sc = class_scores(T @ refs.T, lab, k); p = sc.argmax(1); a, f, per = metrics(Tl, p)
    fl = margin_of(sc) < mg; wrong = p != Tl; lo, hi = wilson(int((~wrong).sum()), len(Tl))
    cm = np.zeros((4, 4), int)
    for y, q in zip(Tl, p): cm[y, q] += 1
    diff = {d: round(float(np.mean([(p[i] == Tl[i]) for i in range(60) if test[i]["difficulty"] == d])), 3) for d in ("easy", "mixed", "hard")}
    print(f"\n[{name}] acc={a:.4f} (95% CI {lo:.2f}-{hi:.2f}) macroF1={f:.4f} | by difficulty {diff}")
    for c, d in per.items(): print(f"   {c:16} P={d['precision']:.3f} R={d['recall']:.3f} F1={d['f1']:.3f} n={d['support']}")
    print("   confusion rows=expected", CATS); print(cm)
    print(f"   needs_review rate={fl.mean():.2f}; wrong flagged {int((wrong & fl).sum())}/{int(wrong.sum())}; correct flagged {int((~wrong & fl).sum())}/{int((~wrong).sum())}")
    mis = [{"test_id": test[i]["test_id"], "difficulty": test[i]["difficulty"], "expected": test[i]["expected_category"], "predicted": CATS[p[i]], "text": test[i]["text"], "needs_review": bool(fl[i])} for i in range(60) if wrong[i]]
    for x in mis: print(f"   MISS {x['test_id']} [{x['difficulty']}] exp={x['expected']} pred={x['predicted']} review={x['needs_review']} | {x['text']}")
    res[name] = {"accuracy": a, "ci95": [lo, hi], "macro_f1": f, "per_class": per, "by_difficulty": diff, "confusion": cm.tolist(),
                 "needs_review_rate": float(fl.mean()), "wrong_flagged": int((wrong & fl).sum()), "wrong_total": int(wrong.sum()), "k": k, "margin": mg, "misclassified": mis}

score_test("E5-INT8 100 refs (k=3, preset)", R, Rl, k1, mg1)
score_test(f"E5-INT8 160 refs (k={k2}, final)", R2, R2l, k2, mg2)

# TF-IDF char n-gram baseline, same top-k scheme, same two reference sets
def tfidf_eval(name, ref_texts, ref_lab, k):
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True).fit(ref_texts + [t["text"] for t in test])
    A = vec.transform(ref_texts); B = vec.transform([t["text"] for t in test]); S = (B @ A.T).toarray()
    p = class_scores(S, ref_lab, k).argmax(1); a, f, _ = metrics(Tl, p)
    res[name] = {"accuracy": a, "macro_f1": f, "k": k}; print(f"\n[{name}] acc={a:.4f} macroF1={f:.4f}")
tfidf_eval("TF-IDF char2-4 100 refs (k=3)", [r["text"] for r in reps], Rl, 3)
tfidf_eval(f"TF-IDF char2-4 160 refs (k={k2})", [r["text"] for r in reps] + [r["text"] for r in val], R2l, k2)

json.dump({"val2_100refs_by_k": {str(k): {"acc": a, "macro_f1": f} for k, (a, f) in valA.items()},
           "loo_160": {str(k): {"acc": a, "macro_f1": f} for k, (a, f) in loo2.items()}, "final": {"k": k2, "margin": mg2},
           "test2": res}, open(f"{ev2}/results_step5.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
open(GUARD, "w").write("TEST2 scored once on this machine. Do not tune on it.\n")
print("\nsaved eval2/results_step5.json")

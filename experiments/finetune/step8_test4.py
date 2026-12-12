"""ONE-SHOT final evaluation on TEST4 (human-written). Deployed path (e5_engine.analyze, batch=1) with frozen settings:
 model=ft_base_final fp32 ONNX, CATEGORY_THRESHOLD=0.70. Excluded before scoring by pre-registered rule (cos>=0.92 to existing data): TG-09, TH-11.
 Baseline for context: the previous numpy hybrid classifier on the same items."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
MARK = HERE + "/../eval4/TEST4_ALREADY_SCORED.txt"
if os.path.exists(MARK):
    raise SystemExit("TEST4 was already scored once. Refusing to score again.\n" + open(MARK, encoding="utf-8").read())
sys.path.insert(0, HERE + "/handoff")
import e5_engine
LAB = ["bug_report", "feature_request", "praise", "other"]
EXCL = {"TG-09", "TH-11"}
rows = [r for r in json.load(open(HERE + "/../eval4/test4_raw.json", encoding="utf-8")) if r["id"] not in EXCL]
a = e5_engine.get_engine(); assert a.ft is not None, "fine-tuned model not loaded"
y = np.array([LAB.index(r["category"]) for r in rows]); P, REV, KW = [], [], []
for r in rows:
    o = e5_engine.analyze(r["text"]); P.append(LAB.index(o["category"])); REV.append(o["needs_review"])
p = np.array(P); rev = np.array(REV)
q = np.array([LAB.index(a.clf.classify(r["text"], a.enc.encode([r["text"]])[0])["category"]) for r in rows])   # old hybrid, batch=1
def macro(y, p):
    f = []
    for c in range(4):
        tp = ((y == c) & (p == c)).sum(); fp = ((y != c) & (p == c)).sum(); fn = ((y == c) & (p != c)).sum()
        pr = tp / (tp + fp) if tp + fp else 0; rc = tp / (tp + fn) if tp + fn else 0; f.append(2 * pr * rc / (pr + rc) if pr + rc else 0)
    return float(np.mean(f)), [round(float(x), 3) for x in f]
def wilson(k, n, z=1.96):
    pp = k / n; d = 1 + z * z / n; c = pp + z * z / (2 * n); h = z * np.sqrt(pp * (1 - pp) / n + z * z / (4 * n * n)); return round((c - h) / d, 3), round((c + h) / d, 3)
out = {"n": len(rows), "excluded": sorted(EXCL)}
for name, pr in (("FINAL fine-tuned e5-base", p), ("previous hybrid (E5+TF-IDF LogReg)", q)):
    mf, per = macro(y, pr); acc = float((pr == y).mean()); cm = np.zeros((4, 4), int)
    for u, v in zip(y, pr): cm[u, v] += 1
    print(f"\n[{name}] n={len(y)} acc={acc:.3f} (95% CI {wilson(int((pr==y).sum()), len(y))}) macroF1={mf:.3f} per-class F1 {dict(zip(LAB, per))}\n{cm}")
    out[name] = {"accuracy": acc, "ci95": wilson(int((pr == y).sum()), len(y)), "macro_f1": mf, "per_class_f1": per, "confusion": cm.tolist()}
    if name.startswith("FINAL"):
        w = pr != y
        print(f"needs_review rate {rev.mean():.0%}; errors flagged {(w & rev).sum()}/{w.sum()}; correct flagged {(~w & rev).sum()}/{(~w).sum()}; accuracy of unflagged {((~w)[~rev]).mean():.3f} (n={(~rev).sum()})")
        out[name].update(needs_review_rate=float(rev.mean()), errors_flagged=int((w & rev).sum()), errors=int(w.sum()), unflagged_accuracy=float((~w)[~rev].mean()))
        for au in sorted({r["author"] for r in rows}):
            k = np.array([r["author"] == au for r in rows]); print(f"   {au}: n={int(k.sum())} acc={float((pr[k]==y[k]).mean()):.3f}")
        out["wrong_final"] = [{"id": r["id"], "expected": r["category"], "predicted": LAB[pi], "text": r["text"]} for r, pi, ww in zip(rows, pr, w) if ww]
json.dump(out, open(HERE + "/../eval4/results_test4.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
open(MARK, "w", encoding="utf-8").write("TEST4 scored once. Settings: ft_base_final fp32, threshold 0.70, excluded TG-09/TH-11. Do not re-run or tune on these results.\n")
print("\nsaved eval4/results_test4.json")

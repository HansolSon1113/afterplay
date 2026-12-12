"""Build the final TEST3 file with exclusion rules fixed BEFORE any scoring."""
import csv, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e5_embed import E5
d = json.load(open("../eval3/raw_both.json", encoding="utf-8"))
reps = json.load(open("../eval/representative_100.json", encoding="utf-8")); val = json.load(open("../eval2/val2_60.json", encoding="utf-8")); t2 = json.load(open("../eval2/test2_60.json", encoding="utf-8")); oldv = json.load(open("../eval/validation_60.json", encoding="utf-8"))
trt = [r["text"] for r in reps + val + t2 + oldv]
m = E5(model_file="model_int8.onnx"); TR = m.encode(trt)
MANUAL = {("claude", "T3-023"): "label ambiguous (question vs bug)", ("gpt", "T3-009"): "label ambiguous (question/complaint/request)"}
rows, excl = [], []
for src in ("claude", "gpt"):
    X = np.load(f"../eval3/emb_{src}.npy"); mx = (X @ TR.T).max(1); arg = (X @ TR.T).argmax(1)
    for r, s, a in zip(d[src], mx, arg):
        why = MANUAL.get((src, r["id"]))
        if s >= 0.92: why = f"similar to training item (cos={s:.3f}): {trt[a][:40]}"
        if why: excl.append({"source": src, "id": r["id"], "category": r["category"], "reason": why, "text": r["text"]}); continue
        rows.append({"id": ("C-" if src == "claude" else "G-") + r["id"][3:], "text": r["text"], "category": r["category"], "author": src, "persona": r["persona"], "channel": r["channel"]})
with open("../eval3/TEST3_final.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
json.dump(excl, open("../eval3/TEST3_exclusions.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
import collections
print("kept", len(rows), dict(collections.Counter(r["category"] for r in rows)), dict(collections.Counter(r["author"] for r in rows)))
print("excluded", len(excl))
for e in excl: print("  -", e["source"], e["id"], e["category"], "|", e["reason"])

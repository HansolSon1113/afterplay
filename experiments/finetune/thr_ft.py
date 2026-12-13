"""needs_review threshold for the fine-tuned classifier, chosen on base1 dev probs (TEST3, model trained WITHOUT it). Fixed before TEST4."""
import csv, io, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
LAB = ["bug_report", "feature_request", "praise", "other"]
P = np.load(HERE + "/ft_base1/dev_probs.npy")
rows = list(csv.DictReader(io.StringIO(open(HERE + "/../eval3/TEST3_final.csv", "rb").read().decode("utf-8-sig"))))
y = np.array([LAB.index(r["category"]) for r in rows]); p = P.argmax(1); c = P.max(1); ok = p == y
print("acc", ok.mean().round(3), "| conf correct mean", c[ok].mean().round(3), "wrong mean", c[~ok].mean().round(3))
for t in (0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85):
    f = c < t; print(f"thr {t}: flagged {f.mean():.0%}  errors caught {(f & ~ok).sum()}/{(~ok).sum()}  correct flagged {(f & ok).sum()}/{ok.sum()}  acc of unflagged {ok[~f].mean():.3f}")

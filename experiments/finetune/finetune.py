"""Full fine-tuning of multilingual-e5-small as a 4-class feedback classifier (CPU friendly).

python finetune.py --name run1 --epochs 5 --lr 3e-5 --seed 0 [--add-dev]
Train: rep100 + VAL2 + TEST2 + GPT train (392, near-TEST3 removed).  Dev (monitoring only): TEST3 (116).
--add-dev also trains on TEST3 (final model; then only TEST4 is a fair test).
"""
import argparse, csv, io, json, os, random, time
import numpy as np
import torch, torch.nn as nn
from transformers import AutoModel, AutoTokenizer

LAB = ["bug_report", "feature_request", "praise", "other"]
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--name", default="run"); ap.add_argument("--epochs", type=int, default=5)
ap.add_argument("--lr", type=float, default=3e-5); ap.add_argument("--head-lr", type=float, default=1e-3)
ap.add_argument("--bs", type=int, default=16); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--max-len", type=int, default=128); ap.add_argument("--smooth", type=float, default=0.1)
ap.add_argument("--add-dev", action="store_true"); ap.add_argument("--no-gpt", action="store_true")
ap.add_argument("--model", default="intfloat/multilingual-e5-small")
ap.add_argument("--extra", default="", help="extra train json (list of {text,category}) e.g. human data")
a = ap.parse_args()
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.set_num_threads(os.cpu_count())


def load(p):
    d = json.load(open(p, encoding="utf-8")); d = d if isinstance(d, list) else next(v for v in d.values() if isinstance(v, list))
    return [(r["text"], next(r[k] for k in ("category", "expected_category", "expected", "label") if k in r)) for r in d]


train = load(HERE + "/../eval/representative_100.json") + load(HERE + "/../eval2/val2_60.json") + load(HERE + "/../eval2/test2_60.json")
if not a.no_gpt:
    train += load(HERE + "/../eval3/train_clean.json")
if a.extra:
    train += load(a.extra)
rows = list(csv.DictReader(io.StringIO(open(HERE + "/../eval3/TEST3_final.csv", "rb").read().decode("utf-8-sig"))))
dev = [(r["text"], r["category"]) for r in rows]
if a.add_dev:
    train += dev
print(f"train {len(train)} dev {len(dev)}", {c: sum(l == c for _, l in train) for c in LAB}, flush=True)

NAME = a.model
tok = AutoTokenizer.from_pretrained(NAME)
enc = AutoModel.from_pretrained(NAME)


class Clf(nn.Module):
    def __init__(self):
        super().__init__(); self.enc = enc; self.drop = nn.Dropout(0.1); self.head = nn.Linear(enc.config.hidden_size, 4)

    def embed(self, ids, mask):
        h = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state
        m = mask.unsqueeze(-1).float(); return (h * m).sum(1) / m.sum(1).clamp(min=1)

    def forward(self, ids, mask):
        return self.head(self.drop(self.embed(ids, mask)))


model = Clf()


def batchify(items):
    b = tok(["query: " + t for t, _ in items], padding=True, truncation=True, max_length=a.max_len, return_tensors="pt")
    return b["input_ids"], b["attention_mask"], torch.tensor([LAB.index(l) for _, l in items])


def evaluate(items):
    model.eval(); P = []
    with torch.no_grad():
        for i in range(0, len(items), 32):
            ids, mask, _ = batchify(items[i:i + 32]); P.append(torch.softmax(model(ids, mask), -1).numpy())
    P = np.concatenate(P); y = np.array([LAB.index(l) for _, l in items]); p = P.argmax(1)
    f = []
    for c in range(4):
        tp = ((p == c) & (y == c)).sum(); pr = tp / max(1, (p == c).sum()); rc = tp / max(1, (y == c).sum()); f.append(0 if pr + rc == 0 else 2 * pr * rc / (pr + rc))
    cm = np.zeros((4, 4), int)
    for u, v in zip(y, p): cm[u, v] += 1
    return float((p == y).mean()), float(np.mean(f)), P, cm


opt = torch.optim.AdamW([{"params": model.enc.parameters(), "lr": a.lr}, {"params": model.head.parameters(), "lr": a.head_lr}], weight_decay=0.01)
steps = a.epochs * ((len(train) + a.bs - 1) // a.bs); warm = max(1, int(0.1 * steps))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (steps - s) / max(1, steps - warm)))
lossf = nn.CrossEntropyLoss(label_smoothing=a.smooth)
hist = []; step = 0; t0 = time.time()
for ep in range(1, a.epochs + 1):
    model.train(); idx = list(range(len(train))); random.shuffle(idx); tot = 0
    for i in range(0, len(idx), a.bs):
        ids, mask, y = batchify([train[j] for j in idx[i:i + a.bs]])
        loss = lossf(model(ids, mask), y); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); opt.zero_grad(); tot += float(loss) * len(y); step += 1
    acc, mf, P, cm = evaluate(dev)
    hist.append({"epoch": ep, "train_loss": tot / len(train), "dev_acc": acc, "dev_macro_f1": mf})
    print(f"ep{ep} loss={tot/len(train):.3f} dev(TEST3) acc={acc:.3f} F1={mf:.3f} [{time.time()-t0:.0f}s]", flush=True)
print("confusion (rows=true):\n", cm, flush=True)
out = HERE + f"/ft_{a.name}"; os.makedirs(out, exist_ok=True)
torch.save(model.state_dict(), out + "/model.pt"); tok.save_pretrained(out + "/tok")
np.save(out + "/dev_probs.npy", P)
json.dump({"args": vars(a), "history": hist, "n_train": len(train)}, open(out + "/log.json", "w"), indent=1)
print("saved", out, flush=True)

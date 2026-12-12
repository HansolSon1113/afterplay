import json, os, sys, hashlib, shutil
import numpy as np, torch, torch.nn as nn
from transformers import AutoModel
import onnxruntime as ort
from tokenizers import Tokenizer
HERE = os.path.dirname(os.path.abspath(__file__)); name = sys.argv[1]; run = f"{HERE}/ft_{name}"
args = json.load(open(run + "/log.json"))["args"]
class Clf(nn.Module):
    def __init__(self):
        super().__init__(); self.enc = AutoModel.from_pretrained(args["model"]); self.drop = nn.Dropout(0.1); self.head = nn.Linear(self.enc.config.hidden_size, 4)
    def forward(self, ids, mask):
        h = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state
        m = mask.unsqueeze(-1).float(); return self.head((h * m).sum(1) / m.sum(1).clamp(min=1))
model = Clf(); model.load_state_dict(torch.load(run + "/model.pt")); model.eval()
out = run + "/onnx"; os.makedirs(out, exist_ok=True)
ids = torch.randint(5, 1000, (2, 12)); mask = torch.ones_like(ids)
torch.onnx.export(model, (ids, mask), out + "/model.onnx", input_names=["input_ids", "attention_mask"], output_names=["logits"],
                  dynamic_axes={"input_ids": {0: "b", 1: "l"}, "attention_mask": {0: "b", 1: "l"}, "logits": {0: "b"}}, opset_version=17, dynamo=False)
shutil.copy(run + "/tok/tokenizer.json", out + "/tokenizer.json")
tk = Tokenizer.from_file(out + "/tokenizer.json"); tk.enable_truncation(256)
s = ort.InferenceSession(out + "/model.onnx", providers=["CPUExecutionProvider"])
d = 0
for t in ["보스전에서 회피 버튼을 누르면 캐릭터가 멈춰요", "ost 들으려고 켜놓음", "출시일 언제예요?", "ㅋㅋ"]:
    e = tk.encode("query: " + t); a = np.array([e.ids]); m = np.array([e.attention_mask])
    with torch.no_grad(): ref = model(torch.tensor(a), torch.tensor(m)).numpy()
    d = max(d, float(np.abs(ref - s.run(None, {"input_ids": a, "attention_mask": m})[0]).max()))
print("max|diff| torch vs onnx:", d)
h = hashlib.sha256(open(out + "/model.onnx", "rb").read()).hexdigest()
print("size MB", round(os.path.getsize(out + "/model.onnx") / 1e6), "sha256", h)
json.dump({"model_sha256": h, "tokenizer_sha256": hashlib.sha256(open(out + "/tokenizer.json", "rb").read()).hexdigest()}, open(out + "/sha.json", "w"))

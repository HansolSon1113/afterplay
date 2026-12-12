"""Download the pinned E5 files and verify sha256 (run at Docker build time, not at runtime).
Usage: python download_model.py /opt/models/e5
"""
import hashlib, os, shutil, sys
from huggingface_hub import hf_hub_download

OUT = sys.argv[1] if len(sys.argv) > 1 else "model/onnx"
FILES = [
    # (repo, revision, file in repo, target name, sha256)
    ("Xenova/multilingual-e5-small", "761b726dd34fb83930e26aab4e9ac3899aa1fa78", "onnx/model_quantized.onnx", "model_int8.onnx", "f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193"),
    ("intfloat/multilingual-e5-small", "614241f622f53c4eeff9890bdc4f31cfecc418b3", "onnx/tokenizer.json", "tokenizer.json", "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39"),
]
os.makedirs(OUT, exist_ok=True)
for repo, rev, name, target, sha in FILES:
    p = hf_hub_download(repo, name, revision=rev)
    got = hashlib.sha256(open(p, "rb").read()).hexdigest()
    if got != sha:
        raise SystemExit(f"sha256 mismatch for {target}: {got} != {sha}")
    shutil.copy(p, os.path.join(OUT, target))
    print("ok", target, got[:12])

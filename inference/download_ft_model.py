"""Download the fine-tuned classifier (ONNX fp32 + tokenizer) at Docker build time and verify sha256.
Usage: python download_ft_model.py /opt/models/ft
"""
import hashlib, os, sys, urllib.request

OUT = sys.argv[1] if len(sys.argv) > 1 else "ft"
BASE = os.getenv("FT_MODEL_URL_BASE", "https://github.com/Gayoung-Lim/afterplay/releases/download/model-v1")
FILES = [
    ("model.onnx", "d396eebf392e399a22a4ab9ae4ca2666f0d4f7c0bc8e921ef0c64e38d96b2719"),
    ("tokenizer.json", "cad551d5600a84242d0973327029452a1e3672ba6313c2a3c3d69c4310e12719"),
]
os.makedirs(OUT, exist_ok=True)
for name, sha in FILES:
    dst = os.path.join(OUT, name)
    urllib.request.urlretrieve(f"{BASE}/{name}", dst)
    h = hashlib.sha256()
    with open(dst, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != sha:
        raise SystemExit(f"sha256 mismatch for {name}: {h.hexdigest()} != {sha}")
    print("ok", name, os.path.getsize(dst) // 1_000_000, "MB")

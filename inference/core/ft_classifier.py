"""Fine-tuned multilingual-e5-base category classifier (ONNX fp32, CPU).

One text at a time (batch=1): same input always gives the same output. Model + tokenizer are
loaded once per Lambda execution environment. Labels: bug_report, feature_request, praise, other.
"""
import os

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

CATS = ["bug_report", "feature_request", "praise", "other"]
FT_MODEL_DIR = os.getenv("FT_MODEL_DIR", "/opt/models/ft")
FT_MODEL_FILE = os.getenv("FT_MODEL_FILE", "model.onnx")
NEEDS_REVIEW_THRESHOLD = float(os.getenv("CATEGORY_THRESHOLD", "0.70"))  # fixed on dev data before the final test
MIN_CHARS = 5
MAX_TOKENS = 256


def available():
    return os.path.exists(os.path.join(FT_MODEL_DIR, FT_MODEL_FILE)) and os.path.exists(os.path.join(FT_MODEL_DIR, "tokenizer.json"))


class FTClassifier:
    def __init__(self):
        self.tok = Tokenizer.from_file(os.path.join(FT_MODEL_DIR, "tokenizer.json"))
        self.tok.enable_truncation(MAX_TOKENS)
        so = ort.SessionOptions()
        so.intra_op_num_threads = int(os.getenv("ORT_INTRA_OP_THREADS", "2"))
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(os.path.join(FT_MODEL_DIR, FT_MODEL_FILE), so, providers=["CPUExecutionProvider"])

    def probabilities(self, text):
        e = self.tok.encode("query: " + text)
        ids = np.array([e.ids], dtype=np.int64)
        mask = np.array([e.attention_mask], dtype=np.int64)
        logits = self.sess.run(None, {"input_ids": ids, "attention_mask": mask})[0][0].astype(np.float64)
        z = np.exp(logits - logits.max())
        return z / z.sum()

    def classify(self, text):
        p = self.probabilities(text)
        i = int(p.argmax())
        conf = float(p[i])
        review = conf < NEEDS_REVIEW_THRESHOLD or len(text.strip()) < MIN_CHARS
        return {"category": CATS[i], "category_confidence": round(conf, 4), "needs_review": bool(review),
                "probabilities": {c: round(float(x), 4) for c, x in zip(CATS, p)}}

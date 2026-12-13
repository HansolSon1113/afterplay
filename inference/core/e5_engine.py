"""E5 analysis engine used by services/analysis_service.py (replaces the former Qwen + sentiment engines).

Returns category, category_confidence, category_probabilities, needs_review, keywords, summary, evidence,
similar_feedback and the embedding (base64 float16) for storage. No sentiment.
Load once per Lambda execution environment (module level), reuse while warm.
"""
import base64
import os

import numpy as np

from core.analyzer import Analyzer

MODEL_FILE = os.getenv("E5_MODEL_FILE", "model_int8.onnx")
_engine = None


def get_engine():
    global _engine
    if _engine is None:
        _engine = Analyzer(model_file=MODEL_FILE)
    return _engine


def encode_embedding(vec):
    """384 floats -> base64 float16 string (~1 KB) for DynamoDB (no Decimal conversion needed)."""
    return base64.b64encode(np.asarray(vec, dtype=np.float16).tobytes()).decode("ascii")


def decode_embedding(s):
    v = np.frombuffer(base64.b64decode(s), dtype=np.float16).astype(np.float32)
    return v / np.linalg.norm(v)


def analyze(masked_text, recent_records=None):
    """recent_records: list of stored items (need request_id, input, category, embedding_b64) from
    repository.get_recent_feedback(); used for similar-report search."""
    cands = None
    if recent_records:
        recs = [r for r in recent_records if r.get("embedding_b64")]
        if recs:
            cands = ([r["request_id"] for r in recs], np.stack([decode_embedding(r["embedding_b64"]) for r in recs]),
                     [r.get("summary") or r["input"] for r in recs], [r["category"] for r in recs])
    r = get_engine().analyze(masked_text, candidates=cands)
    emb = r.pop("_embedding")
    r["embedding_b64"] = encode_embedding(emb)
    return r

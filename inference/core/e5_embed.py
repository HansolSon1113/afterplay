"""multilingual-e5-small ONNX embedder (CPU, no torch).
Pipeline: "query: " + text -> tokenizer -> ONNX -> attention-masked mean pooling -> L2 normalize (384-d).
"""
import json
import os
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.getenv("E5_MODEL_DIR", os.path.join(HERE, "model", "onnx"))
PREFIX = "query: "


class E5:
    def __init__(self, model_file="model.onnx", max_len=512, threads=4):
        self.tok = Tokenizer.from_file(os.path.join(MODEL_DIR, "tokenizer.json"))
        self.tok.enable_truncation(max_length=max_len)
        self.tok.enable_padding(pad_id=1, pad_token="<pad>")  # XLM-R pad id = 1
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(os.path.join(MODEL_DIR, model_file), so,
                                         providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.sess.get_inputs()}

    def encode(self, texts, batch=16):
        out = []
        for i in range(0, len(texts), batch):
            enc = self.tok.encode_batch([PREFIX + t for t in texts[i:i + batch]])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.inputs:
                feed["token_type_ids"] = np.zeros_like(ids)
            hidden = self.sess.run(None, feed)[0]                      # [B, L, 384]
            m = mask[:, :, None].astype(np.float32)
            pooled = (hidden * m).sum(1) / np.clip(m.sum(1), 1e-9, None)
            pooled /= np.linalg.norm(pooled, axis=1, keepdims=True)
            out.append(pooled.astype(np.float32))
        return np.vstack(out)

"""Fine-tuned BERT expense classifier, served with ONNX Runtime."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .tokenizer import WordPiece

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"


class ExpenseClassifier:
    def __init__(self, model_dir: str | Path = MODEL_DIR):
        import onnxruntime as ort

        d = Path(model_dir)
        self.labels = json.loads((d / "labels.json").read_text())
        cfg = json.loads((d / "config.json").read_text()) if (d / "config.json").exists() else {}
        self.tok = WordPiece(d / "vocab.txt", max_len=cfg.get("max_len", 128))
        self.sess = ort.InferenceSession(str(d / "expense_bert.onnx"), providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.sess.get_inputs()}
        self.info = cfg

    def predict(self, texts: list[str]) -> list[dict]:
        enc = [self.tok.encode(t) for t in texts]
        feed = {"input_ids": np.array([e[0] for e in enc], np.int64),
                "attention_mask": np.array([e[1] for e in enc], np.int64)}
        if "token_type_ids" in self.inputs:
            feed["token_type_ids"] = np.zeros_like(feed["input_ids"])
        logits = self.sess.run(None, feed)[0]
        probs = np.exp(logits - logits.max(1, keepdims=True))
        probs /= probs.sum(1, keepdims=True)
        out = []
        for p in probs:
            order = np.argsort(-p)
            out.append({"category": self.labels[order[0]], "confidence": float(p[order[0]]),
                        "top3": [{"category": self.labels[i], "p": round(float(p[i]), 4)} for i in order[:3]]})
        return out

    def __call__(self, text: str) -> dict:
        return self.predict([text])[0]

"""
Fine-tune BERT on receipt text and export it for the app.

    pip install -r requirements-train.txt
    python data/generate.py --text --n 6000
    python train.py                                   # ~15 min on a laptop CPU

Writes models/: expense_bert.onnx (int8), vocab.txt, labels.json, config.json, metrics.json
and docs/confusion_matrix.png. Metrics are computed with the exported ONNX model and the
app's own tokenizer, i.e. exactly what the Flask app runs.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def load(split):
    return [json.loads(line) for line in open(ROOT / "data" / "text" / f"{split}.jsonl")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/bert_uncased_L-4_H-512_A-8", help="BERT checkpoint (BERT-small by default)")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--out", default=str(ROOT / "models"))
    a = ap.parse_args()
    torch.manual_seed(0); random.seed(0); np.random.seed(0)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    labels = json.loads((ROOT / "data" / "text" / "labels.json").read_text())
    lid = {l: i for i, l in enumerate(labels)}
    train, val = load("train"), load("val")
    tests = {"test": load("test"), "test_hard": load("test_hard")}

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=len(labels),
                                                               id2label=dict(enumerate(labels)), label2id=lid)

    def batches(rows, shuffle):
        def collate(b):
            enc = tok([r["text"] for r in b], truncation=True, max_length=a.max_len, padding=True, return_tensors="pt")
            enc["labels"] = torch.tensor([lid[r["label"]] for r in b])
            return enc
        return DataLoader(rows, batch_size=a.batch, shuffle=shuffle, collate_fn=collate)

    def evaluate(rows):
        model.eval()
        preds = []
        with torch.no_grad():
            for b in batches(rows, False):
                b.pop("labels")
                preds += model(**b).logits.argmax(-1).tolist()
        return accuracy_score([lid[r["label"]] for r in rows], preds)

    dl = batches(train, True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * len(dl)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    best, best_state, history = -1, None, []
    t0 = time.time()
    for ep in range(a.epochs):
        model.train()
        total = 0.0
        for i, b in enumerate(dl):
            loss = model(**b).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            total += loss.item()
            if i % 50 == 0:
                print(f"epoch {ep + 1} step {i}/{len(dl)} loss {loss.item():.4f}", flush=True)
        acc = evaluate(val)
        history.append({"epoch": ep + 1, "train_loss": round(total / len(dl), 4), "val_acc": round(acc, 4)})
        print(history[-1], f"{time.time() - t0:.0f}s", flush=True)
        if acc > best:
            best, best_state = acc, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()

    # ---------------------------------------------------------------- export ONNX + int8
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "_fp32.onnx"
    dummy = tok(["sample receipt"], return_tensors="pt", padding="max_length", max_length=a.max_len)
    names = ["input_ids", "attention_mask", "token_type_ids"]
    args = tuple(dummy[n] for n in names)
    dyn = {n: {0: "batch", 1: "seq"} for n in names} | {"logits": {0: "batch"}}
    try:
        torch.onnx.export(model, args, str(tmp), input_names=names, output_names=["logits"],
                          dynamic_axes=dyn, opset_version=17, dynamo=False)
    except TypeError:  # older torch without the dynamo flag
        torch.onnx.export(model, args, str(tmp), input_names=names, output_names=["logits"],
                          dynamic_axes=dyn, opset_version=17)
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(str(tmp), str(out / "expense_bert.onnx"), weight_type=QuantType.QInt8)
    tmp.unlink()
    for extra in out.glob("_fp32.onnx*"):
        extra.unlink()
    # vocab.txt for the app's WordPiece tokenizer (written directly: newer tokenizers may only save tokenizer.json)
    vocab = sorted(tok.get_vocab().items(), key=lambda kv: kv[1])
    (out / "vocab.txt").write_text("\n".join(t for t, _ in vocab) + "\n", encoding="utf-8")
    (out / "labels.json").write_text(json.dumps(labels))
    (out / "config.json").write_text(json.dumps({"base_model": a.model, "max_len": a.max_len, "labels": labels,
                                                 "epochs": a.epochs, "train_samples": len(train)}, indent=2))

    # ---------------------------------------------------------------- evaluate the deployed artifact
    from expense.classifier import ExpenseClassifier
    clf = ExpenseClassifier(out)
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    base = LogisticRegression(max_iter=3000, C=4).fit(vec.fit_transform([r["text"] for r in train]), [r["label"] for r in train])
    metrics = {"base_model": a.model, "history": history, "val_acc_best": round(best, 4)}
    for name, rows in tests.items():
        y = [r["label"] for r in rows]
        pred = [p["category"] for i in range(0, len(rows), 64) for p in clf.predict([r["text"] for r in rows[i:i + 64]])]
        bpred = base.predict(vec.transform([r["text"] for r in rows]))
        metrics[name] = {
            "bert_accuracy": round(accuracy_score(y, pred), 4), "bert_macro_f1": round(f1_score(y, pred, average="macro"), 4),
            "tfidf_accuracy": round(accuracy_score(y, bpred), 4), "tfidf_macro_f1": round(f1_score(y, bpred, average="macro"), 4),
            "per_class_f1": dict(zip(labels, [round(x, 3) for x in f1_score(y, pred, labels=labels, average=None)])),
            "n": len(rows),
        }
        if name == "test_hard":
            cm = confusion_matrix(y, pred, labels=labels)
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(7, 6))
            ax.imshow(cm, cmap="Blues")
            ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
            ax.set_yticks(range(len(labels)), labels)
            for i in range(len(labels)):
                for j in range(len(labels)):
                    ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
            ax.set_xlabel("predicted"); ax.set_ylabel("true")
            ax.set_title("Hard test set (unseen items, no shop-type words)")
            fig.tight_layout()
            (ROOT / "docs").mkdir(exist_ok=True)
            fig.savefig(ROOT / "docs" / "confusion_matrix.png", dpi=120)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: v for k, v in metrics.items() if k != "history"}, indent=2))
    size = (out / "expense_bert.onnx").stat().st_size / 1e6
    print(f"model size {size:.1f} MB")


if __name__ == "__main__":
    main()

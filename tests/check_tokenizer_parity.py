"""CI check: the app's pure-Python WordPiece tokenizer must match Hugging Face exactly."""
import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from expense.tokenizer import WordPiece  # noqa: E402

hf = AutoTokenizer.from_pretrained(sys.argv[1] if len(sys.argv) > 1 else "google/bert_uncased_L-4_H-512_A-8")
ours = WordPiece(ROOT / "models" / "vocab.txt", max_len=128)
texts = [json.loads(l)["text"] for l in open(ROOT / "data" / "text" / "test.jsonl")][:300]
texts += ["Café Crème — 2×€3,50", "naïve résumé", "TOTAL £1,234.56", "東京 ramen 🍜", "ATM fee!!!", ""]
bad = 0
for t in texts:
    a = hf(t, truncation=True, max_length=128, padding="max_length")["input_ids"]
    b, _ = ours.encode(t)
    if a != b:
        bad += 1
        print("MISMATCH:", repr(t[:80]))
print(f"{len(texts) - bad}/{len(texts)} identical")
sys.exit(1 if bad else 0)

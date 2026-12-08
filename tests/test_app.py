import json
import shutil
from pathlib import Path

import cv2
import pytest

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"
TRUTH = json.loads((SAMPLES / "ground_truth.json").read_text())
MODEL = ROOT / "models" / "expense_bert.onnx"
needs_tesseract = pytest.mark.skipif(shutil.which("tesseract") is None, reason="tesseract not installed")
needs_model = pytest.mark.skipif(not MODEL.exists(), reason="model not trained yet (run the train workflow)")


# ------------------------------------------------------------------ OCR
@needs_tesseract
def test_ocr_fields_on_sample_receipts():
    from expense.ocr import read_receipt
    ok = 0
    for g in TRUTH:
        r = read_receipt(cv2.imread(str(SAMPLES / g["file"])))
        ok += r.merchant.lower() == g["merchant"].lower() and r.date == g["date"] and r.total == g["total"]
    assert ok / len(TRUTH) >= 0.85


@pytest.mark.parametrize("text,total", [("SUBTOTAL 10.00\nTAX 1.00\nTOTAL 11.00", 11.0),
                                        ("TOTAL 1,200.12", 1200.12), ("Amount due 1.234,56", 1234.56),
                                        ("Coffee 3.50\nCake 4.25", 4.25)])
def test_total_parsing(text, total):
    from expense.ocr import parse_total
    assert parse_total(text.splitlines()) == total


@pytest.mark.parametrize("text,iso", [("Date: 21/09/2026", "2026-09-21"), ("2026-07-13 08:44", "2026-07-13"),
                                      ("06 Apr 2026", "2026-04-06"), ("no date here", None)])
def test_date_parsing(text, iso):
    from expense.ocr import parse_date
    assert parse_date(text) == iso


# ------------------------------------------------------------------ tokenizer
def test_wordpiece_basics(tmp_path):
    from expense.tokenizer import WordPiece
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "total", "un", "##lead", "##ed", "9", "##5", ".", "cafe"]
    (tmp_path / "v.txt").write_text("\n".join(vocab))
    tok = WordPiece(tmp_path / "v.txt", max_len=10)
    ids, mask = tok.encode("TOTAL Unleaded 95. Café xyz")
    assert ids[:9] == [2, 4, 5, 6, 7, 8, 9, 10, 11]  # cafe after accent stripping
    assert ids[9] == 3 and sum(mask) == 10           # truncated + [SEP]


# ------------------------------------------------------------------ trained model
@needs_model
def test_bert_on_hard_examples():
    from expense.classifier import ExpenseClassifier
    clf = ExpenseClassifier()
    cases = {"Mozzarella\nBaby spinach\nCanned tuna\nTOTAL 12.40": "groceries",
             "Diesel 41.0L\nAdBlue 10L\nTOTAL 88.10": "auto",
             "Ibuprofen 200mg\nCough syrup\nTOTAL 9.80": "health",
             "Room 2 nights\nCity tax\nTOTAL 310.00": "travel"}
    for text, cat in cases.items():
        assert clf(text)["category"] == cat, text


@needs_model
@needs_tesseract
def test_end_to_end_samples():
    from expense.classifier import ExpenseClassifier
    from expense.ocr import read_receipt
    clf = ExpenseClassifier()
    ok = sum(clf(read_receipt(cv2.imread(str(SAMPLES / g["file"]))).text)["category"] == g["category"] for g in TRUTH)
    assert ok / len(TRUTH) >= 0.85


# ------------------------------------------------------------------ API (stub model, so it runs without training)
class Stub:
    info = {"base_model": "stub"}
    labels = ["groceries", "auto"]

    def __call__(self, text):
        return {"category": "groceries", "confidence": 0.9, "top3": [{"category": "groceries", "p": 0.9}]}


@pytest.fixture()
def client(monkeypatch):
    import app as webapp
    monkeypatch.setattr(webapp, "_clf", Stub())
    webapp.app.config["TESTING"] = True
    return webapp.app.test_client()


@needs_tesseract
def test_api_receipts_and_export(client):
    r = client.post("/api/receipts", data={"samples": TRUTH[0]["file"]})
    assert r.status_code == 200
    row = r.get_json()["results"][0]
    assert row["total"] == TRUTH[0]["total"] and row["category"] == "groceries"
    x = client.post("/api/export", json={"rows": [row], "format": "xlsx"})
    assert x.status_code == 200 and x.data[:2] == b"PK"


def test_api_requires_files(client):
    assert client.post("/api/receipts", data={}).status_code == 400

# AI Expense Categorizer

Reads receipts with OCR and categorizes spending (groceries, auto, finance and more) with a fine-tuned BERT model.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![BERT](https://img.shields.io/badge/BERT-fine--tuned-FFD21E?logo=huggingface&logoColor=black)
![OCR](https://img.shields.io/badge/OCR-Tesseract%20%2B%20OpenCV-5C3EE8)
![Flask](https://img.shields.io/badge/Flask-web%20app-000000?logo=flask)
![tests](https://github.com/SyedMZainAI/ai-expense-categorizer/actions/workflows/tests.yml/badge.svg)

> **About this repository:** the original version was built on **real receipts** with a model fine-tuned on
> real transaction data. That code and data are confidential, so they are not published here.
>
> This repo is a **public demo re-implementation** of the same pipeline. The training data and sample receipts
> are **synthetic** (all shops are fictional), and the README reports accuracy on **shops and items the model
> never saw**.

![Demo](docs/demo.gif)

▶️ [Full demo video (MP4)](docs/demo.mp4)

## How it works

```
receipt photo ─► OpenCV (crop paper, deskew, denoise, binarize) ─► Tesseract OCR
              ─► merchant · date · total (parsers)  +  full text ─► fine-tuned BERT ─► category + confidence
```

- **8 categories:** groceries, dining, auto, finance, utilities, health, shopping, travel
- **OCR fields:** merchant, date (several formats), total (prefers the `TOTAL` line, handles `1,234.56` and `1.234,56`)
- **BERT:** `google/bert_uncased_L-4_H-512_A-8` (BERT-small), fine-tuned for sequence classification and
  exported to **ONNX (int8)**. The app runs it with ONNX Runtime and a built-in WordPiece tokenizer, with no
  PyTorch at serving time (tokenizer checked token-for-token against Hugging Face in CI).
- **App:** upload or drag receipts, review the table, **correct a category in one click**, see spending by
  category, and export to **Excel** (with a by-category sheet) or CSV. Low-confidence predictions are flagged.

## Results

Model: **BERT-small** (`google/bert_uncased_L-4_H-512_A-8`), fine-tuned for 3 epochs on 4,800 synthetic receipts
on a free GitHub Actions CPU runner, then exported to **int8 ONNX (29 MB)**. All numbers below come from the
**exported model run by the app's own tokenizer**, i.e. exactly what the app serves.

| Test set (600 receipts each) | Fine-tuned BERT | TF-IDF + logistic regression baseline |
|---|---|---|
| **Unseen shops and unseen items** | **98.7%** accuracy (macro-F1 0.987) | 98.3% |
| **Hard:** unseen items, brand names with no category word | **84.8%** (macro-F1 0.848) | 56.8% |

On ordinary receipts, shop names like *"… Pharmacy"* make the task easy for any model. The **hard set** is where
BERT's pretrained language knowledge pays off: it knows *"Ibuprofen"* is health and *"AdBlue"* is auto without ever
having seen those words on a training receipt, while the keyword baseline drops to near-guessing.

![Confusion matrix on the hard test set](docs/confusion_matrix.png)

**Full pipeline on the 16 sample photos** (photo → OCR → fields → BERT): merchant, date and total read correctly on
**16/16**, category correct on **15/16**. The miss is a two-item basket (butter and avocados) that BERT labels
*dining*. That is why low-confidence rows are flagged and categories can be corrected in one click.
About 0.6 s per receipt on a laptop CPU.

## Quick start

```bash
sudo apt install tesseract-ocr      # macOS: brew install tesseract · Windows: UB-Mannheim installer
git clone https://github.com/SyedMZainAI/ai-expense-categorizer.git
cd ai-expense-categorizer
pip install -r requirements.txt     # no PyTorch needed to run the app
python app.py                       # http://127.0.0.1:5000
```

Docker: `docker build -t expense-ai . && docker run -p 5000:5000 expense-ai`

## Training

```bash
pip install -r requirements-train.txt
python data/generate.py --text --n 6000     # synthetic receipts → data/text/*.jsonl
python train.py                             # fine-tune, export int8 ONNX, evaluate → models/
```

The bundled model was trained by the **`train` GitHub Actions workflow** on a free CPU runner. Re-run it from
*Actions → train*, optionally with another BERT checkpoint (for example `bert-base-uncased` or
`distilbert-base-uncased`).

### The dataset

`data/generate.py` builds receipts from fictional merchants (e.g. *Harvest Pantry*, *Torque Tyres & Service*,
*Beacon Mutual Assurance*) with realistic items, prices, tax, payment lines and simulated **OCR errors**
(`0↔O`, `1↔l`, `rn↔m`, dropped characters).

- **test:** merchants never seen in training, plus **30% of item names held out**
- **test_hard:** the same unseen items, but on brand-style shop names with **no category word** (*"Kestrel"*,
  *"Willow & Wren"*) and generic footers. Only understanding the items solves it.

## API

| Method | Endpoint | |
|---|---|---|
| `POST` | `/api/receipts` | multipart `files=` (one or more images) → merchant, date, total, category, confidence, top-3, OCR text |
| `POST` | `/api/export` | `{rows, format: "xlsx"\|"csv"}` → spreadsheet |
| `GET` | `/api/health` | model info |

## Project structure

```
├── app.py                 Flask app
├── expense/
│   ├── ocr.py             OpenCV preprocessing, Tesseract, merchant/date/total parsing
│   ├── tokenizer.py       WordPiece tokenizer (matches Hugging Face, no torch needed)
│   └── classifier.py      ONNX Runtime inference
├── train.py               fine-tune BERT → int8 ONNX + metrics
├── data/generate.py       synthetic receipts (text + images)
├── models/                trained model, vocab, metrics (committed by CI)
├── samples/               demo receipt photos + ground truth
└── tests/
```

## License

MIT

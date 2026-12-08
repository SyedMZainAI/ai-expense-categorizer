"""
AI Expense Categorizer — Flask app.

    python app.py      -> http://127.0.0.1:5000
"""
from __future__ import annotations

import base64
import io
import os
import uuid
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from flask import Flask, abort, jsonify, render_template, request, send_file, send_from_directory

from expense.ocr import read_receipt

ROOT = Path(__file__).parent
SAMPLES = ROOT / "samples"
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
CATEGORIES = ["groceries", "dining", "auto", "finance", "utilities", "health", "shopping", "travel"]

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 40 * 1024 * 1024
app.json.sort_keys = False
_clf = None


def classifier():
    global _clf
    if _clf is None:
        from expense.classifier import ExpenseClassifier
        _clf = ExpenseClassifier()
    return _clf


def thumb(img, w=360):
    s = w / img.shape[1]
    small = cv2.resize(img, (w, int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    return "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 75])[1]).decode()


def process(name: str, data: bytes) -> dict:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return {"file": name, "error": "Could not read image"}
    f = read_receipt(img)
    pred = classifier()(f.text) if f.text.strip() else {"category": "uncategorized", "confidence": 0, "top3": []}
    return {
        "id": uuid.uuid4().hex[:8], "file": name, "merchant": f.merchant, "date": f.date, "total": f.total,
        "currency": f.currency, "category": pred["category"], "confidence": round(pred["confidence"], 3),
        "top3": pred["top3"], "text": f.text, "thumb": thumb(img),
    }


@app.get("/")
def index():
    samples = sorted(p.name for p in SAMPLES.glob("*.jpg"))
    return render_template("index.html", samples=samples, categories=CATEGORIES)


@app.get("/samples/<path:name>")
def sample(name):
    return send_from_directory(SAMPLES, name)


@app.get("/api/health")
def health():
    try:
        info = classifier().info
        return jsonify(status="ok", model=info.get("base_model", "custom"), labels=classifier().labels)
    except Exception as exc:  # model missing
        return jsonify(status="degraded", error=str(exc)), 503


@app.post("/api/receipts")
def receipts():
    """multipart files=<images...> and/or samples=<name,...>"""
    items = [(f.filename, f.read()) for f in request.files.getlist("files")
             if f.filename and Path(f.filename).suffix.lower() in IMG_EXT]
    for name in filter(None, request.form.get("samples", "").split(",")):
        p = SAMPLES / Path(name).name
        if p.exists():
            items.append((p.name, p.read_bytes()))
    if not items:
        return jsonify(error="Upload at least one receipt image (JPG/PNG)"), 400
    return jsonify(results=[process(n, d) for n, d in items])


@app.post("/api/export")
def export():
    payload = request.get_json(silent=True) or {}
    rows = payload.get("rows") or []
    if not rows:
        return jsonify(error="Nothing to export"), 400
    df = pd.DataFrame([{"Date": r.get("date"), "Merchant": r.get("merchant"), "Category": r.get("category"),
                        "Total": r.get("total"), "Currency": r.get("currency", "$"),
                        "Confidence": r.get("confidence"), "File": r.get("file")} for r in rows])
    if payload.get("format") == "csv":
        return send_file(io.BytesIO(df.to_csv(index=False).encode("utf-8-sig")), mimetype="text/csv",
                         as_attachment=True, download_name="expenses.csv")
    summary = (df.groupby("Category", as_index=False)["Total"].sum().sort_values("Total", ascending=False))
    summary["Share"] = (summary["Total"] / summary["Total"].sum()).round(3)
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        df.to_excel(xw, index=False, sheet_name="Expenses")
        summary.to_excel(xw, index=False, sheet_name="By category")
        for ws in xw.sheets.values():
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width = max(12, min(40, max(len(str(c.value or "")) for c in col) + 2))
    return send_file(io.BytesIO(buf.getvalue()), as_attachment=True, download_name="expenses.xlsx",
                     mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=os.environ.get("FLASK_DEBUG") == "1")

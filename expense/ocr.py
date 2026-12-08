"""Receipt OCR: OpenCV clean-up + Tesseract, then merchant / date / total extraction."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime

import cv2
import numpy as np
import pytesseract


@dataclass
class ReceiptFields:
    merchant: str
    date: str | None
    total: float | None
    currency: str
    text: str
    lines: list[str] = field(default_factory=list)


def preprocess(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    if gray.shape[1] < 1000:
        gray = cv2.resize(gray, None, fx=1000 / gray.shape[1], fy=1000 / gray.shape[1], interpolation=cv2.INTER_CUBIC)
    # find the paper (brightest large region) and crop to it
    _, paper = cv2.threshold(cv2.GaussianBlur(gray, (9, 9), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cnts, _ = cv2.findContours(paper, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        c = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(c) > 0.2 * gray.size:
            (cx, cy), (w, h), angle = cv2.minAreaRect(c)
            if w > h:
                angle -= 90
                w, h = h, w
            if abs(angle) < 15:
                M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
                gray = cv2.warpAffine(gray, M, gray.shape[::-1], flags=cv2.INTER_CUBIC, borderValue=255)
                x0, y0 = int(max(0, cx - w / 2)), int(max(0, cy - h / 2))
                gray = gray[y0:int(cy + h / 2), x0:int(cx + w / 2)]
    gray = cv2.fastNlMeansDenoising(gray, None, h=10)
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 41, 15)


AMOUNT = r"(?<![\d.,])(\d{1,3}(?:[, ]\d{3})+\.\d{2}|\d{1,3}(?:\.\d{3})+,\d{2}|\d+[.,]\d{2})\b"
DATE_PATTERNS = [
    (r"\b(\d{4})-(\d{2})-(\d{2})\b", "%Y-%m-%d"),
    (r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b", "dmy_or_mdy"),
    (r"\b(\d{1,2}) ([A-Za-z]{3}) (\d{4})\b", "%d %b %Y"),
]


def _amount(s: str) -> float:
    s = s.replace(" ", "")
    if re.search(r",\d{2}$", s):
        s = s.replace(".", "").replace(",", ".")
    return float(s.replace(",", ""))


def parse_date(text: str) -> str | None:
    for rx, fmt in DATE_PATTERNS:
        m = re.search(rx, text)
        if not m:
            continue
        try:
            if fmt == "dmy_or_mdy":
                a, b, y = map(int, m.groups())
                d, mo = (a, b) if a > 12 or b <= 12 else (b, a)  # prefer day/month unless impossible
                return datetime(y, mo, d).date().isoformat()
            return datetime.strptime(" ".join(m.groups()) if fmt == "%d %b %Y" else m.group(0), fmt).date().isoformat()
        except ValueError:
            continue
    return None


def parse_total(lines: list[str]) -> float | None:
    for ln in reversed(lines):
        up = ln.upper().replace("0", "O")
        if re.search(r"\b(TOTAL|AMOUNT DUE|BALANCE DUE|GRAND TOTAL)\b", up) and "SUB" not in up:
            amounts = re.findall(AMOUNT, ln.replace("O", "0").replace("o", "0"))
            if amounts:
                return _amount(amounts[-1])
    amounts = [_amount(a) for ln in lines for a in re.findall(AMOUNT, ln)]
    return max(amounts) if amounts else None


def parse_merchant(lines: list[str]) -> str:
    for ln in lines[:4]:
        letters = sum(c.isalpha() for c in ln)
        if letters >= 3 and letters / max(1, len(ln.replace(" ", ""))) > 0.6 and not re.match(r"(?i)(tel|date|www)", ln):
            return re.sub(r"\s+", " ", ln).strip(" .,-*").title()
    return "Unknown"


def read_receipt(img: np.ndarray) -> ReceiptFields:
    clean = preprocess(img)
    text = pytesseract.image_to_string(clean, lang="eng", config="--psm 6")
    lines = [re.sub(r"\s{2,}", "  ", ln).strip() for ln in text.splitlines() if ln.strip()]
    lines = [ln for ln in lines if len(re.sub(r"[^A-Za-z0-9]", "", ln)) >= 2]
    full = "\n".join(lines)
    currency = "€" if "€" in full else "£" if "£" in full else "$"
    return ReceiptFields(parse_merchant(lines), parse_date(full), parse_total(lines), currency, full, lines)

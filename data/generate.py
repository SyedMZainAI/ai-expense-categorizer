"""
Synthetic receipt generator (all merchants are fictional).

Produces
  * text samples for fine-tuning BERT:  data/text/{train,val,test}.jsonl   {"text", "label", "merchant"}
    The test split uses merchants that never appear in training, so the reported
    accuracy measures generalisation to new shops, not memorised names.
  * receipt images for the demo app:   samples/*.jpg + samples/ground_truth.json

    python data/generate.py --text --n 6000
    python data/generate.py --images --n 12 --out samples
"""
from __future__ import annotations

import argparse
import json
import random
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
CATEGORIES = ["groceries", "dining", "auto", "finance", "utilities", "health", "shopping", "travel"]

# Merchant names are composed from parts, so we can hold out unseen combinations for testing.
MERCHANTS = {
    "groceries": (["Fresh", "Green", "Daily", "Corner", "Family", "Harvest", "Sunny", "Value", "Orchard", "Prairie"],
                  ["Mart", "Grocers", "Market", "Foods", "Pantry", "Basket", "Supermarket", "Food Hall"]),
    "dining": (["Golden", "Little", "Blue", "Urban", "Rustic", "Spice", "Olive", "Copper", "Lucky", "Maple"],
               ["Bistro", "Diner", "Cafe", "Grill", "Kitchen", "Pizzeria", "Noodle Bar", "Burger Co"]),
    "auto": (["QuickFuel", "Metro", "Highway", "Ace", "Pit Stop", "Road Star", "Express", "Torque", "Northside", "Gearbox"],
             ["Gas Station", "Auto Repair", "Tyres & Service", "Car Wash", "Parking", "Fuel Stop", "Motors Service", "Lube Center"]),
    "finance": (["First", "Union", "Summit", "Harbor", "Cedar", "Pioneer", "Liberty", "Keystone", "Granite", "Beacon"],
                ["Savings Bank", "Credit Union", "Insurance Co", "Loan Services", "Card Services", "Investments", "Mutual Assurance", "Finance"]),
    "utilities": (["City", "Bright", "Clear", "Rapid", "Valley", "Coastal", "Prime", "Nova", "Evergreen", "Atlas"],
                  ["Power & Light", "Water Utility", "Gas Co", "Broadband", "Mobile", "Energy", "Telecom", "Fiber Net"]),
    "health": (["Care", "Well", "Life", "Vital", "Wellness", "Healing", "Medi", "Sunrise", "Hope", "Pure"],
               ["Pharmacy", "Clinic", "Dental Care", "Medical Center", "Chemist", "Eye Care", "Physio", "Labs"]),
    "shopping": (["Trend", "Style", "Mega", "Home", "Tech", "Urban", "Classic", "Smart", "Bright", "Nordic"],
                 ["Outlet", "Fashion", "Electronics", "Department Store", "Home Goods", "Shoes", "Bookshop", "Toy Store"]),
    "travel": (["Sky", "Jet", "Blue Wave", "Grand", "Comfort", "Swift", "Coastline", "Horizon", "Royal", "Metro"],
               ["Airlines", "Hotel", "Rail", "Cabs", "Car Rental", "Inn & Suites", "Travel Agency", "Coach Lines"]),
}

# name lists per category; ~30% of names are held out for the test split (see split_items)
PRICE = {"groceries": (0.8, 9), "dining": (2.5, 24), "auto": (8, 180), "finance": (3, 400), "utilities": (5, 140),
         "health": (3, 120), "shopping": (8, 160), "travel": (10, 600)}
ITEM_NAMES = {
    "groceries": ["Whole milk 1L", "Free range eggs x12", "Wholemeal bread", "Bananas kg", "Basmati rice 5kg", "Chicken breast",
                  "Cheddar cheese", "Tomatoes", "Olive oil 500ml", "Orange juice", "Pasta 500g", "Greek yogurt", "Apples 1kg",
                  "Ground coffee", "Dish soap", "Mozzarella", "Baby spinach", "Butter 250g", "Frozen peas", "Cornflakes",
                  "Red onions", "Garlic bulb", "Minced beef 500g", "Canned tuna", "Brown lentils", "Strawberries",
                  "Sliced ham", "Avocados x2", "Toilet roll 9pk", "Laundry detergent", "Carrots 1kg", "Peanut butter",
                  "Oat milk", "Bell peppers", "Salmon fillet", "Croissants 4pk"],
    "dining": ["Margherita pizza", "Cheeseburger", "Caesar salad", "Cappuccino", "Latte", "Pad thai", "Fries", "Soft drink",
               "Grilled salmon", "Tiramisu", "Service charge", "Chicken wings", "Ramen bowl", "Iced tea", "Garlic bread",
               "Beef lasagne", "Club sandwich", "Mango lassi", "Chicken tikka masala", "Fish tacos", "Brownie sundae",
               "Mushroom risotto", "Espresso", "Lemonade", "Sushi platter", "Tomato soup", "Pancake stack", "Kids menu",
               "House red glass", "Nachos to share", "Falafel wrap", "Cover charge"],
    "auto": ["Unleaded 95 32.4L", "Diesel 41.0L", "Oil change", "Brake pads (front)", "Tyre rotation", "Wiper blades",
             "Car wash premium", "Parking 3h", "Wheel alignment", "Battery replacement", "Labour 1.5h", "Coolant top-up",
             "Air filter", "Spark plugs x4", "Windscreen chip repair", "MOT test", "Timing belt", "Tyre 205/55 R16",
             "AdBlue 10L", "Engine diagnostics", "Headlight bulb", "Valet interior", "Clutch kit", "Exhaust repair",
             "Toll road", "EV charging 38kWh", "Screenwash 5L", "Suspension check"],
    "finance": ["Monthly account fee", "Card annual fee", "Overdraft interest", "Insurance premium home", "Insurance premium auto",
                "Loan repayment", "Wire transfer fee", "ATM withdrawal fee", "Late payment fee", "Investment management fee",
                "Currency conversion fee", "Mortgage payment", "Life insurance premium", "Credit card interest",
                "Safe deposit box", "Brokerage commission", "Pension contribution", "Account maintenance",
                "Returned payment fee", "Policy excess", "Cheque book fee", "Standing order fee", "Portfolio rebalancing",
                "Personal loan instalment", "Pet insurance premium"],
    "utilities": ["Electricity usage 412 kWh", "Standing charge", "Water supply", "Wastewater", "Fibre broadband 500Mb",
                  "Mobile plan 20GB", "Gas usage 96 therms", "Router rental", "Line rental", "Data add-on",
                  "Heating oil 500L", "Sewerage charge", "TV licence", "Roaming charges", "Landline calls",
                  "Smart meter install", "Green energy tariff", "International minutes", "Waste collection",
                  "Streaming bundle", "SIM replacement", "Peak usage 120 kWh", "Night rate usage", "Static IP address"],
    "health": ["Paracetamol 500mg", "Prescription dispensing", "Vitamin D3", "Consultation", "Dental cleaning", "Eye test",
               "Contact lenses 30pk", "Physiotherapy session", "Blood test panel", "Antibiotic course", "First aid kit",
               "Allergy tablets", "Ibuprofen 200mg", "Cough syrup", "Flu vaccination", "Tooth filling", "Hearing test",
               "X-ray", "Insulin pen needles", "Sunscreen SPF50", "Plasters", "Prescription glasses", "Nasal spray",
               "Blood pressure monitor", "Dermatology appointment", "Probiotics", "Pregnancy test", "Thermometer"],
    "shopping": ["Cotton T-shirt", "Denim jeans", "Running shoes", "USB-C cable", "Wireless earbuds", "Desk lamp",
                 "Bath towels set", "Paperback novel", "Board game", "Phone case", "Throw pillow", "Winter jacket",
                 "Bluetooth speaker", "Wool scarf", "Sneakers", "Coffee table", "Bed sheets king", "Lego set",
                 "Smart watch", "Backpack", "Kitchen knife set", "Laptop sleeve", "Sunglasses", "Hoodie", "Picture frame",
                 "Yoga mat", "Leather belt", "Gaming mouse", "Scented candle", "Dinner plates x6"],
    "travel": ["Economy fare LHR-DXB", "Checked bag 23kg", "Room 2 nights", "City tax", "Taxi airport-city 18km",
               "Rail ticket return", "Car rental 3 days", "Seat selection", "Breakfast buffet", "Coach ticket",
               "Travel insurance", "Business class upgrade", "Ferry crossing", "Hostel bed 3 nights", "Airport lounge",
               "Visa processing fee", "Ride share 12km", "Late checkout", "Ski pass 2 days", "Resort fee",
               "Excess baggage", "Sleeper cabin", "Shuttle bus", "Priority boarding", "Minibar", "Tour excursion"],
}
# realistic cross-category items (a gas station sells coffee, a pharmacy sells snacks...)
DISTRACTORS = {"auto": ["Coffee to go", "Chocolate bar", "Bottled water"], "health": ["Bottled water", "Protein bar"],
               "groceries": ["Paracetamol 500mg", "Phone charger", "Batteries AA"], "travel": ["Sandwich", "Coffee"],
               "shopping": ["Gift wrap", "Bottled water"], "dining": ["Parking validation"], "finance": [], "utilities": []}


def split_items(seed=0):
    rng = random.Random(seed + 1)
    train, test = {}, {}
    for cat, names in ITEM_NAMES.items():
        names = names[:]
        rng.shuffle(names)
        k = int(len(names) * 0.3)
        test[cat], train[cat] = names[:k], names[k:]
    return train, test


FOOTERS = {
    "groceries": ["Clubcard points earned: {n}", "Bags for life: 0.10", "Thank you for shopping with us"],
    "dining": ["Table {n} - Server: {name}", "Gratuity not included", "Thank you for dining with us!"],
    "auto": ["Pump {n}", "Odometer: {n}2 km", "Next service due in 10,000 km"],
    "finance": ["Account ending {n}", "Statement period: monthly", "Member FDIC (demo)"],
    "utilities": ["Account no. {n}{n}", "Billing period: 30 days", "Pay online or by direct debit"],
    "health": ["Rx no. {n}{n}", "Keep out of reach of children", "Patient copy"],
    "shopping": ["Returns accepted within 30 days", "Item count: {n}", "Join our loyalty club"],
    "travel": ["Booking ref: {ref}", "Gate closes 20 min before departure", "Confirmation no. {ref}"],
}
NAMES = ["Alex", "Sam", "Maria", "Ali", "Jun", "Fatima", "Leo", "Nadia"]


def merchant_names(cat):
    pre, core = MERCHANTS[cat]
    return [f"{p} {c}" for p in pre for c in core]


def split_merchants(seed=0):
    """Hold out ~20% of merchant names per category for the test split."""
    rng = random.Random(seed)
    train, test = {}, {}
    for cat in CATEGORIES:
        names = merchant_names(cat)
        rng.shuffle(names)
        k = len(names) // 5
        test[cat], train[cat] = names[:k], names[k:]
    return train, test


def make_receipt(rng: random.Random, cat: str, merchant: str, items_pool: list[str] | None = None) -> dict:
    pool = items_pool or ITEM_NAMES[cat]
    n_items = rng.randint(1, 3) if cat in ("finance", "utilities", "travel") else rng.randint(2, 6)
    lo, hi = PRICE[cat]
    items = []
    for name in rng.sample(pool, min(n_items, len(pool))):
        qty = rng.choice([1, 1, 1, 2]) if cat in ("groceries", "dining", "shopping") else 1
        items.append((name, qty, round(rng.uniform(lo, hi) * qty, 2)))
    if DISTRACTORS[cat] and rng.random() < 0.3:
        items.append((rng.choice(DISTRACTORS[cat]), 1, round(rng.uniform(1, 4), 2)))
        rng.shuffle(items)
    subtotal = round(sum(p for _, _, p in items), 2)
    tax = round(subtotal * rng.choice([0, 0.05, 0.08, 0.1, 0.17]), 2)
    total = round(subtotal + tax, 2)
    d = date(2026, 1, 1) + timedelta(days=rng.randint(0, 330))
    footer = rng.choice(FOOTERS[cat]).format(n=rng.randint(1, 99), name=rng.choice(NAMES),
                                             ref="".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ23456789") for _ in range(6)))
    return {
        "category": cat, "merchant": merchant,
        "address": f"{rng.randint(1, 999)} {rng.choice(['High St', 'Main Rd', 'Park Ave', 'Station Rd', 'Mall Blvd', 'King St'])}",
        "phone": f"Tel 0{rng.randint(100, 999)} {rng.randint(100, 999)} {rng.randint(1000, 9999)}",
        "date": d.isoformat(), "time": f"{rng.randint(7, 22):02d}:{rng.randint(0, 59):02d}",
        "items": items, "subtotal": subtotal, "tax": tax, "total": total,
        "payment": rng.choice(["VISA ****" + str(rng.randint(1000, 9999)), "MASTERCARD ****" + str(rng.randint(1000, 9999)),
                               "CASH", "DEBIT ****" + str(rng.randint(1000, 9999)), "DIRECT DEBIT"]),
        "footer": footer,
    }


def receipt_lines(r: dict, rng: random.Random | None = None) -> list[str]:
    rng = rng or random.Random(0)
    date_fmt = rng.choice(["%d/%m/%Y", "%Y-%m-%d", "%d %b %Y"])  # day-first locale
    from datetime import datetime
    d = datetime.strptime(r["date"], "%Y-%m-%d").strftime(date_fmt)
    lines = [r["merchant"].upper(), r["address"], r["phone"], "", f"Date: {d}  {r['time']}", "-" * 32]
    for name, qty, price in r["items"]:
        label = f"{qty} x {name}" if qty > 1 else name
        lines.append(f"{label[:22]:<22}{price:>10.2f}")
    lines += ["-" * 32, f"{'SUBTOTAL':<22}{r['subtotal']:>10.2f}", f"{'TAX':<22}{r['tax']:>10.2f}",
              f"{'TOTAL':<22}{r['total']:>10.2f}", "", r["payment"], r["footer"], "", "*** DEMO RECEIPT - NOT VALID ***"]
    return lines


OCR_CONFUSIONS = {"0": "O", "O": "0", "1": "l", "l": "1", "5": "S", "S": "5", "8": "B", "rn": "m", "m": "rn", "e": "c", "a": "o"}


def ocr_noise(text: str, rng: random.Random, rate: float) -> str:
    """Simulate typical OCR errors so the classifier is robust to real OCR output."""
    out = []
    i = 0
    while i < len(text):
        two = text[i:i + 2]
        if two in OCR_CONFUSIONS and rng.random() < rate:
            out.append(OCR_CONFUSIONS[two]); i += 2; continue
        ch = text[i]
        r = rng.random()
        if ch in OCR_CONFUSIONS and r < rate:
            out.append(OCR_CONFUSIONS[ch])
        elif r < rate * 0.3:
            pass  # dropped character
        elif r < rate * 0.4:
            out.append(ch + rng.choice(" .,'"))
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def receipt_text(r: dict, rng: random.Random) -> str:
    lines = [ln for ln in receipt_lines(r, rng) if ln.strip() and not ln.startswith("***") and not set(ln) <= {"-"}]
    if rng.random() < 0.4:  # OCR often loses or garbles the logo / header line
        lines = lines[1:]
    return ocr_noise("\n".join(lines), rng, rate=rng.choice([0, 0.01, 0.03, 0.06]))


BRANDS = ["Zephyr & Co", "Nova 24", "Kestrel", "Bramble", "Orbit", "Lumen", "Halcyon", "Vesta", "Quill", "Arbor",
          "Juniper", "Solace", "Tandem", "Marlow", "Pivot", "Cobalt", "Willow & Wren", "Ember", "Fable", "Northwind"]
GENERIC_FOOTERS = ["Thank you!", "Have a nice day", "Customer copy", "Keep this receipt", "www.example.com"]


def hard_receipt_text(r: dict, rng: random.Random, brands=None) -> str:
    """Brand-like merchant with no category word, generic footer: only the items carry the category."""
    r = dict(r, merchant=rng.choice(brands or BRANDS), footer=rng.choice(GENERIC_FOOTERS),
             payment=rng.choice(["VISA ****" + str(rng.randint(1000, 9999)), "CASH", "DEBIT ****" + str(rng.randint(1000, 9999))]))
    lines = [ln for ln in receipt_lines(r, rng) if ln.strip() and not ln.startswith("***") and not set(ln) <= {"-"}]
    return ocr_noise("\n".join(lines), rng, rate=rng.choice([0, 0.01, 0.03]))


def build_text(n: int, seed: int = 0):
    out = ROOT / "data" / "text"
    out.mkdir(parents=True, exist_ok=True)
    train_m, test_m = split_merchants(seed)
    train_i, test_i = split_items(seed)
    rng = random.Random(seed)
    splits = {"train": [], "val": [], "test": []}
    for i in range(n):
        cat = CATEGORIES[i % len(CATEGORIES)]
        j = i // len(CATEGORIES)  # split on the round number, so every split has all categories
        split = "test" if j % 10 == 0 else "val" if j % 10 == 1 else "train"
        merchant = rng.choice(test_m[cat] if split == "test" else train_m[cat])
        r = make_receipt(rng, cat, merchant, test_i[cat] if split == "test" else train_i[cat])
        # augmentation: 30% of train/val receipts hide the shop type, so the model must read the items
        text = hard_receipt_text(r, rng, BRANDS[:12]) if split != "test" and rng.random() < 0.3 else receipt_text(r, rng)
        splits[split].append({"text": text, "label": cat, "merchant": merchant})
    # hard test: unseen items + uninformative brand names + generic footers
    splits["test_hard"] = []
    _, test_i = split_items(seed)
    for i in range(n // 10):
        cat = CATEGORIES[i % len(CATEGORIES)]
        r = make_receipt(rng, cat, "x", test_i[cat])
        splits["test_hard"].append({"text": hard_receipt_text(r, rng, BRANDS[12:]), "label": cat, "merchant": "brand"})
    for name, rows in splits.items():
        with open(out / f"{name}.jsonl", "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        print(name, len(rows))
    (out / "labels.json").write_text(json.dumps(CATEGORIES))


# ------------------------------------------------------------------ images
def _font(size, bold=False):
    for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
              "C:/Windows/Fonts/consola.ttf", "/Library/Fonts/Courier New.ttf"]:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def render(r: dict, rng: random.Random) -> Image.Image:
    lines = receipt_lines(r, rng)
    f, fb = _font(26), _font(30, bold=True)
    W = 700
    H = 90 + 40 * len(lines) + 60
    img = Image.new("L", (W, H), 250)
    d = ImageDraw.Draw(img)
    y = 50
    for i, ln in enumerate(lines):
        font = fb if i == 0 or ln.startswith("TOTAL") else f
        w = d.textlength(ln, font=font)
        x = (W - w) / 2 if i < 5 or ln.startswith("***") or i >= len(lines) - 3 else 40
        d.text((x, y), ln, fill=25, font=font)
        y += 46 if i == 0 else 38
    # paper on a darker background, slight rotation, noise and blur like a phone photo
    bg = Image.new("L", (W + 160, H + 160), rng.randint(70, 140))
    bg.paste(img, (80, 80))
    bg = bg.rotate(rng.uniform(-4, 4), expand=True, fillcolor=rng.randint(70, 140), resample=Image.BICUBIC)
    arr = np.asarray(bg).astype(np.float32)
    arr = arr * np.linspace(rng.uniform(0.8, 0.95), 1.0, arr.shape[1])[None, :]
    arr += np.random.default_rng(rng.randint(0, 10**6)).normal(0, 6, arr.shape)
    out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.7)))
    return out.convert("RGB")


def build_images(n: int, out: Path, seed: int = 7):
    out.mkdir(parents=True, exist_ok=True)
    _, test_m = split_merchants(0)
    rng = random.Random(seed)
    truth = []
    for i in range(n):
        cat = CATEGORIES[i % len(CATEGORIES)]
        _, test_i = split_items(0)
        r = make_receipt(rng, cat, rng.choice(test_m[cat]), test_i[cat])  # unseen merchants + items only
        name = f"receipt_{i + 1:02d}_{cat}.jpg"
        render(r, rng).save(out / name, quality=88)
        truth.append({"file": name, "category": cat, "merchant": r["merchant"], "date": r["date"], "total": r["total"]})
    (out / "ground_truth.json").write_text(json.dumps(truth, indent=2))
    print("wrote", n, "receipts to", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", action="store_true")
    ap.add_argument("--images", action="store_true")
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--out", type=Path, default=ROOT / "samples")
    a = ap.parse_args()
    if a.text:
        build_text(a.n)
    if a.images:
        build_images(a.n, a.out)

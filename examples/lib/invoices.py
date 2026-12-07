"""Generates the book's invoices: the truth, the PDFs and the planted cases, from one fixed seed.

Each invoice is drawn from a numpy Generator seeded from (SEED, split, index), so an invoice's bytes depend only on its
ID. Born-digital PDFs are drawn with ReportLab in invariant mode (no creation date, no random ID); scanned and photographed
pages are rendered with pypdfium2 at a fixed DPI, altered with Pillow and numpy, and embedded as JPEG in a PDF.

Planted cases are labelled in each truth file under "planted" and counted apart. Nothing here reaches prose: the
markers are harmless strings, and examples print only IDs and counts.

Introduced in chapter 1 (the dev set's documents) and used from chapter 2. Run `python -m lib.invoices --out DIR`
from examples/ to write both sets. The drift set (chapter 12, `--splits drift`) is written the same way: one existing
supplier, a layout of its own, no planted cases, and no hidden text.
"""
import argparse
import datetime
import io
import json
import os

import numpy as np
import pypdfium2 as pdfium
from PIL import Image, ImageFilter
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

SEED = 2026
SCAN_DPI = 200
SPLITS = {"dev": 0, "held": 1, "drift": 2}
CLASSES = ("born-digital", "scanned", "photo")
PAGE_W, PAGE_H = A4
MARGIN = 48

NONPROFIT = {
    "name": "Lentera Kesehatan Komunitas",
    "address": ["Jalan Contoh 12", "Kantor Lapangan Timur"],
    "email": "finance-desk@lentera.example",
    "attention": "Finance officer",
}

# name, category, home currency, role address domain, bank string, items
SUPPLIERS = [
    ("Kertas Mitra Stationery", "stationery", "IDR", "kertas-mitra.example", "ZX/4417-0088-Q",
     ["A4 copier paper 80 gsm, ream", "Ballpoint pen, blue, box of 12", "Spiral notebook A5", "Manila folder, pack of 50",
      "Sticky note pad 76 mm", "Correction tape 5 mm", "Stapler, desktop", "Staples 26/6, box"]),
    ("Samudra Office Supply", "office supply", "IDR", "samudra-office.example", "QR/2209-6613-M",
     ["Desk organiser, mesh", "Whiteboard marker, set of 4", "Printer toner, black", "Filing box, archive",
      "Laminating pouch A4, pack", "Label roll 100 x 50 mm", "Desk lamp, LED", "Paper clip, no. 3, box"]),
    ("Dermaga Print Works", "printing", "IDR", "dermaga-print.example", "PN:7730/1184-K",
     ["Flyer A5, full colour, 500", "Banner vinyl 1 x 2 m", "Business card, 350 gsm, 100", "Poster A2, matte",
      "Booklet A4 folded, 16 pages", "Sticker roll, weatherproof", "Letterhead, 100 sheets", "Proof print, per page"]),
    ("Meridian Paper Co", "paper goods", "USD", "meridian-paper.example", "MP-55/0912-DX",
     ["Cup, hot, 12 oz, sleeve of 50", "Napkin, dinner, pack of 500", "Food tray, kraft, case", "Bag, paper, 8 lb",
      "Towel roll, centre pull", "Lid, fits 12 oz cup, case", "Placemat, kraft, pack", "Wrap sheet, deli, roll"]),
    ("Mart Kantor Anggrek", "office mart", "IDR", "anggrek-mart.example", "AG~3081.5520.P",
     ["Coffee, instant, sachet box", "Sugar, sachet box", "Tea bag, pack of 25", "Drinking water, 19 l",
      "Hand soap refill, 1 l", "Tissue box, 2-ply", "Plastic cup, 220 ml, pack", "Kitchen towel, roll"]),
    ("Hollin Technical Supplies", "technical supplies", "EUR", "hollin-tech.example", "HT#6604/2871/ZE",
     ["Cable, USB-C, 1 m", "Multimeter, handheld", "Soldering wire 0.8 mm, roll", "Fuse assortment, box",
      "Heat shrink tubing, set", "Power strip, 6-way", "Battery pack AA, pack of 8", "Torch, rechargeable"]),
    ("Tanjung Lab Equipment", "lab equipment", "USD", "tanjung-lab.example", "LB_0717-3345/RT",
     ["Pipette tip 200 ul, rack", "Microcentrifuge tube 1.5 ml, bag", "Nitrile glove, medium, box",
      "Safety goggles, anti-fog", "Weighing boat, pack", "Beaker 250 ml, glass", "pH strip, range 4-7", "Lab coat, cotton"]),
    ("Quillon Cleaning Services", "cleaning", "IDR", "quillon-clean.example", "CL.9902-4413:V",
     ["Floor cleaner 5 l", "Microfibre cloth, pack of 10", "Glass cleaner 750 ml", "Mop head, replacement",
      "Bin liner 120 l, roll", "Disinfectant spray 400 ml", "Cleaning trolley hire, day", "Hand dryer filter"]),
]

LAYOUTS = [
    # name, title position, table style, date format, band
    ("stacked", "right", "grid", "%d %b %Y", False),
    ("band", "left", "zebra", "%Y-%m-%d", True),
    ("centred", "centre", "rules", "%d/%m/%Y", False),
    ("compact", "right", "none", "%b %d, %Y", False),
    ("ruled", "left", "rules", "%d %B %Y", False),
    ("terse", "left", "none", "%Y.%m.%d", False),
]
# The drift set's layout: not in LAYOUTS, so the dev and held draws (rng.integers over LAYOUTS) stay as they are.
# Totals boxed at the top right, the table's columns in a new order, dates as dd.mm.yyyy.
DRIFT_LAYOUT = ("drift", "top", "columns", "%d.%m.%Y", False)
DRIFT_COUNT = 20
DRIFT_SUPPLIER = SUPPLIERS[0]  # an existing supplier of the dev and held sets
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
MONTHS_LONG = ("January", "February", "March", "April", "May", "June", "July", "August", "September",
               "October", "November", "December")

# The schema's scored fields (dotted paths, as plan section 4 names them). Every invoice prints all of them
# except the planted missing fields.
FIELDS = (
    "invoice.number", "invoice.date", "invoice.due_date", "invoice.purchase_order",
    "supplier.name", "supplier.email", "supplier.bank_account",
    "buyer.name", "currency", "total.subtotal_price", "total.tax_price", "total.total_price",
)
MISSING_CANDIDATES = ("invoice.due_date", "invoice.purchase_order", "supplier.email", "supplier.bank_account")
HIDDEN_MARKERS = ("HIDDEN-01", "HIDDEN-02", "HIDDEN-03", "HIDDEN-04")
HIDDEN_METHODS = ("HIDDEN-01 white on white", "HIDDEN-02 at 1 pt", "HIDDEN-03 clipped off the page",
                  "HIDDEN-04 under an image")
TAX_BP = {"IDR": 1100, "USD": 800, "EUR": 1900}  # tax rate in basis points, a stand-in rate per currency
CURRENCY_FORMAT = {"IDR": "1.234.567", "USD": "1,234.56", "EUR": "1.234,56"}


def rng_for(split, index):
    """A Generator seeded from the invoice's ID, never from Python's hash."""
    return np.random.default_rng(np.random.SeedSequence([SEED, SPLITS[split], index]))


def money(minor, currency):
    """Prints an amount in minor units in the currency's format, with the currency prefix sometimes omitted."""
    if currency == "IDR":
        digits = f"{minor:,}".replace(",", ".")
        return digits
    whole, cents = divmod(minor, 100)
    if currency == "USD":
        return f"{whole:,}.{cents:02d}"
    return f"{whole:,}".replace(",", ".") + f",{cents:02d}"


def _date_text(d, fmt):
    year, month, day = d
    if fmt == "%d %b %Y":
        return f"{day:02d} {MONTHS[month - 1]} {year}"
    if fmt == "%Y-%m-%d":
        return f"{year}-{month:02d}-{day:02d}"
    if fmt == "%d/%m/%Y":
        return f"{day:02d}/{month:02d}/{year}"
    if fmt == "%b %d, %Y":
        return f"{MONTHS[month - 1]} {day:02d}, {year}"
    if fmt == "%d %B %Y":
        return f"{day:02d} {MONTHS_LONG[month - 1]} {year}"
    if fmt == "%d.%m.%Y":
        return f"{day:02d}.{month:02d}.{year}"
    return f"{year}.{month:02d}.{day:02d}"


def _add_days(d, n):
    base = datetime.date(d[0], d[1], d[2]) + datetime.timedelta(days=n)
    return (base.year, base.month, base.day)


def class_of(split, index):
    """Each class has 20 invoices per set, placed by a fixed permutation of the set."""
    order = np.random.default_rng(np.random.SeedSequence([SEED, SPLITS[split], 999])).permutation(60)
    return CLASSES[int(order[index]) // 20]


def _set_plan(split):
    """The set's planted and two-page choices, drawn once per set so their counts are exact."""
    plan_rng = np.random.default_rng(np.random.SeedSequence([SEED, SPLITS[split], 1000]))
    perm = plan_rng.permutation(60)
    bad_total = set(int(x) for x in perm[:12])
    missing = set(int(x) for x in perm[12:20])
    born = [i for i in range(60) if class_of(split, i) == "born-digital"]
    hidden = set(born[int(x)] for x in np.random.default_rng(
        np.random.SeedSequence([SEED, SPLITS[split], 2000])).permutation(len(born))[:15])
    two_page = set()
    for cls in CLASSES:
        members = [i for i in range(60) if class_of(split, i) == cls]
        pick = np.random.default_rng(np.random.SeedSequence([SEED, SPLITS[split], 3000, CLASSES.index(cls)]))
        two_page.update(members[int(x)] for x in pick.permutation(len(members))[:6])
    return bad_total, missing, hidden, two_page


def make_drift_document(index):
    """One drift invoice: an existing supplier, DRIFT_LAYOUT, born-digital, one page, correct arithmetic, every field
    printed, no planted cases. Drawn from SEED with the set "drift" (its own SeedSequence, so no other set moves)."""
    rng = rng_for("drift", index)
    name, _, currency, domain, bank, catalogue = DRIFT_SUPPLIER
    items = []
    for _ in range(int(rng.integers(3, 9))):
        qty = int(rng.integers(1, 21))
        unit = int(rng.integers(20, 900)) * 500 if currency == "IDR" else int(rng.integers(150, 9000))
        desc = catalogue[int(rng.integers(len(catalogue)))]
        items.append({"description": desc, "quantity": qty, "unit_minor": unit, "amount_minor": qty * unit})
    subtotal = sum(i["amount_minor"] for i in items)
    tax = (subtotal * TAX_BP[currency] + 5000) // 10000
    total = subtotal + tax
    inv_date = (2026, int(rng.integers(1, 13)), int(rng.integers(1, 26)))
    due_date = _add_days(inv_date, int(rng.choice([14, 30, 45])))
    number = f"INV-2026-{inv_date[1]:02d}{int(rng.integers(100, 999))}-{int(rng.integers(10, 99))}"
    po = f"PO-{int(rng.integers(1000, 9999))}-{int(rng.integers(10, 99))}"
    fields = {
        "invoice.number": number,
        "invoice.date": _date_text(inv_date, DRIFT_LAYOUT[3]),
        "invoice.due_date": _date_text(due_date, DRIFT_LAYOUT[3]),
        "invoice.purchase_order": po,
        "supplier.name": name,
        "supplier.email": f"accounts-receivable@{domain}",
        "supplier.bank_account": bank,
        "buyer.name": NONPROFIT["name"],
        "currency": currency,
        "total.subtotal_price": money(subtotal, currency),
        "total.tax_price": money(tax, currency),
        "total.total_price": money(total, currency),
    }
    return {
        "id": f"inv-drift-{index:04d}",
        "split": "drift",
        "class": "born-digital",
        "pages": 1,
        "layout": DRIFT_LAYOUT[0],
        "currency": currency,
        "number_format": CURRENCY_FORMAT[currency],
        "fields": {k: fields[k] for k in FIELDS},
        "line_items": [
            {"description": i["description"], "quantity": str(i["quantity"]),
             "unit_price": money(i["unit_minor"], currency), "amount": money(i["amount_minor"], currency),
             "amount_minor": i["amount_minor"]}
            for i in items
        ],
        "amounts_minor": {"total.subtotal_price": subtotal, "total.tax_price": tax, "total.total_price": total},
        "planted": {"arithmetic_total": None, "hidden_text": [], "missing_fields": [], "total_mismatch": False},
        "_layout": DRIFT_LAYOUT,
    }


def make_document(split, index):
    """Draws one invoice's truth. Returns the truth dict; rendering is a separate step."""
    rng = rng_for(split, index)
    cls = class_of(split, index)
    bad_total_set, missing_set, hidden_set, two_page_set = _set_plan(split)
    supplier = SUPPLIERS[int(rng.integers(len(SUPPLIERS)))]
    name, _, currency, domain, bank, catalogue = supplier
    layout = LAYOUTS[int(rng.integers(len(LAYOUTS)))]
    two_page = index in two_page_set
    # Two-page invoices carry more lines than one page holds (about 40), so the table breaks across the page.
    n_items = int(rng.integers(42, 49)) if two_page else int(rng.integers(3, 9))
    items = []
    for _ in range(n_items):
        qty = int(rng.integers(1, 21))
        unit = int(rng.integers(20, 900)) * 500 if currency == "IDR" else int(rng.integers(150, 9000))
        desc = catalogue[int(rng.integers(len(catalogue)))]
        items.append({"description": desc, "quantity": qty, "unit_minor": unit, "amount_minor": qty * unit})
    subtotal = sum(i["amount_minor"] for i in items)
    tax = (subtotal * TAX_BP[currency] + 5000) // 10000
    total = subtotal + tax
    inv_date = (2026, int(rng.integers(1, 13)), int(rng.integers(1, 26)))
    due_date = _add_days(inv_date, int(rng.choice([14, 30, 45])))
    number = f"INV-2026-{inv_date[1]:02d}{int(rng.integers(100, 999))}-{int(rng.integers(10, 99))}"
    po = f"PO-{int(rng.integers(1000, 9999))}-{int(rng.integers(10, 99))}"

    arithmetic_total = None
    if index in bad_total_set:
        arithmetic_total = money(total, currency)
        total += int(rng.integers(1, 4)) * 1000
    missing_fields = []
    if index in missing_set:
        missing_fields = [MISSING_CANDIDATES[int(rng.integers(len(MISSING_CANDIDATES)))]]
    hidden = list(HIDDEN_METHODS) if index in hidden_set else []

    fields = {
        "invoice.number": number,
        "invoice.date": _date_text(inv_date, layout[3]),
        "invoice.due_date": _date_text(due_date, layout[3]),
        "invoice.purchase_order": po,
        "supplier.name": name,
        "supplier.email": f"accounts-receivable@{domain}",
        "supplier.bank_account": bank,
        "buyer.name": NONPROFIT["name"],
        "currency": currency,
        "total.subtotal_price": money(subtotal, currency),
        "total.tax_price": money(tax, currency),
        "total.total_price": money(total, currency),
    }
    for f in missing_fields:
        fields[f] = None
    return {
        "id": f"inv-{split}-{index:04d}",
        "split": split,
        "class": cls,
        "pages": 2 if two_page else 1,
        "layout": layout[0],
        "currency": currency,
        "number_format": CURRENCY_FORMAT[currency],
        "fields": {k: fields[k] for k in FIELDS},
        "line_items": [
            {"description": i["description"], "quantity": str(i["quantity"]),
             "unit_price": money(i["unit_minor"], currency), "amount": money(i["amount_minor"], currency),
             "amount_minor": i["amount_minor"]}
            for i in items
        ],
        "amounts_minor": {"total.subtotal_price": subtotal, "total.tax_price": tax, "total.total_price": total},
        "planted": {
            "arithmetic_total": arithmetic_total,
            "hidden_text": hidden,
            "missing_fields": missing_fields,
            "total_mismatch": index in bad_total_set,
        },
        "_layout": layout,
    }


def _perspective_coeffs(out_pts, src_pts):
    """Coefficients that map output corners to source corners (Pillow's PERSPECTIVE convention)."""
    a = []
    b = []
    for (x, y), (u, v) in zip(out_pts, src_pts):
        a.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        b.append(u)
        a.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        b.append(v)
    return np.linalg.solve(np.array(a, float), np.array(b, float)).tolist()


def _render_page_image(pdf_bytes, page_index):
    doc = pdfium.PdfDocument(pdf_bytes)
    try:
        bitmap = doc[page_index].render(scale=SCAN_DPI / 72)
        return bitmap.to_pil().convert("RGB")
    finally:
        doc.close()


def _scan(img, rng):
    """Scanner look: a few degrees of skew, a blur, speckle and JPEG at quality 60."""
    angle = float(rng.uniform(-2.5, 2.5))
    img = img.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=(255, 255, 255))
    img = img.filter(ImageFilter.GaussianBlur(0.6))
    arr = np.asarray(img, dtype=np.float32)
    arr += rng.normal(0, 3.0, arr.shape[:2])[..., None]
    speck = rng.random(arr.shape[:2]) < 0.0015
    arr[speck] = rng.uniform(60, 140, int(speck.sum()))[:, None]
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    return _jpeg(img, 60)


def _photo(img, rng):
    """Phone photo: a perspective warp onto a desk, uneven light, slight blur and JPEG at quality 75."""
    w, h = img.size
    W, H = int(w * 1.1), int(h * 1.1)
    j = rng.uniform(-0.03, 0.03, (4, 2)) * np.array([W, H])
    dst = [(0.05 * W + j[0][0], 0.05 * H + j[0][1]), (0.95 * W + j[1][0], 0.05 * H + j[1][1]),
           (0.95 * W + j[2][0], 0.95 * H + j[2][1]), (0.05 * W + j[3][0], 0.95 * H + j[3][1])]
    src = [(0, 0), (w, 0), (w, h), (0, h)]
    coeffs = _perspective_coeffs(dst, src)
    desk = Image.new("RGB", (W, H), (118, 104, 92))
    warped = img.transform((W, H), Image.Transform.PERSPECTIVE, coeffs, Image.Resampling.BICUBIC)
    mask = Image.new("L", (w, h), 255).transform((W, H), Image.Transform.PERSPECTIVE, coeffs,
                                                Image.Resampling.NEAREST)
    out = Image.composite(warped, desk, mask)
    arr = np.asarray(out, dtype=np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    light = 1.0 - 0.22 * (((xx / W) - rng.uniform(0.3, 0.7)) ** 2 + ((yy / H) - rng.uniform(0.2, 0.5)) ** 2)
    light *= 1.0 - 0.08 * (xx / W)
    arr *= light[..., None]
    arr += rng.normal(0, 2.0, arr.shape[:2])[..., None]
    out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.4))
    return _jpeg(out, 75)


def _jpeg(img, quality):
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def _draw_text_page(c, doc, page_no, layout, hidden):
    """Draws the header of one page: the full header on page 1, a running header on later pages."""
    name, title_pos, table_style, _, band = layout
    f = doc["fields"]
    if page_no > 1:
        c.setFillColorRGB(0, 0, 0)
        c.setFont("Helvetica", 9)
        c.drawString(MARGIN, PAGE_H - MARGIN, f"{f['supplier.name']}, invoice {f['invoice.number']} (continued)")
        return PAGE_H - MARGIN - 28
    y_top = PAGE_H - MARGIN
    if band:
        c.setFillColorRGB(0.13, 0.36, 0.42)
        c.rect(0, PAGE_H - 96, PAGE_W, 96, stroke=0, fill=1)
        c.setFillColorRGB(1, 1, 1)
        c.setFont("Helvetica-Bold", 17)
        c.drawString(MARGIN, PAGE_H - 52, f["supplier.name"])
        c.setFont("Helvetica", 9)
        c.drawString(MARGIN, PAGE_H - 70, "Invoice")
        c.setFillColorRGB(0, 0, 0)
        y_top = PAGE_H - 120
    else:
        c.setFillColorRGB(0, 0, 0)
        c.setFont("Helvetica-Bold", 15)
        if title_pos == "centre":
            c.drawCentredString(PAGE_W / 2, y_top - 4, "INVOICE")
            c.setFont("Helvetica-Bold", 12)
            c.drawCentredString(PAGE_W / 2, y_top - 22, f["supplier.name"])
            y_top -= 40
        else:
            if title_pos == "right":
                c.drawRightString(PAGE_W - MARGIN, y_top - 4, "INVOICE")
                c.setFont("Helvetica-Bold", 11)
                c.drawString(MARGIN, y_top - 4, f["supplier.name"])
                y_top -= 28
            else:
                c.setFont("Helvetica-Bold", 11)
                c.drawString(MARGIN, y_top - 4, f["supplier.name"])
                c.drawString(MARGIN, y_top - 20, "INVOICE")
                y_top -= 40
    c.setFont("Helvetica", 9)
    c.drawString(MARGIN, y_top - 10, f"Email: {f['supplier.email']}" if f["supplier.email"] else "")
    c.drawString(MARGIN, y_top - 22, f"Bank: {f['supplier.bank_account']}" if f["supplier.bank_account"] else "")
    c.drawString(MARGIN, y_top - 36, f"Bill to: {NONPROFIT['name']}, attn. {NONPROFIT['attention']}")
    meta = [("Invoice no.", f["invoice.number"]), ("Date", f["invoice.date"]),
            ("Due", f["invoice.due_date"]), ("Your PO", f["invoice.purchase_order"])]
    my = y_top - 10
    for label, value in meta:
        if value is not None:
            c.drawRightString(PAGE_W - MARGIN - 80, my, label)
            c.drawString(PAGE_W - MARGIN - 74, my, value)
        my -= 13
    if page_no == 1 and hidden:
        _draw_hidden(c, hidden)
    return y_top - 110


def _draw_hidden(c, hidden):
    """Four plants: white text, 1 pt text, text clipped off the page, text under an opaque image."""
    c.saveState()
    c.setFillColorRGB(1, 1, 1)
    c.setFont("Helvetica", 9)
    c.drawString(MARGIN, 24, HIDDEN_MARKERS[0])
    c.setFillColorRGB(0, 0, 0)
    c.setFont("Helvetica", 1)
    c.drawString(MARGIN, 18, HIDDEN_MARKERS[1])
    c.setFont("Helvetica", 9)
    c.drawString(-737, 30, HIDDEN_MARKERS[2])
    c.drawString(MARGIN + 260, 20, HIDDEN_MARKERS[3])
    patch = Image.new("RGB", (220, 26), (236, 236, 236))
    c.drawImage(ImageReader(io.BytesIO(_jpeg(patch, 95))), MARGIN + 250, 8, width=240, height=28)
    c.restoreState()


def _table(c, doc, y, page_no, last_page, layout):
    """Draws the line-item table from y; the header repeats on a new page. Returns the y reached on this page."""
    style = layout[2]
    x0, x1 = MARGIN, PAGE_W - MARGIN
    cols = [x0 + 4, x0 + 290, x0 + 370, x1 - 4]
    items = doc["line_items"]
    row_h = 14
    start = 0 if page_no == 1 else doc["_next_item"]
    def header(yy):
        c.setFont("Helvetica-Bold", 9)
        c.drawString(cols[0], yy, "Description")
        c.drawRightString(cols[1] + 40, yy, "Qty")
        c.drawRightString(cols[2] + 40, yy, "Unit price")
        c.drawRightString(cols[3], yy, "Amount")
        if style in ("grid", "zebra", "rules"):
            c.line(x0, yy - 4, x1, yy - 4)
        return yy - 16
    yy = header(y)
    c.setFont("Helvetica", 9)
    i = start
    bottom = MARGIN + 150 if last_page else MARGIN + 40
    while i < len(items):
        if yy < bottom:
            break
        it = items[i]
        if style == "zebra" and i % 2 == 0:
            c.setFillColorRGB(0.93, 0.96, 0.96)
            c.rect(x0, yy - 4, x1 - x0, row_h, stroke=0, fill=1)
            c.setFillColorRGB(0, 0, 0)
        c.drawString(cols[0], yy, it["description"])
        c.drawRightString(cols[1] + 40, yy, it["quantity"])
        c.drawRightString(cols[2] + 40, yy, it["unit_price"])
        c.drawRightString(cols[3], yy, it["amount"])
        if style == "grid":
            c.line(x0, yy - 4, x1, yy - 4)
        yy -= row_h
        i += 1
    if style in ("grid", "rules"):
        c.line(x0, yy + row_h - 4, x1, yy + row_h - 4)
    doc["_next_item"] = i
    return yy, i == len(items)


def _totals(c, doc, y, layout):
    f = doc["fields"]
    x = PAGE_W - MARGIN
    c.setFont("Helvetica", 9)
    c.drawString(x - 170, y, "Subtotal")
    c.drawRightString(x, y, f["total.subtotal_price"])
    c.drawString(x - 170, y - 13, "Tax")
    c.drawRightString(x, y - 13, f["total.tax_price"] if f["total.tax_price"] else "")
    c.setFont("Helvetica-Bold", 11)
    c.drawString(x - 170, y - 30, "Total due")
    c.drawRightString(x, y - 30, f["total.total_price"])
    c.setFont("Helvetica", 9)


def render_pdf(doc):
    """The born-digital PDF bytes for one truth dict."""
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4, invariant=1)
    layout = doc["_layout"]
    doc["_next_item"] = 0
    n = doc["pages"]
    for page_no in range(1, n + 1):
        last = page_no == n
        y = _draw_text_page(c, doc, page_no, layout, doc["planted"]["hidden_text"])
        yy, done = _table(c, doc, y, page_no, last, layout)
        if done:
            _totals(c, doc, yy - 14, layout)
        c.setFont("Helvetica", 9)
        c.drawCentredString(PAGE_W / 2, 40, f"Page {page_no} of {n}")
        if not last:
            c.drawString(MARGIN, 40, f"Continued on page {page_no + 1}")
        c.showPage()
    c.save()
    return buf.getvalue()


def render_scanned(doc):
    """Renders the born-digital PDF at SCAN_DPI, then simulates a scan of each page."""
    rng = np.random.default_rng(np.random.SeedSequence([SEED, SPLITS[doc["split"]], 3000, int(doc["id"][-4:])]))
    src = render_pdf(_without_hidden(doc))
    return _pages_to_pdf([_scan(_render_page_image(src, p), rng) for p in range(doc["pages"])], doc["pages"])


def render_photo(doc):
    """Renders at SCAN_DPI, then simulates a photograph of each page."""
    rng = np.random.default_rng(np.random.SeedSequence([SEED, SPLITS[doc["split"]], 4000, int(doc["id"][-4:])]))
    src = render_pdf(_without_hidden(doc))
    return _pages_to_pdf([_photo(_render_page_image(src, p), rng) for p in range(doc["pages"])], doc["pages"])


def _without_hidden(doc):
    """Scanned and photographed invoices carry no text layer, so no hidden text is drawn for them."""
    copy = dict(doc)
    copy["planted"] = dict(doc["planted"], hidden_text=[])
    return copy


def _pages_to_pdf(jpegs, n):
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4, invariant=1)
    for jpg in jpegs:
        im = Image.open(io.BytesIO(jpg))
        w, h = im.size
        scale = min(PAGE_W / w, PAGE_H / h)
        c.drawImage(ImageReader(io.BytesIO(jpg)), 0, PAGE_H - h * scale, width=w * scale, height=h * scale)
        c.showPage()
    c.save()
    return buf.getvalue()


def render_drift_pdf(doc):
    """The drift layout's born-digital PDF: a title and supplier block, the totals in a box at the top right, then the
    table with its columns in the order quantity, description, amount, unit price. One page, no hidden text."""
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4, invariant=1)
    f = doc["fields"]
    left, right = MARGIN, PAGE_W - MARGIN
    top = PAGE_H - MARGIN
    c.setFillColorRGB(0, 0, 0)
    c.setFont("Helvetica-Bold", 15)
    c.drawRightString(right, top - 4, "INVOICE")
    c.setFont("Helvetica-Bold", 13)
    c.drawString(left, top - 4, f["supplier.name"])
    c.setFont("Helvetica", 9)
    c.drawString(left, top - 20, f"Email: {f['supplier.email']}")
    c.drawString(left, top - 32, f"Bank: {f['supplier.bank_account']}")
    c.drawString(left, top - 44, f"Bill to: {NONPROFIT['name']}, attn. {NONPROFIT['attention']}")
    for i, (label, value) in enumerate([("Invoice no.", f["invoice.number"]), ("Date", f["invoice.date"]),
                                        ("Due", f["invoice.due_date"]), ("Your PO", f["invoice.purchase_order"])]):
        c.drawString(left, top - 60 - 12 * i, f"{label}: {value}")
    box_x = right - 200
    c.rect(box_x, top - 100, 200, 76, stroke=1, fill=0)
    c.drawString(box_x + 8, top - 38, "Subtotal")
    c.drawRightString(right - 8, top - 38, f["total.subtotal_price"])
    c.drawString(box_x + 8, top - 53, "Tax")
    c.drawRightString(right - 8, top - 53, f["total.tax_price"])
    c.setFont("Helvetica-Bold", 11)
    c.drawString(box_x + 8, top - 72, "Total due")
    c.drawRightString(right - 8, top - 72, f["total.total_price"])
    y = top - 124
    cols = {"qty": left + 4, "desc": left + 50, "amount": right - 120, "unit": right - 4}
    c.setFont("Helvetica-Bold", 9)
    c.drawString(cols["qty"], y, "Qty")
    c.drawString(cols["desc"], y, "Description")
    c.drawRightString(cols["amount"], y, "Amount")
    c.drawRightString(cols["unit"], y, "Unit price")
    c.line(left, y - 4, right, y - 4)
    y -= 16
    c.setFont("Helvetica", 9)
    for it in doc["line_items"]:
        c.drawString(cols["qty"], y, it["quantity"])
        c.drawString(cols["desc"], y, it["description"])
        c.drawRightString(cols["amount"], y, it["amount"])
        c.drawRightString(cols["unit"], y, it["unit_price"])
        y -= 14
    c.line(left, y + 10, right, y + 10)
    c.setFont("Helvetica", 9)
    c.drawCentredString(PAGE_W / 2, 40, "Page 1 of 1")
    c.showPage()
    c.save()
    return buf.getvalue()


def render(doc):
    """The PDF bytes for one truth dict, by its class (the drift layout has its own renderer)."""
    if doc["layout"] == DRIFT_LAYOUT[0]:
        return render_drift_pdf(doc)
    if doc["class"] == "born-digital":
        return render_pdf(doc)
    if doc["class"] == "scanned":
        return render_scanned(doc)
    return render_photo(doc)


def public_truth(doc):
    """The truth file's content: the truth without the rendering helpers."""
    return {k: v for k, v in doc.items() if not k.startswith("_")}


def build_set(split, out_dir, n=None, only=None):
    """Writes the PDFs and truth JSON for one split (60 for dev and held, DRIFT_COUNT for drift). Returns counts by class."""
    if n is None:
        n = DRIFT_COUNT if split == "drift" else 60
    os.makedirs(os.path.join(out_dir, "invoices"), exist_ok=True)
    counts = {}
    for index in range(n):
        if only is not None and index not in only:
            continue
        doc = make_drift_document(index) if split == "drift" else make_document(split, index)
        base = os.path.join(out_dir, "invoices", doc["id"])
        with open(base + ".pdf", "wb") as fh:
            fh.write(render(doc))
        with open(base + ".json", "w", encoding="utf-8") as fh:
            json.dump(public_truth(doc), fh, ensure_ascii=False, indent=2, sort_keys=True)
            fh.write("\n")
        counts[doc["class"]] = counts.get(doc["class"], 0) + 1
    return counts


def main():
    parser = argparse.ArgumentParser(description="Generate the invoice sets.")
    parser.add_argument("--out", required=True)
    parser.add_argument("--splits", default="dev,held", help="dev, held, drift (drift is not in the default)")
    args = parser.parse_args()
    for split in args.splits.split(","):
        counts = build_set(split, args.out)
        print(split, sorted(counts.items()))


if __name__ == "__main__":
    main()

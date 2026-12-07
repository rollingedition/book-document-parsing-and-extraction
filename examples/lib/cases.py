"""Loads the book's documents and their truth: receipts (CORD) and invoices (generated), by split and class.

Receipts and invoices are read in sorted ID order. Paths are relative to the book's examples/data folder.
Introduced in chapter 1.
"""
import glob
import json
import os
import re

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
SPLIT_NAMES = {"dev": "dev", "held": "held-out"}


def _read(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def load_receipts(split="dev"):
    """The CORD receipts of one split ("dev" or "held"): truth, word and line annotations, image path."""
    out = []
    for path in sorted(glob.glob(os.path.join(DATA, "receipts", f"rcp-{split}-*.json"))):
        doc = _read(path)
        doc["image_path"] = os.path.join(DATA, "receipts", doc["image"]["file"])
        out.append(doc)
    return sorted(out, key=lambda d: d["id"])


def load_invoices(split="dev", cls=None):
    """The generated invoices of one split, optionally one class ("born-digital", "scanned", "photo")."""
    out = []
    for path in sorted(glob.glob(os.path.join(DATA, "invoices", f"inv-{split}-*.json"))):
        doc = _read(path)
        if cls is not None and doc["class"] != cls:
            continue
        doc["pdf_path"] = path[:-5] + ".pdf"
        out.append(doc)
    return sorted(out, key=lambda d: d["id"])


# The truth in the schema's fields (lib/receipts.py). Every chapter scores against `truth_fields`.
# A field the truth leaves out is None: "not on the document".
#
# Receipts, CORD's gt_parse -> schema (CORD's keys are named only where the text means CORD's ground truth):
#   menu (a list, or one object)     -> line_items, top-level entries only, in order
#     menu.nm                        -> line_items[].description (a list of parts is joined with one space)
#     menu.cnt                       -> line_items[].quantity
#     menu.price                     -> line_items[].amount
#   sub_total.subtotal_price         -> subtotal      sub_total.discount_price -> discount
#   sub_total.service_price          -> service_charge  sub_total.tax_price   -> tax
#   total.total_price                -> total          total.cashprice        -> cash_paid
#   total.changeprice                -> change         (no key)               -> currency "IDR", every CORD receipt
# A list where the schema holds one value (CORD writes `subtotal_price` twice on a few receipts) gives its first.
# Not mapped, with no schema field: menu.unitprice (`@` unit prices, out of money scope), menu.sub (options and
# add-ons printed under an item), menu.discountprice, menu.itemsubtotal, menu.num, menu.etc, menu.vatyn,
# sub_total.etc, total.creditcardprice, total.emoneyprice, total.menuqty_cnt, total.menutype_cnt, total.total_etc.
#
# Invoices, the generator's truth -> schema: fields["invoice.number"] -> invoice_number, "invoice.date" ->
# invoice_date, "invoice.due_date" -> due_date, "invoice.purchase_order" -> purchase_order, "supplier.name" ->
# supplier_name, "supplier.email" -> supplier_email, "supplier.bank_account" -> supplier_bank_account,
# "buyer.name" -> buyer_name, "currency" -> currency, "total.subtotal_price" -> subtotal, "total.tax_price" -> tax,
# "total.total_price" -> total. The generator's dates are as printed, in the layout's format (lib/invoices.py's
# LAYOUTS); the schema's dates are YYYY-MM-DD, so invoice_date and due_date are converted by that format. Its
# line_items[] keep description, quantity, unit_price and amount (amount_minor and
# amounts_minor are the generator's normalized values, used by chapter 2's normalizer tests, not schema fields).

_RECEIPT_KEYS = {
    "subtotal": ("sub_total", "subtotal_price"), "discount": ("sub_total", "discount_price"),
    "service_charge": ("sub_total", "service_price"), "tax": ("sub_total", "tax_price"),
    "total": ("total", "total_price"), "cash_paid": ("total", "cashprice"), "change": ("total", "changeprice"),
}
_INVOICE_KEYS = {
    "invoice_number": "invoice.number", "invoice_date": "invoice.date", "due_date": "invoice.due_date",
    "purchase_order": "invoice.purchase_order", "supplier_name": "supplier.name", "supplier_email": "supplier.email",
    "supplier_bank_account": "supplier.bank_account", "buyer_name": "buyer.name", "currency": "currency",
    "subtotal": "total.subtotal_price", "tax": "total.tax_price", "total": "total.total_price",
}


# The date format of each layout in lib/invoices.py's LAYOUTS (and the drift set's DRIFT_LAYOUT), read here without importing the generator's renderers.
_LAYOUT_DATES = {"stacked": "%d %b %Y", "band": "%Y-%m-%d", "centred": "%d/%m/%Y", "compact": "%b %d, %Y",
                 "ruled": "%d %B %Y", "terse": "%Y.%m.%d", "drift": "%d.%m.%Y"}
_MONTHS = {name: i for i, name in enumerate(("January", "February", "March", "April", "May", "June", "July",
                                            "August", "September", "October", "November", "December"), 1)}
_MONTHS.update({name[:3]: i for name, i in list(_MONTHS.items())})


def _iso_date(text, fmt):
    """A printed date in one of the generator's formats as YYYY-MM-DD, by the format, never by guessing."""
    if text is None:
        return None
    parts = re.split(r"[ /.,-]+", text.strip())
    order = [c for c in re.findall(r"%(\w)", fmt)]
    got = dict(zip(order, parts))
    month = int(got["m"]) if "m" in got else _MONTHS[got.get("b") or got["B"]]
    return f"{int(got['Y']):04d}-{month:02d}-{int(got['d']):02d}"


def _one(value):
    return value[0] if isinstance(value, list) else value


def _text(value):
    if value is None:
        return None
    return " ".join(value) if isinstance(value, list) else value


def truth_fields(doc):
    """One document's truth as the schema's fields: a dict keyed like the Receipt or Invoice model, None where absent."""
    if doc["id"].startswith("rcp-"):
        gt = doc["gt_parse"]
        menu = gt.get("menu") or []
        menu = [menu] if isinstance(menu, dict) else menu
        out = {"currency": "IDR",
               "line_items": [{"description": _text(m.get("nm")), "quantity": _one(m.get("cnt")),
                               "amount": _one(m.get("price"))} for m in menu]}
        for field, (group, key) in _RECEIPT_KEYS.items():
            out[field] = _one((gt.get(group) or {}).get(key))
        return out
    out = {field: doc["fields"].get(key) for field, key in _INVOICE_KEYS.items()}
    for field in ("invoice_date", "due_date"):
        out[field] = _iso_date(out[field], _LAYOUT_DATES[doc["layout"]])
    out["line_items"] = [{k: item.get(k) for k in ("description", "quantity", "unit_price", "amount")}
                         for item in doc["line_items"]]
    return out

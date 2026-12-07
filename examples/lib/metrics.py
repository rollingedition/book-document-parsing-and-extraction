"""Field accuracy, line-item F1, CER (line-matched), valid-schema rate, recall at k, nDCG at k, planted caught and false-flag rate.

Chapter 1 adds the five-field scorer for the rough pipeline's replies (the bottom of this file). Introduced in chapter 2.
"""
import re
from collections import Counter

from lib import money, receipts


# Chapter 1: the rough pipeline's five scored fields, scored one reply at a time. Introduced in chapter 1.
RECORDING = "text-4b-free"  # the recording whose replies the chapter 1 examples read (recordings/kind_text_4b.py)


def chapter1_docs():
    """The 30 documents the recording covers, in the recording's order: 20 dev receipts, then the first 5
    born-digital and the first 5 scanned dev invoices (the same selection as recordings/kind_text_4b.py)."""
    from lib import cases

    receipts = cases.load_receipts("dev")[:20]
    invoices = cases.load_invoices("dev")
    return receipts + [d for d in invoices if d["class"] == "born-digital"][:5] + \
        [d for d in invoices if d["class"] == "scanned"][:5]


def chapter1_route(doc):
    """The route a chapter 1 document is read by: RapidOCR for receipts and scans, pypdf's text layer for born-digital."""
    if doc["id"].startswith("rcp-"):
        return "rapidocr"
    return "pypdf" if doc["class"] == "born-digital" else "rapidocr"


def chapter1_input(doc):
    """The text the model reads for a document: the same functions the recording called."""
    from lib import ocr, pdfs

    if doc["id"].startswith("rcp-"):
        return ocr.receipt_text(doc["image_path"])
    return pdfs.invoice_text(doc)


def _same_amount(reply, truth, currency):
    # Both absent is right; one absent is wrong; otherwise compare the normalised values, never the strings or floats
    if reply is None or truth is None:
        return reply is None and truth is None
    try:
        return money.parse_amount(reply, currency) == money.parse_amount(truth, currency)
    except ValueError:
        return False  # the reply's amount doesn't read in the document's currency, so it is not the same amount


def chapter1_score(reply_text, model, truth):
    """Scores one reply against its truth on the five chapter 1 fields. Returns (valid, {field: right}). A reply that
    isn't valid JSON for the model is counted invalid and is wrong on every field."""
    try:
        reply = model.model_validate_json(reply_text)
    except ValueError:  # pydantic's ValidationError is a ValueError: invalid JSON or a value the schema refuses
        return False, {field: False for field in receipts.CHAPTER_1_FIELDS}
    currency = truth["currency"]
    right = {
        "currency": reply.currency == currency,
        "subtotal": _same_amount(reply.subtotal, truth["subtotal"], currency),
        "tax": _same_amount(reply.tax, truth["tax"], currency),
        "total": _same_amount(reply.total, truth["total"], currency),
        # chapter 1 counts lines only: the reply has the truth's number of line items
        "line_items": len(reply.line_items) == len(truth["line_items"]),
    }
    return True, right


def chapter1_results(name=RECORDING):
    """Every chapter 1 document with its recorded reply scored: a list of (doc, valid, right, row) in chapter1_docs()
    order. The row keeps the reply's finish_reason, completion_tokens and text. Each reply's input is computed here and
    its hash checked against the recording's (recorded.mismatch_count)."""
    from lib import cases, recorded

    out = []
    for doc in chapter1_docs():
        row = recorded.lookup(name, doc["id"], chapter1_route(doc), chapter1_input(doc))
        assert row is not None, f"no recorded reply for {doc['id']}"
        model = receipts.Receipt if doc["id"].startswith("rcp-") else receipts.Invoice
        valid, right = chapter1_score(row["reply"], model, cases.truth_fields(doc))
        out.append((doc, valid, right, row))
    return out


def group_of(doc):
    """A chapter 1 document's class for reporting: receipts or invoices."""
    return "receipts" if doc["id"].startswith("rcp-") else "invoices"


def schema_errors(doc, row):
    """The schema errors of a recorded reply, as pydantic reports them: a list with a loc path for each (empty if valid)."""
    from pydantic import ValidationError
    from lib import receipts
    model = receipts.Receipt if doc["id"].startswith("rcp-") else receipts.Invoice
    try:
        model.model_validate_json(row["reply"])
    except ValidationError as e:
        return e.errors()
    return []


def invalid_cause(row, errs):
    """Why a reply is invalid: cut off by the token limit, not JSON at all, or a rule broken on one field."""
    if row["finish_reason"] == "length":
        return "cut off at the token limit"
    if not errs or not errs[0]["loc"]:
        return "not valid JSON"
    return f"rule broken on {errs[0]['loc'][0]}"


# Chapter 2: every field of a reply scored against its truth, with missing, wrong and extra counted apart; line items
# matched one to one. Introduced in chapter 2.
from difflib import SequenceMatcher

import numpy
from scipy.optimize import linear_sum_assignment

from lib import recorded

# The schema's amount fields: compared as numbers in the truth's currency. Every other field is compared as text.
AMOUNT_FIELDS = {"subtotal", "discount", "service_charge", "tax", "total", "cash_paid", "change"}
# A pair of line items is a match only when their amounts are equal and their descriptions are at least this similar.
LINE_MATCH_SIMILARITY = 0.5


def _similar(a, b):
    """Description similarity from 0 to 1, case-insensitive (difflib's ratio: the matching characters over both lengths)."""
    return SequenceMatcher(None, (a or "").lower(), (b or "").lower()).ratio()


def _amount_equal(a, b, currency):
    """True when both amounts are absent, or both read as the same number in the currency. An unreadable amount is not equal."""
    if a is None or b is None:
        return a is None and b is None
    try:
        return money.parse_amount(a, currency) == money.parse_amount(b, currency)
    except ValueError:
        return False


def match_line_items(reply_items, truth_items, currency="IDR"):
    """One-to-one matches between a reply's line items and the truth's, as (reply index, truth index) pairs.

    The cost of a pair is (1 minus description similarity), plus 1 when the amounts differ. scipy's
    linear_sum_assignment finds the assignment of least total cost (a modified Jonker-Volgenant algorithm, the method
    behind the name "Hungarian" here). Each item is then in at most one pair, so a reply cannot match one truth line twice."""
    if not reply_items or not truth_items:
        return []
    cost = numpy.zeros((len(reply_items), len(truth_items)))
    for i, r in enumerate(reply_items):
        for j, t in enumerate(truth_items):
            same = _amount_equal(r["amount"], t["amount"], currency)
            cost[i, j] = (1 - _similar(r["description"], t["description"])) + (0 if same else 1)
    rows, cols = linear_sum_assignment(cost)
    return [(int(i), int(j)) for i, j in zip(rows, cols)
            if _amount_equal(reply_items[i]["amount"], truth_items[j]["amount"], currency)
            and _similar(reply_items[i]["description"], truth_items[j]["description"]) >= LINE_MATCH_SIMILARITY]


def line_item_f1(reply_items, truth_items, currency="IDR"):
    """Precision over the reply's line items, recall over the truth's, from one-to-one matches; their harmonic mean.
    Two empty lists agree, so F1 is 1."""
    if not reply_items and not truth_items:
        return 1.0
    matched = len(match_line_items(reply_items, truth_items, currency))
    precision = matched / len(reply_items) if reply_items else 0.0
    recall = matched / len(truth_items) if truth_items else 0.0
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def field_status(field, reply_value, truth_value, currency):
    """'right', 'wrong', 'missing' (the truth has a value and the reply has none) or 'extra' (the reply has a value
    the truth leaves out). An amount is compared as a number in the currency; text is compared after trimming."""
    if reply_value is None and truth_value is None:
        return "right"
    if truth_value is None:
        return "extra"
    if reply_value is None:
        return "missing"
    if field in AMOUNT_FIELDS:
        same = _amount_equal(reply_value, truth_value, currency)
    else:
        same = reply_value.strip() == truth_value.strip()
    return "right" if same else "wrong"


def score_fields(doc, reply_text, truth):
    """Scores one reply on every field its schema has. Returns (valid, {field: status}). An invalid reply (not JSON,
    or breaking the schema) is wrong on every field, as chapter 1 counts it. line_items is right only when its
    line-item F1 is 1."""
    model = receipts.Receipt if doc["id"].startswith("rcp-") else receipts.Invoice
    fields = list(model.model_fields)
    try:
        reply = model.model_validate_json(reply_text)
    except ValueError:
        return False, {field: "wrong" for field in fields}
    currency = truth["currency"]
    status = {}
    for field in fields:
        if field == "line_items":
            reply_items = [{"description": i.description, "amount": i.amount} for i in reply.line_items]
            truth_items = [{"description": i["description"], "amount": i["amount"]} for i in truth["line_items"]]
            status[field] = "right" if line_item_f1(reply_items, truth_items, currency) == 1.0 else "wrong"
        else:
            status[field] = field_status(field, getattr(reply, field), truth[field], currency)
    return True, status


def all_fields_results(name=RECORDING):
    """Every chapter 1 document with its recorded reply scored on all its schema's fields: a list of
    (doc, valid, status, row) in chapter1_docs() order, status as score_fields gives it."""
    from lib import cases

    out = []
    for doc in chapter1_docs():
        row = recorded.lookup(name, doc["id"], chapter1_route(doc), chapter1_input(doc))
        assert row is not None, f"no recorded reply for {doc['id']}"
        valid, status = score_fields(doc, row["reply"], cases.truth_fields(doc))
        out.append((doc, valid, status, row))
    return out


def line_items_for(doc, reply_text):
    """A valid reply's line items against the truth's: (line-item F1, reply lines, truth lines, matched pairs)."""
    model = receipts.Receipt if doc["id"].startswith("rcp-") else receipts.Invoice
    from lib import cases

    reply = model.model_validate_json(reply_text).line_items
    got = [{"description": i.description, "amount": i.amount} for i in reply]
    want = [{"description": i["description"], "amount": i["amount"]} for i in cases.truth_fields(doc)["line_items"]]
    matched = match_line_items(got, want, cases.truth_fields(doc)["currency"])
    return line_item_f1(got, want, cases.truth_fields(doc)["currency"]), len(got), len(want), len(matched)


# Chapter 5 additions: character error rate (CER), line-matched. Introduced in chapter 5.

def edit_distance(a, b):
    """Character edit distance (Levenshtein): an insertion, a deletion or a substitution costs 1. Plain Python."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def without_spaces(text):
    return "".join(text.split())


def overlap_area(a, b):
    """The area two boxes (x0, y0, x1, y1) share; 0 when they don't overlap."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    return width * height if width > 0 and height > 0 else 0


def line_matched_cer(ref_lines, ocr_lines):
    """Character error rate with lines paired by their boxes. ref_lines and ocr_lines are [(text, box)].

    Each OCR box goes to the one reference line it overlaps most, so no character counts twice; a reference line takes
    every box that went to it (one reference line, many OCR lines). Each reference line's text is compared with its
    boxes' joined text, left to right, whitespace removed. A reference line with no box is all deletions. A box that overlaps no
    reference line is all insertions. Returns a dict: ref_chars, edits, cer, unpaired (reference lines with no
    box), unmatched (boxes with no reference line)."""
    owner = []  # for each OCR box: the index of its reference line, or None
    for _, ocr_box in ocr_lines:
        best = max(range(len(ref_lines)), key=lambda r: overlap_area(ref_lines[r][1], ocr_box), default=None)
        owner.append(best if best is not None and overlap_area(ref_lines[best][1], ocr_box) > 0 else None)
    ref_chars = edits = unpaired = 0
    for r, (ref_text, _) in enumerate(ref_lines):
        target = without_spaces(ref_text)
        mine = sorted((i for i, o in enumerate(owner) if o == r), key=lambda i: ocr_lines[i][1][0])  # left to right
        hypothesis = "".join(without_spaces(ocr_lines[i][0]) for i in mine)
        ref_chars += len(target)
        edits += edit_distance(target, hypothesis)
        unpaired += hypothesis == ""
    unmatched = [i for i, o in enumerate(owner) if o is None]
    edits += sum(len(without_spaces(ocr_lines[i][0])) for i in unmatched)
    return {"ref_chars": ref_chars, "edits": edits, "cer": edits / ref_chars,
            "unpaired": unpaired, "unmatched": len(unmatched)}


def whole_page_cer(ref_text, ocr_text):
    """Character error rate over the whole page, with no line pairing. It counts the page's reading order as well as
    its characters, so it is only as good as the order the boxes are joined in (ocr.reading_order)."""
    target = without_spaces(ref_text)
    return edit_distance(target, without_spaces(ocr_text)) / len(target)


# Chapter 6: cell F1 for the tables of a page (one document at a time, pooled by counts).
def _cell_key(text):
    """A cell's text with case, spaces and punctuation removed, so `2.704.000` and `2704000` are the same cell."""
    return re.sub(r"\W", "", text).lower()


def cell_counts(output_texts, truth_texts):
    """Cells matched one-to-one by their key: (matched, output cells, truth cells). Empty cells on either side count
    for nothing; a key that appears twice matches at most twice."""
    out = Counter(k for k in map(_cell_key, output_texts) if k)
    truth = Counter(k for k in map(_cell_key, truth_texts) if k)
    matched = sum((out & truth).values())
    return matched, sum(out.values()), sum(truth.values())


def cell_f1(matched, output_count, truth_count):
    """The harmonic mean of precision over output cells and recall over truth cells; 0 when nothing matched."""
    if not matched:
        return 0.0
    precision, recall = matched / output_count, matched / truth_count
    return 2 * precision * recall / (precision + recall)


# Chapter 5 fix: the text each reference line is paired with, by the rule line_matched_cer uses.
def row_hypotheses(ref_lines, ocr_lines):
    """One string per reference line, in order: the text of the boxes that overlap it most, joined left to right with
    whitespace removed, as line_matched_cer pairs them. A reference line with no box gives ''."""
    owner = []
    for _, ocr_box in ocr_lines:
        best = max(range(len(ref_lines)), key=lambda r: overlap_area(ref_lines[r][1], ocr_box), default=None)
        owner.append(best if best is not None and overlap_area(ref_lines[best][1], ocr_box) > 0 else None)
    out = []
    for r in range(len(ref_lines)):
        mine = sorted((i for i, o in enumerate(owner) if o == r), key=lambda i: ocr_lines[i][1][0])
        out.append("".join(without_spaces(ocr_lines[i][0]) for i in mine))
    return out


def truth_cell_count(truth_texts):
    """Truth cells as cell_counts counts them: the cells that have a key, so empty values count for nothing."""
    return sum(1 for k in map(_cell_key, truth_texts) if k)


def model_for(doc):
    """The pydantic model a document's reply is parsed into: Receipt for a receipt, Invoice for an invoice."""
    from lib import receipts
    return receipts.Receipt if group_of(doc) == "receipts" else receipts.Invoice


def reply_valid(doc, row):
    """1 when the recorded reply parses and passes the document's schema, 0 when it does not."""
    return 0 if schema_errors(doc, row) else 1


# Chapter 2 additions: every dev document a recording holds a reply for. Chapter 1's selection (chapter1_docs) is the
# first 30 documents; the free recording now holds all 100 dev documents, so chapter 2 reads the recording's own set.
# Introduced in chapter 2.

def recorded_docs(name=RECORDING):
    """The dev documents the recording holds a reply for: receipts first, then invoices, each in ID order."""
    from lib import cases, recorded

    held = recorded.replies(name)
    return [doc for doc in cases.load_receipts("dev") + cases.load_invoices("dev") if doc["id"] in held]


def recorded_results(name=RECORDING):
    """Every recorded document's reply scored on all its schema's fields: a list of (doc, valid, status, row) in
    recorded_docs() order, status as score_fields gives it. The replies are read as recorded; no input text is
    recomputed here, so no OCR runs."""
    from lib import cases, recorded

    held = recorded.replies(name)
    out = []
    for doc in recorded_docs(name):
        row = held[doc["id"]]
        valid, status = score_fields(doc, row["reply"], cases.truth_fields(doc))
        out.append((doc, valid, status, row))
    return out


def attribute_errors(pairs):
    """Attributes the fields wrong on OCR text, given one (ocr_status, true_status) pair per document. A field wrong on
    OCR and right on the true words is a reading error; a field still wrong on the true words is a model error. A field
    right on OCR and wrong on the true words is counted apart. Returns (counts, by_field): counts holds the totals, and
    by_field maps each field to [wrong with OCR, reading, model] in the order the statuses list them."""
    counts = {"scored": 0, "wrong_with_ocr": 0, "reading": 0, "model": 0, "right_only_with_true": 0}
    by_field = {}
    for ocr_status, true_status in pairs:
        for field, status in ocr_status.items():
            counts["scored"] += 1
            row = by_field.setdefault(field, [0, 0, 0])
            if status != "right":
                counts["wrong_with_ocr"] += 1
                row[0] += 1
                if true_status[field] == "right":  # the true words fix it, so the reading caused the error
                    counts["reading"] += 1
                    row[1] += 1
                else:  # the true words leave it wrong, so the model caused it
                    counts["model"] += 1
                    row[2] += 1
            elif true_status[field] != "right":
                counts["right_only_with_true"] += 1
    return counts, by_field


# Chapter 2 additions (fix pass): the extra subtotals beside the truth's total, and chapter 1's document accuracy.

def extra_subtotals(results):
    """Each valid reply whose subtotal is extra, as (doc, the reply's subtotal, the truth's total). The two amounts are
    asserted equal, so the example can print what the reply copied into the empty subtotal."""
    from lib import cases

    out = []
    for doc, valid, status, row in results:
        if not valid or status.get("subtotal") != "extra":
            continue
        truth = cases.truth_fields(doc)
        cur = truth["currency"]
        reply = model_for(doc).model_validate_json(row["reply"]).subtotal
        assert money.parse_amount(reply, cur) == money.parse_amount(truth["total"], cur), doc["id"]
        out.append((doc, reply, truth["total"]))
    return out


def chapter1_accuracies():
    """Each chapter 1 document's share of its five fields right, in chapter1_results() order."""
    return [sum(right.values()) / len(right) for _, _, right, _ in chapter1_results()]


def invented_amounts(doc, row):
    """The money fields a reply fills where the truth has none, and the count of its line amounts that no printed line
    of the truth has, as (fields, count). None when the reply is not valid JSON. Introduced in chapter 7."""
    import json
    from lib import cases, money
    try:
        reply = json.loads(row["reply"])
    except json.JSONDecodeError:
        return None
    truth = cases.truth_fields(doc)
    cur = truth["currency"]
    fields = [f for f in sorted(AMOUNT_FIELDS) if reply.get(f) is not None and truth[f] is None]
    # Amounts compared as numbers in the truth's currency, so 20.000 and 20,000 agree where the currency has no cents.
    printed = {money.parse_amount(i["amount"], cur) for i in truth["line_items"]
               if i["amount"] and money.is_amount(i["amount"], cur)}
    lines = [i for i in reply.get("line_items", []) if i.get("amount") and money.is_amount(i["amount"], cur)
             and money.parse_amount(i["amount"], cur) not in printed]
    return fields, len(lines)


def reply_line_items(doc, row):
    """A valid reply's line items as description and amount, or None when the reply is not valid. Introduced in
    chapter 7."""
    import json
    if schema_errors(doc, row):
        return None
    return [{"description": i["description"], "amount": i["amount"]} for i in json.loads(row["reply"])["line_items"]]


# Chapter 7 additions: the amounts a reply writes where the truth has none, split by what the receipt's word
# annotations print. Introduced in chapter 7.
AMOUNT_GROUPS = ("copied total", "printed elsewhere", "printed nowhere")


def unannotated_amounts(doc, row):
    """The amount strings a reply writes where the truth has none, as (where, raw text, group), or None when the reply
    is not JSON. where is a money field or "line amount". Only strings that money.is_amount reads count, so a
    rule-broken string such as '-40.00%' is left out. group is "copied total" when a money field the truth leaves empty
    holds the truth's total; "printed elsewhere" when CORD's word annotations print the amount; "printed nowhere"
    otherwise. A word is read as a number and compared with the amount, so a small number can match by chance."""
    import json
    from lib import cases, money
    try:
        reply = json.loads(row["reply"])
    except json.JSONDecodeError:
        return None
    truth = cases.truth_fields(doc)
    cur = truth["currency"]
    printed = {money.parse_amount(w["text"], cur) for line in doc["valid_line"] for w in line["words"]
               if money.is_amount(w["text"], cur)}
    total = money.parse_amount(truth["total"], cur) if truth["total"] and money.is_amount(truth["total"], cur) else None
    truth_lines = {money.parse_amount(i["amount"], cur) for i in truth["line_items"]
                   if i["amount"] and money.is_amount(i["amount"], cur)}
    out = []
    for field in sorted(AMOUNT_FIELDS):
        raw = reply.get(field)
        if raw is None or truth[field] is not None or not money.is_amount(raw, cur):
            continue
        value = money.parse_amount(raw, cur)
        if value == total:
            group = "copied total"
        elif value in printed:
            group = "printed elsewhere"
        else:
            group = "printed nowhere"
        out.append((field, raw, group))
    for item in reply.get("line_items", []):
        raw = item.get("amount")
        if not raw or not money.is_amount(raw, cur):
            continue
        value = money.parse_amount(raw, cur)
        if value in truth_lines:
            continue
        group = "printed elsewhere" if value in printed else "printed nowhere"
        out.append(("line amount", raw, group))
    return out

"""Arithmetic checks on a reply, finding each amount on the page, and a confidence for each field.

Introduced in chapter 8. Money stays in whole minor units throughout: rupiah for IDR, cents for USD and EUR, read by
lib.money's own reader, so no float is formed. Page checks read RapidOCR's boxes for receipts and pypdf's text layer for
born-digital invoices. The token confidence reads the logprobs of the 4B constrained recording with logprobs, which holds
45 documents: the 40 dev receipts and the first 5 born-digital dev invoices.
"""
import json
import math
import re

import numpy

from lib import SEED, money, stats

TOLERANCE = 1  # minor units: the one rupiah or cent a printed total may be off by from rounding
PLANT = 1000  # minor units added to one value when an error is planted: a thousand rupiah, or ten dollars
RECEIPT_AMOUNTS = ("subtotal", "discount", "service_charge", "tax", "total", "cash_paid", "change")
INVOICE_AMOUNTS = ("subtotal", "tax", "total")
NUMBER = re.compile(r"\d[\d.,]*\d|\d")  # a run of digits with separators: a candidate amount on a page


def minor(text, currency):
    """Whole minor units of an amount string: rupiah for IDR, cents for USD and EUR. Integers only."""
    negative, value, _ = money._split(text, currency)  # lib.money's reader; raises ValueError for text that is not an amount
    return -value if negative else value


def _minor_or_none(text, currency):
    return None if text is None else minor(text, currency)


def reply_values(reply):
    """A valid reply's sum fields in minor units: the line amounts, then the scalar amounts. cash_paid and change are
    kept for planted errors; no sum rule reads them."""
    c = reply.currency

    def amount(name):
        return _minor_or_none(getattr(reply, name, None), c)

    return {"lines": [_minor_or_none(item.amount, c) for item in reply.line_items], "subtotal": amount("subtotal"),
            "discount": amount("discount"), "service_charge": amount("service_charge"), "tax": amount("tax"),
            "total": amount("total"), "cash_paid": amount("cash_paid"), "change": amount("change")}


def truth_values(truth):
    """The same fields from a document's truth (lib.cases.truth_fields), in minor units."""
    c = truth["currency"]

    def amount(name):
        return _minor_or_none(truth.get(name), c)

    return {"lines": [_minor_or_none(item["amount"], c) for item in truth["line_items"]], "subtotal": amount("subtotal"),
            "discount": amount("discount"), "service_charge": amount("service_charge"), "tax": amount("tax"),
            "total": amount("total"), "cash_paid": amount("cash_paid"), "change": amount("change")}


def arithmetic(values):
    """The two sum rules. 'lines': the line amounts add up to the subtotal. 'total': the subtotal, plus tax and service
    charge, less the discount's size, equals the total. Each is True or False, or None when a value the rule needs is
    missing. A missing tax, service charge or discount counts as zero, as a document that prints none."""
    out = {"lines": None, "total": None}
    subtotal, lines = values["subtotal"], values["lines"]
    if subtotal is not None and lines and None not in lines:
        out["lines"] = abs(sum(lines) - subtotal) <= TOLERANCE
    if subtotal is not None and values["total"] is not None:
        expected = subtotal + (values["tax"] or 0) + (values["service_charge"] or 0) - abs(values["discount"] or 0)
        out["total"] = abs(expected - values["total"]) <= TOLERANCE
    return out


# The fields each rule reads. A planted error in any other field no rule can see.
COVERED = {"lines": ("lines", "subtotal"), "total": ("subtotal", "tax", "service_charge", "discount", "total")}


def planted(values):
    """One planted error per present value: the value with PLANT added. The first line amount stands for the line amounts.
    Returns (field, planted values) pairs in a fixed order."""
    out = []
    for name in ("subtotal", "discount", "service_charge", "tax", "total", "cash_paid", "change"):
        if values[name] is not None:
            changed = dict(values)
            changed[name] = values[name] + PLANT
            out.append((name, changed))
    if values["lines"] and values["lines"][0] is not None:
        changed = dict(values)
        changed["lines"] = [values["lines"][0] + PLANT] + values["lines"][1:]
        out.append(("lines", changed))
    return out


def amounts_in(text, currency):
    """Every number-like run in a text, as minor units. A run that is not an amount is skipped."""
    out = []
    for run in NUMBER.findall(text):
        try:
            out.append(minor(run, currency))
        except ValueError:
            pass
    return out


def find_in_boxes(target, boxes, currency="IDR"):
    """The best-scoring OCR box that holds the amount, as (score, (x0, y0, x1, y1)), or None. A box is (text, score, x0,
    y0, x1, y1), as lib.ocr.ocr_text_boxes gives it."""
    hits = [(float(score), tuple(int(round(float(c))) for c in (x0, y0, x1, y1)))  # whole pixels, plain numbers
            for text, score, x0, y0, x1, y1 in boxes if target in amounts_in(text, currency)]
    return max(hits, default=None)


def text_pages(path):
    """Each page's text layer, as pypdf extracts it."""
    from pypdf import PdfReader

    return [(page.extract_text() or "") for page in PdfReader(path).pages]


def find_in_pages(target, pages, currency):
    """The first (page, line) of the text layer that holds the amount, or None. Pages and lines count from 0."""
    for p, text in enumerate(pages):
        for line, row in enumerate(text.splitlines()):
            if target in amounts_in(row, currency):
                return (p, line)
    return None


def ground_values(doc, reply, boxes=None):
    """Finds each amount of a valid reply on the page, and an invoice number in an invoice's text layer. Returns
    {field: (found, score, where)}: where is the box (receipts) or the (page, line) of the first hit (invoices), and score is
    RapidOCR's score for the box, or None for the text layer. A field the reply leaves null is not in the result."""
    out = {}
    if doc["id"].startswith("rcp-"):
        for field in RECEIPT_AMOUNTS:
            value = getattr(reply, field)
            if value is None:
                continue
            hit = find_in_boxes(minor(value, "IDR"), boxes, "IDR")
            out[field] = (hit is not None, hit[0] if hit else None, hit[1] if hit else None)
        return out
    pages = text_pages(doc["pdf_path"])
    for field in INVOICE_AMOUNTS:
        value = getattr(reply, field)
        if value is None:
            continue
        where = find_in_pages(minor(value, reply.currency), pages, reply.currency)
        out[field] = (where is not None, None, where)
    if reply.invoice_number:
        joined = "".join("".join(pages).split())
        out["invoice_number"] = ("".join(reply.invoice_number.split()) in joined, None, None)
    return out


def token_spans(tokens, reply):
    """The character span of each generated token in the reply. The recorded token texts equal the reply with some commas
    removed (the comma tokens are not in the stream), so each token is matched to the next characters of the reply, passing
    over commas only. Raises ValueError if any other character is out of place, or if the reply holds characters no token has."""
    spans, p = [], 0
    for tok in tokens:
        text = tok["token"]
        start = None
        for ch in text:
            while p < len(reply) and reply[p] != ch:
                if reply[p] != ",":
                    raise ValueError(f"token {text!r} does not match the reply at character {p}")
                p += 1
            if p >= len(reply):
                raise ValueError("the tokens run past the end of the reply")
            if start is None:
                start = p
            p += 1
        spans.append((start if start is not None else p, p))
    if reply[p:].strip(",") != "":
        raise ValueError("the reply holds characters that no token has")
    return spans


def field_confidences(row, model):
    """Per scalar field of a recorded reply with logprobs: (probability, value tokens, value tokens the model did not rank
    first). The probability is exp of the sum of the logprobs of the tokens that overlap the field's value, so it is the
    chance the model gave that whole value before the grammar's mask. A token that straddles the value's edge counts in full.
    line_items is not a scalar and is left out."""
    text, toks = row["reply"], row["logprobs"]
    spans = token_spans(toks, text)
    decoder = json.JSONDecoder()
    out = {}
    for field in model.model_fields:
        if field == "line_items":
            continue
        marker = f'"{field}": '
        at = text.find(marker)
        if at < 0:
            continue
        start = at + len(marker)
        _, end = decoder.raw_decode(text, start)  # the value's end, as JSON reads it
        used = [i for i, (a, b) in enumerate(spans) if a < end and b > start]
        logp = sum(toks[i]["logprob"] for i in used)
        not_top = sum(toks[i]["token"] != toks[i]["top_logprobs"][0]["token"] for i in used)
        out[field] = (math.exp(logp), len(used), not_top)
    return out


def auc(scores, wrong):
    """The area under the ROC curve for telling right fields from wrong ones: the chance that a random right field scores
    above a random wrong one, with ties counted half. None when one of the two groups is empty."""
    s = numpy.asarray(scores, dtype=float)
    bad = numpy.asarray(wrong, dtype=bool)
    right, wrong_scores = s[~bad], s[bad]
    if right.size == 0 or wrong_scores.size == 0:
        return None
    diff = right[:, None] - wrong_scores[None, :]
    return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / (right.size * wrong_scores.size))


def paired_auc_gap(documents, seed=SEED, resamples=stats.RESAMPLES):
    """The AUC of signal A minus the AUC of signal B on the same fields, with a 95% percentile bootstrap interval over
    documents. documents holds one (scores_a, scores_b, wrong) per document, one entry per field. Returns (gap, low, high)."""

    def gap(picked):
        a = [x for i in picked for x in documents[i][0]]
        b = [x for i in picked for x in documents[i][1]]
        w = [x for i in picked for x in documents[i][2]]
        ga, gb = auc(a, w), auc(b, w)
        return None if ga is None or gb is None else ga - gb

    point = gap(range(len(documents)))
    rng = numpy.random.default_rng(seed)  # the same resamples on every run
    draws = []
    for _ in range(resamples):
        g = gap(rng.integers(0, len(documents), size=len(documents)))
        if g is not None:
            draws.append(g)
    low, high = numpy.percentile(draws, [2.5, 97.5])
    return point, float(low), float(high)


# The example-level functions: the scoring the chapter 8 examples print. Each returns counts; the examples print them.
from collections import Counter  # noqa: E402

COVERED_NAMES = set().union(*COVERED.values())  # the fields some sum rule reads


def is_planted(doc):
    """True for an invoice whose truth labels its printed total as off its arithmetic: the generator's planted cases."""
    return bool(doc.get("planted", {}).get("total_mismatch", False))


def flagged(rules):
    """True when a sum rule fails on the values it was run on."""
    return any(x is False for x in rules.values())


def truth_table(docs):
    """Each document's truth in minor units with its two rules, as (doc, values, rules). A document whose truth holds an
    amount no rule can read is returned apart, by ID: CORD writes a few amounts in forms the normalizer refuses."""
    from lib import cases

    readable, unreadable = [], []
    for doc in docs:
        try:
            values = truth_values(cases.truth_fields(doc))
        except ValueError:
            unreadable.append(doc["id"])
            continue
        readable.append((doc, values, arithmetic(values)))
    return readable, unreadable


def false_flags(readable, prefix):
    """The rules of each correct document of one kind whose rules can run, as a list of rule results."""
    return [a for d, _, a in readable if d["id"].startswith(prefix) and not is_planted(d)
            and any(x is not None for x in a.values())]


def planted_outcomes(readable):
    """The planted cases, counted. The labelled total mismatches, and one planted error per present field of each correct
    document, caught or missed. A missed error in a field some rule reads is asserted to sit on a document with no subtotal:
    there neither rule has a sum to test."""
    labelled = [a for d, _, a in readable if is_planted(d)]
    out = {"labelled": len(labelled), "labelled caught": sum(a["total"] is False for a in labelled),
           "labelled flagged": sum(flagged(a) for a in labelled), "planted": Counter(), "caught": Counter(),
           "missed without subtotal": 0}
    for doc, values, rules in readable:
        if is_planted(doc) or flagged(rules):
            continue  # planted cases and flagged truths are counted in their own lines
        for name, changed in planted(values):
            out["planted"][name] += 1
            if flagged(arithmetic(changed)):
                out["caught"][name] += 1
            elif name in COVERED_NAMES:
                assert values["subtotal"] is None, "a covered planted error was missed where a subtotal is printed"
                out["missed without subtotal"] += 1
    return out


def reply_outcomes(results):
    """Each valid recorded reply's sum rules against its own wrong fields: (valid count, counts by outcome). An invalid reply
    is counted apart by the caller, not checked here."""
    from lib import metrics

    counts = Counter()
    valid = 0
    for doc, is_valid, status, row in results:
        if not is_valid:
            continue
        valid += 1
        rules = arithmetic(reply_values(metrics.model_for(doc).model_validate_json(row["reply"])))
        wrong = any(s != "right" for s in status.values())
        if flagged(rules) and wrong:
            counts["flagged, with a wrong field"] += 1
        elif flagged(rules) and is_planted(doc):
            counts["flagged, right, on a planted page error"] += 1
        elif flagged(rules):
            counts["flagged, right, no page error (false flags)"] += 1
        elif wrong:
            counts["not flagged, with a wrong field (missed)"] += 1
        else:
            counts["not flagged, all fields right"] += 1
    return valid, counts


def ground_outcomes(results):
    """Each amount of each valid reply found on the page: receipts in RapidOCR's boxes, born-digital invoices in the text
    layer. Returns (counts, shown): counts by right or wrong and found or not, the invoice numbers found, and the nulls; shown
    holds the first three totals of each kind as (document ID, where, score or None), with where None when not found."""
    from lib import metrics, ocr

    counts, shown = Counter(), []
    for doc, valid, status, row in results:
        if not valid or (not doc["id"].startswith("rcp-") and doc["class"] != "born-digital"):
            continue  # invalid replies are counted apart; scanned and photographed invoices need OCR of each page
        is_receipt = doc["id"].startswith("rcp-")
        for s in status.values():
            if s == "missing":
                counts["missing (truth has a value, reply none)"] += 1
            elif s == "extra":
                counts["extra (reply has a value, truth none)"] += 1
        reply = metrics.model_for(doc).model_validate_json(row["reply"])
        boxes = ocr.ocr_text_boxes(doc["image_path"]) if is_receipt else None
        for field, (found, score, where) in ground_values(doc, reply, boxes).items():
            if field == "invoice_number":
                counts["invoice numbers, found"] += found
                counts["invoice numbers, checked"] += 1
                continue
            side = "right" if status[field] == "right" else "wrong"
            counts[f"amounts on the page, {side} values, found" if found
                   else f"amounts on the page, {side} values, not found"] += 1
            if field == "total" and sum(1 for s in shown if s[0][:3] == doc["id"][:3]) < 3:
                shown.append((doc["id"], where, score))
    return counts, shown


def calibration(rows, docs):
    """The confidences of the replies with logprobs, for the printed counts and the paired comparison. Returns a dict: the
    valid and invalid counts, the value tokens and how many the model did not rank first, the (probability, wrong) of each
    scalar field of a valid reply, the paired receipts' (probability, OCR score, wrong), and the replies whose tokens fit."""
    from lib import cases, metrics, ocr

    out = {"valid": 0, "invalid": 0, "tokens": 0, "not_top": 0, "single": [], "paired": [], "fitted": 0}
    for doc_id in sorted(rows):
        row, doc = rows[doc_id], docs[doc_id]
        token_spans(row["logprobs"], row["reply"])  # raises if a token does not fit its text: valid or not
        out["fitted"] += 1
        valid, status = metrics.score_fields(doc, row["reply"], cases.truth_fields(doc))
        if not valid:
            out["invalid"] += 1
            continue
        out["valid"] += 1
        model = metrics.model_for(doc)
        conf = field_confidences(row, model)
        for prob, n, not_first in conf.values():
            out["tokens"] += n
            out["not_top"] += not_first
        out["single"] += [(prob, status[f] != "right") for f, (prob, _, _) in conf.items() if f in status]
        if doc_id.startswith("rcp-"):
            reply = model.model_validate_json(row["reply"])
            grounded = ground_values(doc, reply, ocr.ocr_text_boxes(doc["image_path"]))
            pairs = [(conf[f][0], score if found else 0.0, status[f] != "right")
                     for f, (found, score, _) in grounded.items() if f in conf]
            out["paired"].append(([p for p, _, _ in pairs], [s for _, s, _ in pairs], [w for _, _, w in pairs]))
    return out


def queue_fields(rows, docs):
    """Each scalar field of a valid reply with logprobs: (document ID, confidence, wrong, a failed sum rule reads it), where
    the confidence is the lower of the value probability and the OCR part (0 when not found, 1 where there is no box or
    text-layer find to lower it). Returns (fields, invalid document IDs)."""
    from lib import cases, metrics, ocr

    fields, invalid = [], []
    for doc_id in sorted(rows):
        row, doc = rows[doc_id], docs[doc_id]
        valid, status = metrics.score_fields(doc, row["reply"], cases.truth_fields(doc))
        if not valid:
            invalid.append(doc_id)
            continue
        model = metrics.model_for(doc)
        reply = model.model_validate_json(row["reply"])
        conf = field_confidences(row, model)
        boxes = ocr.ocr_text_boxes(doc["image_path"]) if doc_id.startswith("rcp-") else None
        grounded = ground_values(doc, reply, boxes)
        broken = set()  # the fields of every failed sum rule
        for rule, ok in arithmetic(reply_values(reply)).items():
            if ok is False:
                broken.update(COVERED[rule])
        for field, (prob, _, _) in conf.items():
            if field not in status:
                continue
            ocr_part = 1.0  # a field with no amount on the page to locate lowers nothing
            if field in grounded:
                found, score, _ = grounded[field]
                ocr_part = (1.0 if score is None else score) if found else 0.0
            fields.append((doc_id, min(prob, ocr_part), status[field] != "right", field in broken))
    return fields, invalid


def surprisal(confidence):
    """The negative log of a probability, in nats: 0 for certain, larger as the probability falls. Zero is infinite."""
    return math.inf if confidence <= 0 else -math.log(confidence)


def queue_at(fields, invalid, cut):
    """What the queue sends at one surprisal cut in nats: (fields sent, wrong fields caught, documents sent). A field is sent
    when its surprisal is above the cut or a failed sum rule reads it; each invalid reply is sent whole."""
    sent = [(d, w) for d, c, w, rule in fields if surprisal(c) > cut or rule]
    return len(sent), sum(w for _, w in sent), len(dict.fromkeys(d for d, _ in sent)) + len(invalid)


def choose_cut(fields, invalid, grid):
    """The highest cut on the grid that catches at least two in three of the wrong fields: the most selective cut that
    still does. It is chosen on the dev documents, and the rule is stated here before any count is read."""
    wrong_total = sum(w for _, _, w, _ in fields)
    return max(cut for cut in grid if queue_at(fields, invalid, cut)[1] * 3 >= 2 * wrong_total)


READ_FIELDS = {"line_items" if f == "lines" else f for f in COVERED_NAMES}  # the status names of the fields a sum rule reads


def missed_by_reach(results):
    """The valid replies that no sum rule flags but that have a wrong field, counted by whether a wrong field is one a rule
    reads. A value that is wrong and still adds up passes a sum rule, so the first count is the rules' blind spot; the second
    is outside the rules' reach. Returns a Counter with the two keys."""
    from lib import metrics

    counts = Counter()
    for doc, is_valid, status, row in results:
        if not is_valid:
            continue
        rules = arithmetic(reply_values(metrics.model_for(doc).model_validate_json(row["reply"])))
        if flagged(rules) or all(s == "right" for s in status.values()):
            continue
        if any(status.get(f, "right") != "right" for f in READ_FIELDS):
            counts["missed, with a wrong field that a rule reads"] += 1
        else:
            counts["missed, wrong only in fields no rule reads"] += 1
    return counts


def field_statuses(rows, docs):
    """Over the valid replies with logprobs: the scalar fields that are not right, by status, the extra subtotals among
    them, and the valid invoice replies. A scalar field is one that field_confidences scores."""
    from lib import cases, metrics

    out = Counter()
    for doc_id in sorted(rows):
        row, doc = rows[doc_id], docs[doc_id]
        valid, status = metrics.score_fields(doc, row["reply"], cases.truth_fields(doc))
        if not valid:
            continue
        if doc_id.startswith("inv-"):
            out["valid invoice replies"] += 1
        for field in field_confidences(row, metrics.model_for(doc)):
            if field not in status or status[field] == "right":
                continue
            out[status[field]] += 1
            if status[field] == "extra" and field == "subtotal":
                out["extra subtotals"] += 1
    return out


def extra_found(results):
    """The extra amounts of the valid replies that the search covers, counted by whether the search finds each one on the
    page: receipts' RapidOCR boxes and born-digital invoices' text layers, as ground_outcomes searches them."""
    from lib import metrics, ocr

    counts = Counter()
    for doc, valid, status, row in results:
        if not valid or (not doc["id"].startswith("rcp-") and doc["class"] != "born-digital"):
            continue
        reply = metrics.model_for(doc).model_validate_json(row["reply"])
        boxes = ocr.ocr_text_boxes(doc["image_path"]) if doc["id"].startswith("rcp-") else None
        for field, (found, _, _) in ground_values(doc, reply, boxes).items():
            if field != "invoice_number" and status[field] == "extra":
                counts["extra amounts, found" if found else "extra amounts, not found"] += 1
    return counts

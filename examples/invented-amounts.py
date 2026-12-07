"""Amounts that a reply writes where the truth has none, on the 40 dev receipts both recordings hold, for the vision
model and for the 4B model on RapidOCR's text. Every reply that parses as JSON is checked, including one that breaks
a rule; only strings that money.is_amount reads are counted. Each amount is split by CORD's word annotations: a total
copied into an empty field, an amount printed elsewhere on the receipt, or an amount printed nowhere. The point rests
on the printed-nowhere count and the receipts it names."""
from collections import Counter

from lib import cases, metrics, recorded  # first: lib fixes the threads and seeds before any model library loads

docs = {d["id"]: d for d in cases.load_receipts("dev")}
vision = recorded.replies("vlm-2b")
ocr = recorded.replies("text-4b-constrained")
shared = sorted(set(vision) & set(ocr))
print("receipts both recordings hold:", len(shared))

for name, rows in (("vision", vision), ("OCR route", ocr)):
    found = {d: metrics.unannotated_amounts(docs[d], rows[d]) for d in shared}
    parsed = {d: out for d, out in found.items() if out is not None}
    print(f"{name}, replies read as JSON: {len(parsed)} of {len(shared)}")
    print(f"{name}, unparsed replies: {len(shared) - len(parsed)}")
    counts = Counter(group for out in parsed.values() for _, _, group in out)
    print(f"{name}, amounts the truth lacks: {sum(counts.values())}")
    for group in metrics.AMOUNT_GROUPS:
        print(f"{name}, {group}: {counts[group]}")
    nowhere = {d: [(w, raw) for w, raw, g in out if g == "printed nowhere"] for d, out in parsed.items()}
    with_nowhere = sorted(d for d, hits in nowhere.items() if hits)
    print(f"{name}, receipts with an amount printed nowhere: {len(with_nowhere)} of {len(parsed)}")
    print(f"{name}, receipts printed nowhere: {' '.join(with_nowhere) if with_nowhere else 'none'}")
    for d in with_nowhere:
        for where, raw in nowhere[d]:
            print(f"{name}, printed nowhere, {d}, {where}: {raw}")
    by_where = Counter(where for hits in nowhere.values() for where, _ in hits)
    for where in sorted(by_where):
        print(f"{name}, printed nowhere, {where}: {by_where[where]}")

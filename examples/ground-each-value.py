"""Finds each amount of the valid recorded replies on the page: receipts in RapidOCR's word boxes, born-digital invoices in
their text layer. Scanned and photographed invoices are left out, because each needs OCR of every rendered page. The point
rests on the found shares for right amounts and for wrong ones, and on the null answers counted against the truth. A value
found in the text layer is in the file, not necessarily seen on the page."""
from lib import checks, metrics  # first: lib fixes the threads and seeds before RapidOCR loads

results = metrics.recorded_results("text-4b-constrained")
counts, shown = checks.ground_outcomes(results)

for doc_id, where, score in shown:  # the first three totals of each kind, with where each was found
    kind = "box" if doc_id.startswith("rcp-") else "page and line"
    if where is None:
        print(f"{doc_id}, total: not found")
    elif score is None:
        print(f"{doc_id}, total: found, {kind} {where}")
    else:
        print(f"{doc_id}, total: found, {kind} {where}, score {score:.3f}")

print("amounts on the page, right values, found:", counts["amounts on the page, right values, found"])
print("amounts on the page, right values, not found:", counts["amounts on the page, right values, not found"])
print("amounts on the page, wrong values, found:", counts["amounts on the page, wrong values, found"])
print("amounts on the page, wrong values, not found:", counts["amounts on the page, wrong values, not found"])
right = counts["amounts on the page, right values, found"] + counts["amounts on the page, right values, not found"]
wrong = counts["amounts on the page, wrong values, found"] + counts["amounts on the page, wrong values, not found"]
print("wrong values not on the page, share:", f"{counts['amounts on the page, wrong values, not found'] / wrong:.3f}")
print("right values not on the page, share:", f"{counts['amounts on the page, right values, not found'] / right:.3f}")
print("invoice numbers found in the text layer:", f"{counts['invoice numbers, found']} of {counts['invoice numbers, checked']}")
print("null answers, extra (reply has a value, truth none):", counts["extra (reply has a value, truth none)"])
print("null answers, missing (truth has a value, reply none):", counts["missing (truth has a value, reply none)"])
extra = checks.extra_found(results)  # the extra amounts only: the search's reach on the values the truth lacks
print("extra amounts, found:", extra["extra amounts, found"])
print("extra amounts, not found:", extra["extra amounts, not found"])

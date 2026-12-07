"""Unit tests of the kinds olmOCR-bench uses, written for this book's born-digital pages: presence, reading order,
table rows and absence. The point rests on the counts: presence and reading order hold on every document, and absence
fails wherever a planted hidden string is in the text layer."""
import re
from lib import cases, pdfs  # first: lib fixes the threads and seeds before any extractor loads

MARKERS = ("HIDDEN-01", "HIDDEN-02", "HIDDEN-03", "HIDDEN-04")
docs = cases.load_invoices("dev", cls="born-digital")
results = {"presence": 0, "reading order": 0, "absence": 0}
rows_total = rows_ok = 0
for d in docs:
    text = "\n".join(pdfs.extract_page("pypdf", d["pdf_path"], i) for i in range(d["pages"]))
    flat = " ".join(text.split())  # one run of words, so a line break can't split a match
    truth = cases.truth_fields(d)

    names = (truth["invoice_number"], truth["supplier_name"], truth["buyer_name"])
    results["presence"] += all(" ".join(v.split()) in flat for v in names)

    pos, ordered = 0, True  # each description must be found after the one before it
    for item in truth["line_items"]:
        desc = " ".join(item["description"].split())
        found = flat.find(desc, pos)
        ordered = ordered and found >= 0
        pos = found + len(desc) if found >= 0 else pos
    results["reading order"] += ordered

    for item in truth["line_items"]:
        rows_total += 1
        want = re.sub(r"\D", "", item["amount"])  # digits only: 1,234.56 and 123456 match
        rows_ok += any(item["description"] in line and any(re.sub(r"\D", "", t) == want for t in line.split())
                       for line in text.split("\n"))

    results["absence"] += not any(m in text for m in MARKERS)

print("born-digital dev documents:", len(docs))
print("pages:", sum(d["pages"] for d in docs))
for kind in ("presence", "reading order", "absence"):
    print(f"{kind}: {results[kind]} of {len(docs)} documents")
print(f"table rows: {rows_ok} of {rows_total} line items")
assert results["presence"] == len(docs), "a presence test failed on a born-digital document"

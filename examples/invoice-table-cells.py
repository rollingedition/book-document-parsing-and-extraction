"""Two pdfplumber strategies read the line-item table of each born-digital dev invoice. No dev invoice draws column
lines, so the lines strategy finds no table, and the text strategy's inferred columns cut descriptions across cells."""
import re
import pdfplumber
from lib import cases  # first: lib fixes the threads and seeds before any extractor loads

LINES = {"vertical_strategy": "lines", "horizontal_strategy": "lines"}
TEXT = {"vertical_strategy": "text", "horizontal_strategy": "text"}
squash = lambda s: re.sub(r"\s", "", s)  # drops every space, so a cell boundary inside a word does not matter
docs = cases.load_invoices("dev", cls="born-digital")
items = exact = loose = joined = no_table = drawn = 0
for d in docs:
    truth = cases.truth_fields(d)["line_items"]
    with pdfplumber.open(d["pdf_path"]) as pdf:
        pages = pdf.pages[: d["pages"]]
        drawn += any(e["orientation"] == "h" for p in pages for e in p.edges)  # a rule or a shaded row
        ruled = [[" ".join((c or "").split()) for c in row]
                 for p in pages for t in p.extract_tables(LINES) for row in t]
        text_rows = [[c or "" for c in row] for p in pages for t in p.extract_tables(TEXT) for row in t]
        loose_rows = [" ".join(" ".join(row).split()) for row in text_rows]
    no_table += not ruled
    for item in truth:
        items += 1
        desc = " ".join(item["description"].split())
        want = re.sub(r"\D", "", item["amount"])  # digits only: 439.92 and 43992 both give 43992
        exact += any(desc in row and any(re.sub(r"\D", "", c) == want for c in row) for row in ruled)
        loose += any(desc in row and any(re.sub(r"\D", "", t) == want for t in row.split()) for row in loose_rows)
        joined += any(squash(desc) in squash("".join(row)) for row in text_rows)

print("born-digital dev documents:", len(docs))
print("line items in the truth:", items)
print("documents with no ruled table:", no_table, "of", len(docs))
print("documents with drawn horizontal edges:", drawn)
print("ruled rows holding the item's cells exactly:", exact, "of", items)
print("text strategy rows holding the description and amount:", loose, "of", items)
print("text strategy rows holding the description when cells are joined without spaces:", joined, "of", items)

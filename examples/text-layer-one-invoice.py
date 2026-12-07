"""pypdf reads the text layer of one born-digital dev invoice, page 1, with no OCR. The point rests on the invoice
number's line: the text layer carries the invoice's own characters, so the number is found exactly, with no
recognition error to explain."""
from lib import cases, pdfs  # first: the threads and seeds are fixed by lib before any reader loads

# The first born-digital dev invoice in sorted order: it has a text layer, so no render or OCR runs
doc = [d for d in cases.load_invoices("dev") if d["class"] == "born-digital"][0]
page = pdfs.page_text_layer(doc["pdf_path"], 0)    # page 1, as pypdf extracts it, with no OCR
lines = page.split("\n")

print("invoice:", doc["id"])
print("class:", doc["class"])
print("characters on page 1:", len(page))
print("lines on page 1:", len(lines))

number = cases.truth_fields(doc)["invoice_number"]  # the truth's invoice number, as printed
print("invoice number:", number)
found = [i for i, line in enumerate(lines) if number in line]
assert found, "the invoice number is not in the text layer of page 1"  # the prose relies on the number being read
print("invoice number's line:", found[0] + 1, "of", len(lines))
print("invoice number's line text:", lines[found[0]])

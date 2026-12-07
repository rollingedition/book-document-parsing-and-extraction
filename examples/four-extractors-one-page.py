"""Four extractors read the same page of one born-digital dev invoice, with no OCR. The point rests on the invoice
number: each extractor finds it on page 1, and after folding their words can be compared with pypdf's, so the words
each one misses can be named."""
import re
import unicodedata
from collections import Counter
from lib import cases, pdfs  # first: lib fixes the threads and seeds before any extractor loads

doc = cases.load_invoices("dev", cls="born-digital")[0]  # inv-dev-0003, page 1
number = cases.truth_fields(doc)["invoice_number"]        # the invoice number as the truth prints it
print("invoice:", doc["id"])
texts = {}
for name in pdfs.EXTRACTORS:
    text = pdfs.extract_page(name, doc["pdf_path"], 0).replace("\r\n", "\n")  # page index 0 is page 1
    texts[name] = text
    lines = text.split("\n")
    print(f"{name} characters: {len(text)}")
    print(f"{name} lines holding the invoice number: {sum(number in line for line in lines)}")

# Fold each text with NFKC and compare its words with pypdf's
folded = {name: unicodedata.normalize("NFKC", text).split() for name, text in texts.items()}
for name in pdfs.EXTRACTORS:
    shared = sum((Counter(folded["pypdf"]) & Counter(folded[name])).values())
    print(f"{name} words: {len(folded[name])}")
    print(f"{name} words shared with pypdf after NFKC: {shared} of {len(folded['pypdf'])}")
    if name != "pypdf":
        missed = sorted((Counter(folded["pypdf"]) - Counter(folded[name])).elements())
        print(f"{name} misses of pypdf's words after NFKC: {re.sub(r'HIDDEN-[0-9]+', 'MARKER', ' '.join(missed))}")

# The prose relies on every extractor finding the number on page 1
assert all(number in text for text in texts.values()), "an extractor did not find the invoice number"

"""Docling's standard pipeline turns one shipped report page into labelled elements, each with the page and the box it
came from. The page is an image with no text layer, so the output holds labels and boxes and no words."""
from lib import cases, layout  # first: lib fixes the threads and seeds before Docling loads
import os

PAGE = "annual_report_on_intra-eu_labour_mobility-KE0125029ENN-p022"  # a shipped ViDoRe page, CC-BY-4.0
path = os.path.join(cases.DATA, "research", "images", PAGE + ".jpg")
doc = layout.convert(path, max_pages=1)  # an image is one page; the limit refuses a longer input

items = [item for item, _ in doc.iterate_items()]  # every element, empty clusters included
print("page:", PAGE)
print("pages converted:", len(doc.pages))
print("elements:", len(items))
print("elements with a page and a box:", sum(1 for i in items if i.prov and i.prov[0].page_no == 1), "of", len(items))
for label, count in layout.label_counts(doc):
    print(f"label {label}: {count}")

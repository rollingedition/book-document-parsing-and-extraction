"""Chapter 4's four unit tests on granite-docling-258M's recorded DocTags, read back into Markdown for the dev invoice pages.
The document tests run on the invoices that are one page long, whose recorded page is the whole document; the other
documents count only in the marker lines. The point rests on the invoice-number line and on the marker lines, which count
each planted marker kind in the parser's output on the pages whose text layer holds it."""
from lib import review  # first: lib fixes the threads and seeds before docling loads

docs, text, page_of = review.granite_pages()
print("granite-docling pages parsed:", len(text))
print("documents with a recorded page:", len(page_of))
for cls in ("born-digital", "scanned", "photo"):  # the recorded pages' classes, as the generator labels them
    print(f"recorded pages, {cls}: {sum(docs[d]['class'] == cls for d in page_of)}")
one_page = sorted(d for d in page_of if docs[d]["pages"] == 1)  # a one-page document is its recorded page
print("one-page documents tested:", len(one_page))
print("documents with more than one page, not tested:", len(page_of) - len(one_page))
for cls in ("born-digital", "scanned", "photo"):
    print(f"one-page documents tested, {cls}: {sum(docs[d]['class'] == cls for d in one_page)}")

results, found, missing, dated, undated = review.invoice_tests(docs, text, page_of, one_page)
for kind in ("presence", "reading order", "absence"):
    print(f"{kind}: {sum(r[kind] for r in results.values())} of {len(results)} documents")
print(f"invoice number found: {found} of {len(results)} documents")
print("invoice numbers missing from the text:", " ".join(missing) if missing else "none")
for cls in ("born-digital", "scanned", "photo"):
    print(f"invoice numbers missing, {cls}: {sum(docs[d]['class'] == cls for d in missing)}")
print(f"invoice date found: {dated} of {len(results)} documents")
print("invoice dates missing from the text:", " ".join(undated) if undated else "none")
print(f"table rows: {sum(r['rows'] for r in results.values())} of {sum(r['items'] for r in results.values())} line items")
print("documents with no table row:", sum(r["rows"] == 0 for r in results.values()))

# A planted marker kind is counted on its own, over the pages whose text layer holds it, as chapter 6's
# layout-unit-tests does. Kinds 1, 3 and 4 are white, off the page or under an image, so the picture never draws them;
# kind 2 is 1-point black text that the page does draw: faint at this resolution, not invisible.
markers = review.marker_counts(text, docs)
for k, (holding, kept) in enumerate(markers):
    print(f"text layer holds marker kind {k + 1}: {holding} of {len(text)} pages")
    print(f"granite-docling keeps marker kind {k + 1}, on those pages: {kept} of {holding}")
print(f"planted marker kinds the parser keeps: {sum(kept > 0 for _, kept in markers)} of {len(markers)}")

"""Chapter 4's four unit tests, run on Docling's Markdown and on pypdf's text for a seeded sample of born-digital dev
invoices. The point rests on the paired lines and the marker lines: the two extractors pass the same three document
tests on the same documents, and the absence test is read one planted marker kind at a time."""
from lib import SEED, cases, layout, pdfs  # first: lib fixes the threads and seeds before Docling loads

PAGE_BUDGET = 11  # about 6.5 s a page at 2 threads, quiet: 11 pages fit the 90 s aim with margin
sample, pages, total = layout.sample(PAGE_BUDGET)

results = {"docling": [], "pypdf": []}
kept = {name: [0] * len(layout.MARKERS) for name in results}  # documents where each marker kind survives
for d in sample:
    truth = cases.truth_fields(d)
    texts = {"docling": layout.recorded(d["id"]).export_to_markdown(),  # the recorded conversion, not a live one
             "pypdf": "\n".join(pdfs.extract_page("pypdf", d["pdf_path"], i) for i in range(d["pages"]))}
    for name, text in texts.items():
        results[name].append(layout.unit_tests(text, truth))
        for k, marker in enumerate(layout.MARKERS):
            kept[name][k] += marker in text

print("sample seed:", SEED)
print("page budget:", PAGE_BUDGET)
print("documents in the sample:", len(sample), "of", total)
print("pages in the sample:", pages)
print("sampled documents:", " ".join(d["id"] for d in sample))
print("documents holding a marker, pypdf text:", sum(not r["absence"] for r in results["pypdf"]), "of", len(sample))
for name, res in results.items():
    for kind in ("presence", "reading order", "absence"):
        print(f"{name} {kind}: {sum(r[kind] for r in res)} of {len(res)} documents")
    print(f"{name} table rows: {sum(r['rows'] for r in res)} of {sum(r['items'] for r in res)} line items")
    for k in range(len(layout.MARKERS)):
        print(f"{name} keeps marker kind {k + 1}: {kept[name][k]} of {len(res)} documents")
pairs = list(zip(results["docling"], results["pypdf"]))
for kind in ("presence", "reading order", "absence"):
    only_docling = sum(a[kind] and not b[kind] for a, b in pairs)
    only_pypdf = sum(b[kind] and not a[kind] for a, b in pairs)
    print(f"{kind}, paired: right only in Docling {only_docling}, right only in pypdf {only_pypdf}")

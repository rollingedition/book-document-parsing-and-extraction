"""Cell F1 on the line-item tables of a seeded sample of born-digital dev invoices: Docling's TableFormer (accurate)
against pdfplumber's text strategy, chapter 4's table method. Docling reads the recording docling-current, since its
layout model's output differs between CPUs at the same pins. The figure draws inv-dev-0059, where Docling's layout model
found no table, as paths only."""
from lib import SEED, cases, layout, metrics, stats  # first: lib fixes the threads and seeds before Docling loads
from lib.figures import save
from collections import Counter

PAGE_BUDGET = 11  # TableFormer at 2 threads, quiet: about 6.5 s a page, so 11 pages fit 120 s with margin
sample, pages, total = layout.sample(PAGE_BUDGET)

# The recorded conversions: the same scores on every CPU, since the recording is the one the layout model wrote.
tally, diffs, tables, no_table, higher, converted = layout.score_tables_recorded(sample)

sums = {k: [sum(x[i] for x in v) for i in range(3)] for k, v in tally.items() if k != "truth"}
print("sample seed:", SEED)
print("page budget:", PAGE_BUDGET)
print("pages in the sample:", pages)
print("documents in the sample:", len(sample), "of", total)
print("sampled documents:", " ".join(d["id"] for d in sample))
print("tables found by Docling:", tables)
print("invoices where Docling found no table:", no_table, "of", len(sample))
print("invoices where Docling's cell F1 is higher:", higher, "of", len(sample))
print("cells in the truth:", sum(tally["truth"]))
for name, label in (("docling", "Docling TableFormer"), ("plumber", "pdfplumber text strategy")):
    m, out, _ = sums[name]
    print(f"{label}, cells output: {out}")
    print(f"{label}, cells matched: {m}")
    print(f"{label}, cell F1: {metrics.cell_f1(*sums[name]):.3f}")
mean, low, high = stats.bootstrap_interval(diffs)
print(f"paired difference in document cell F1, Docling minus pdfplumber: {mean:.3f}")
print(f"95% interval low: {low:.3f}")
print(f"95% interval high: {high:.3f}")
print("established difference:", "yes" if low > 0 or high < 0 else "no")

fd = next(d for d in sample if d["id"] == "inv-dev-0059")  # one page, where Docling's layout model found no table
fig, hits, boxes = layout.missed_table_figure(fd, converted)
print("figure invoice:", fd["id"])
print("figure truth words in the region:", hits)
print("figure tables found by Docling:", len(converted[fd["id"]].tables))
print("figure boxes drawn:", len(boxes))
for label, count in sorted(Counter(i.label.value for i in boxes).items()):
    print(f"figure label {label}:", count)
save(fig, "invoice-page-tables")

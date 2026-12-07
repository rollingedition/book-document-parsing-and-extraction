"""Triage sorts each dev invoice from measurements of its pages, before an extractor or an OCR engine is chosen: text
characters, the share of the page the largest image covers, and invisible text. The point rests on the verdicts: every
born-digital document is triaged born-digital, and no scanned or photographed page has a text layer."""
from collections import Counter
from lib import cases, pdfs  # first: lib fixes the threads and seeds before any reader loads
from lib.figures import ACCENT, INK, MUTED, new_figure, save

docs = cases.load_invoices("dev")
totals = Counter(d["class"] for d in docs)
verdicts, points = Counter(), []
for doc in docs:
    rows = pdfs.triage_page(doc)
    verdicts[(doc["class"], pdfs.triage_verdict(rows))] += 1
    points += rows
print("dev invoices:", len(docs))
print("pages:", len(points))
for (cls, v), n in sorted(verdicts.items()):
    print(f"{cls} documents triaged {v}: {n} of {totals[cls]}")
for cls in ("born-digital", "scanned", "photo"):
    pts = [p for p in points if p[0] == cls]
    print(f"{cls} pages with text: {sum(p[1] > 0 for p in pts)} of {len(pts)}")
imaged = [p[2] for p in points if p[0] != "born-digital"]
born = [p[2] for p in points if p[0] == "born-digital"]
print(f"lowest image share on scanned or photographed pages: {round(100 * min(imaged))}%")
print(f"highest image share on born-digital pages: {round(100 * max(born))}%")

# One mark per page, by the generator's class; symlog keeps the zero-character pages on the axis
fig, ax = new_figure()
for cls, name, color, marker in (("born-digital", "born-digital", ACCENT, "o"), ("scanned", "scanned", MUTED, "s"),
                                 ("photo", "photographed", INK, "^")):
    pts = [p for p in points if p[0] == cls]
    ax.scatter([p[1] for p in pts], [p[2] for p in pts], color=color, marker=marker, alpha=0.6, label=name)
ax.axhline(0.5, linestyle="--", color=MUTED, linewidth=1)  # the half-page threshold of the rule
ax.set_xscale("symlog", linthresh=1)
ax.set_xlabel("text characters on the page")
ax.set_ylabel("share of the page the largest image covers")
ax.legend()
save(fig, "triage")
assert verdicts[("born-digital", "born-digital")] == totals["born-digital"], "a born-digital document was not triaged so"

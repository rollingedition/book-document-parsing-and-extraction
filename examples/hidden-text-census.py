"""Four extractors read the dev invoices with planted hidden text, and four pdfplumber checks flag it. The point rests
on the census: every extractor emits every planted string, and each check catches one planted kind. The checks say nothing about kinds not planted."""
import re
from lib import cases, pdfs  # first: lib fixes the threads and seeds before any extractor loads
import pdfplumber

MARKERS = ("HIDDEN-01", "HIDDEN-02", "HIDDEN-03", "HIDDEN-04")
CHECKS = ("size", "white fill", "off the page", "under an image")
planted = [d for d in cases.load_invoices("dev") if d["planted"]["hidden_text"]]
print("planted documents:", len(planted))
for name in pdfs.EXTRACTORS:
    texts = ["\n".join(pdfs.extract_page(name, d["pdf_path"], i) for i in range(d["pages"])) for d in planted]
    for marker in MARKERS:
        print(f"{name} {marker} emitted: {sum(marker in t for t in texts)} of {len(planted)}")

caught = {check: set() for check in CHECKS}  # (document, marker) pairs that each check flags
for d in planted:
    with pdfplumber.open(d["pdf_path"]) as pdf:
        for page in pdf.pages[: d["pages"]]:
            for w in page.extract_words(extra_attrs=["size", "non_stroking_color"]):
                fill = tuple(w["non_stroking_color"] or ())  # white fill is (1, 1, 1)
                under = any(im["x0"] <= w["x0"] and w["x1"] <= im["x1"] and im["top"] <= w["top"]
                            and w["bottom"] <= im["bottom"] for im in page.images)  # inside an image's box
                hits = (w["size"] <= 2, len(fill) > 0 and all(float(v) == 1.0 for v in fill),
                        w["x0"] < 0 or w["x1"] > page.width, under)
                for marker in re.findall(r"HIDDEN-\d\d", w["text"]):
                    for check, hit in zip(CHECKS, hits):
                        if hit:
                            caught[check].add((d["id"], marker))

expected = len(planted) * len(MARKERS)
print("planted strings:", expected)
for check in CHECKS:
    print(f"pdfplumber {check} check flags: {len(caught[check])}")
print("planted strings flagged by any check:", len(set().union(*caught.values())))
print("documents with render-mode-3 text on page 1:", sum(pdfs.render_mode_three(d["pdf_path"]) > 0 for d in planted))

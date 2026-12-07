"""Scores RapidOCR's text boxes on 20 dev receipts against CORD's printed rows, with each box paired to the row it overlaps
most. The point rests on the line-matched CER: each row is compared with the text of the boxes that sit on it, so the
order of the rows does not enter. Tesseract (PSM 6) uses the same pairing; its tessdata ships in the book, and a missing
file is named in the output."""
from lib import cases, ocr, metrics  # first: lib fixes the threads and seeds before RapidOCR loads

docs = cases.load_receipts("dev")[:20]  # dev receipts 0 to 19 in sorted order
print("receipts:", len(docs))
totals = {"ref_lines": 0, "ref_chars": 0, "edits": 0, "unpaired": 0, "unmatched": 0}
for doc in docs:
    ref = ocr.cord_rows(doc)
    hyp = ocr.ocr_text_boxes(doc["image_path"])
    result = metrics.line_matched_cer(ref, ocr.boxed(hyp))
    totals["ref_lines"] += len(ref)
    for key in ("ref_chars", "edits", "unpaired", "unmatched"):
        totals[key] += result[key]  # CER pools the counts over documents; it doesn't average the rates

print("reference lines (printed rows):", totals["ref_lines"])
print("reference characters:", totals["ref_chars"])
print("RapidOCR edits:", totals["edits"])
print("reference lines with no OCR box:", totals["unpaired"])
print("OCR boxes with no reference line:", totals["unmatched"])
print("RapidOCR line-matched CER:", f"{totals['edits'] / totals['ref_chars']:.1%}")
tesseract = ocr.tesseract_cer(docs)  # None when tessdata is missing, and the reason is printed
if tesseract is not None:
    print("Tesseract line-matched CER:", f"{tesseract[0]:.1%}")

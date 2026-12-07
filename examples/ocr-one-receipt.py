"""RapidOCR reads one dev receipt: its text boxes, the lines the pipeline joins them into, and the line that carries the
truth's total. The point rests on the total's line: the model reads the joined lines, and a line that is misread is
where a wrong total comes from."""
from lib import ocr, money, cases  # first: the threads and seeds are fixed by lib before RapidOCR loads
import re

CONFIDENCE_CUT = 0.8    # the chapter's illustrative cut-off for a line to be trusted, not a tuned value

doc = cases.load_receipts("dev")[0]                # the first dev receipt in sorted order
boxes = ocr.ocr_boxes(doc["image_path"])           # RapidOCR's text boxes: (text, score, y_top, x_left, height)
lines = ocr.ocr_lines(doc["image_path"])           # the boxes joined into rows: (text, score, y_top, x_left)
scores = [score for _, score, *_ in lines]

print("receipt:", doc["id"])
print("text boxes found:", len(boxes))
print("lines read:", len(lines))
print("mean confidence:", f"{sum(scores) / len(scores):.3f}")
print(f"lines below the cut-off of {CONFIDENCE_CUT}:", sum(s < CONFIDENCE_CUT for s in scores))

# The text the model is given, exactly as the recording computed it: the joined lines, with no confidences
print("model input, one line per row:")
print(ocr.receipt_text(doc["image_path"]))

# The truth's total in rupiah, so a line's amount is compared as a number, never as the printed string
total = money.parse_amount(cases.truth_fields(doc)["total"], "IDR")
# Lines where some printed amount reads as the same number of rupiah as the truth's total
# A printed amount is a run of digits with . or , between them; a line's amounts are the runs that read as rupiah
matches = [i for i, (text, *_) in enumerate(lines)
           if any(money.is_amount(tok, "IDR") and money.parse_amount(tok, "IDR") == total
                  for tok in re.findall(r"\d[\d.,]*", text))]
assert matches, "the truth's total is on no OCR line"  # the prose relies on the total being read at all
where = matches[-1]                                # the lowest such line: the total is printed after the items
print("total's line:", where + 1, "of", len(lines))
print("total's line text:", lines[where][0])
print("total's line confidence:", f"{lines[where][1]:.3f}")

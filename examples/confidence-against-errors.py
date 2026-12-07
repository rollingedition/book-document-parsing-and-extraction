"""Reads 20 dev receipts with RapidOCR and counts how many text boxes read wrong at each confidence band. A box is right
when its text, without spaces, appears in its printed row's reference text, and a box that overlaps no row is wrong. The
point rests on the wrong counts in the top band, where a confidence score is high and the box is still wrong, and on what a
cut at 0.95 would send to a person. The bands are the chapter's, not a tuned cut-off."""
from lib import cases, ocr, metrics  # first: lib fixes the threads and seeds before RapidOCR loads

BANDS = ((0.0, 0.8), (0.8, 0.95), (0.95, 1.01))  # 0.8 is the chapter's illustrative line, not a standard
NAMES = ("below 0.80", "from 0.80 to below 0.95", "0.95 or more")
docs = cases.load_receipts("dev")[:20]  # dev receipts 0 to 19 in sorted order
print("receipts:", len(docs))

boxes = [0] * len(BANDS)
wrong = [0] * len(BANDS)
near = 0  # boxes within 0.02 of the 0.8 line: a small score change moves them across it
for doc in docs:
    rows = ocr.cord_rows(doc)
    for text, score, x0, y0, x1, y1 in ocr.ocr_text_boxes(doc["image_path"]):
        # the row the box overlaps most, as line_matched_cer pairs it; a box that overlaps no row is wrong
        best = max(range(len(rows)), key=lambda r: metrics.overlap_area(rows[r][1], (x0, y0, x1, y1)), default=None)
        is_right = (best is not None and metrics.overlap_area(rows[best][1], (x0, y0, x1, y1)) > 0
                    and metrics.without_spaces(text) in metrics.without_spaces(rows[best][0]))
        band = next(i for i, (lo, hi) in enumerate(BANDS) if lo <= score < hi)
        boxes[band] += 1
        wrong[band] += not is_right
        near += abs(score - 0.8) <= 0.02

for i, name in enumerate(NAMES):
    print(f"boxes with confidence {name}:", boxes[i])
    print(f"wrong boxes with confidence {name}:", wrong[i])
print("boxes with confidence within 0.02 of 0.80:", near)
print("boxes in all:", sum(boxes))
# a cut at 0.95 sends every box below it to a person and passes the rest
print("boxes below 0.95 sent to a person:", boxes[0] + boxes[1])
print("of those, wrong:", wrong[0] + wrong[1])
print("of those, right:", boxes[0] + boxes[1] - wrong[0] - wrong[1])
print("wrong boxes at 0.95 or more that pass:", wrong[2])

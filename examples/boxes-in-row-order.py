"""Reads the same 20 dev receipts and compares the orders in which their boxes can be put into a page. The engine returns
boxes with no order, so the pipeline imposes one. A sort by box center scrambles each printed row; the row join of chapter 1
restores the order. The join keeps rows and loses columns, so a joined line can carry more than one printed row. The point
rests on the whole-page CER under each order, and on the joined lines that span more than one printed row."""
from lib import cases, ocr, metrics  # first: lib fixes the threads and seeds before RapidOCR loads


def owner(ref, box):
    """The printed row a box is paired with, as line_matched_cer pairs it; None when it overlaps no row."""
    best = max(range(len(ref)), key=lambda r: metrics.overlap_area(ref[r][1], box[2:]), default=None)
    return best if best is not None and metrics.overlap_area(ref[best][1], box[2:]) > 0 else None


docs = cases.load_receipts("dev")[:20]  # dev receipts 0 to 19 in sorted order
print("receipts:", len(docs))
ref_chars = edits = center_edits = row_edits = joined = spanning = 0
example = None
for doc in docs:
    ref = ocr.cord_rows(doc)
    boxes = ocr.ocr_text_boxes(doc["image_path"])
    result = metrics.line_matched_cer(ref, ocr.boxed(boxes))
    ref_chars += result["ref_chars"]
    edits += result["edits"]
    page_ref = metrics.without_spaces("".join(text for text, _ in ref))
    by_center = sorted(boxes, key=lambda t: ((t[3] + t[5]) / 2, t[2]))  # the plain sort by box center
    center_edits += metrics.edit_distance(page_ref, metrics.without_spaces("".join(t[0] for t in by_center)))
    rows = ocr.box_rows(boxes)  # the chapter 1 join's rows, each left to right
    row_edits += metrics.edit_distance(page_ref, metrics.without_spaces("".join(t[0] for r in rows for t in r)))
    for row in rows:
        printed = {owner(ref, box) for box in row} - {None}
        joined += 1
        spanning += len(printed) > 1
        if example is None and doc["id"] == "rcp-dev-0007" and len(printed) > 1:
            example = (" ".join(box[0] for box in row), len(printed))

print("RapidOCR line-matched CER:", f"{edits / ref_chars:.1%}")
print("whole-page CER, boxes sorted by center:", f"{center_edits / ref_chars:.1%}")
print("whole-page CER, boxes in row order:", f"{row_edits / ref_chars:.1%}")
print("joined lines:", joined)
print("joined lines spanning more than one printed row:", spanning)
if example is not None:
    print("rcp-dev-0007, joined line spanning printed rows:", example[0])
    print("printed rows on that joined line:", example[1])

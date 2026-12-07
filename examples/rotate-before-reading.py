"""Reads 10 dev receipts photographed sideways, a quarter turn clockwise, and reads each of the four turns of the photo.
The pick is the turn whose read keeps the most characters at confidence 0.8 or more; that rule is this example's, not a
standard. The point rests on the whole-page CER of the sideways read, of the picked read, and of the unrotated photo, and on
how many picks undo the sideways turn."""
from lib import cases, ocr, metrics  # first: lib fixes the threads and seeds before RapidOCR loads

CUT = 0.8  # the confidence a box needs to count as read; the chapter's illustrative line


def page_text(boxes):
    """The read's text in reading order: row by row from the top, left to right within each row (ocr.reading_order)."""
    return "".join(text for text, *_ in ocr.reading_order(boxes))


docs = cases.load_receipts("dev")[:10]  # dev receipts 0 to 9 in sorted order
print("receipts:", len(docs))
edits = {"sideways": 0, "picked": 0, "unrotated": 0}
ref_chars = 0
undone = 0
for doc in docs:
    reference = metrics.without_spaces("".join(text for text, _ in ocr.cord_rows(doc)))
    ref_chars += len(reference)
    sideways = ocr.turned(doc["image_path"], 1)
    reads = {}
    for turn in range(4):  # the turns that could undo the sideways one, each read in full
        reads[turn] = ocr.ocr_text_boxes(ocr.turned(sideways, turn))
    pick = max(range(4), key=lambda t: (sum(len(text) for text, s, *_ in reads[t] if s >= CUT), -t))
    undone += (pick == 3)  # turning three more quarters undoes the one the photo was taken with
    edits["sideways"] += metrics.edit_distance(reference, metrics.without_spaces(page_text(reads[0])))
    edits["picked"] += metrics.edit_distance(reference, metrics.without_spaces(page_text(reads[pick])))
    edits["unrotated"] += metrics.edit_distance(reference, metrics.without_spaces(
        page_text(ocr.ocr_text_boxes(doc["image_path"]))))

print("whole-page CER, photo as taken sideways:", f"{edits['sideways'] / ref_chars:.1%}")
print("whole-page CER, after the picked turn:", f"{edits['picked'] / ref_chars:.1%}")
print("whole-page CER, unrotated photo:", f"{edits['unrotated'] / ref_chars:.1%}")
print("picks that undo the sideways turn:", undone)

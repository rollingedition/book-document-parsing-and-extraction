"""Reads the same 20 dev receipts and checks the amounts the engine reads. An amount is a CORD segment that the IDR money
rules accept and that has a thousands or decimal mark, so a bare quantity does not count. The engine's text on each segment
is parsed the same way and compared with the printed value. The point rests on the share of amounts read to the wrong value,
and on the line-matched CER of amount segments against the other segments. The mechanism is shown on one example."""
from lib import cases, ocr, metrics, money  # first: lib fixes the threads and seeds before RapidOCR loads


def value(text):
    """The IDR value a string reads as, or None when the money rules reject it."""
    try:
        return money.parse_amount(text, "IDR")
    except ValueError:
        return None


docs = cases.load_receipts("dev")[:20]  # dev receipts 0 to 19 in sorted order
print("receipts:", len(docs))
print("mechanism, 45.500 reads as:", value("45.500"))
print("mechanism, 45.50 reads as:", value("45.50"))
amounts = right = 0
edits = {True: 0, False: 0}
chars = {True: 0, False: 0}
for doc in docs:
    segs = ocr.cord_lines(doc)  # CORD's segments: a price is its own segment, where a row can hold name and count too
    hyp = metrics.row_hypotheses(segs, ocr.boxed(ocr.ocr_text_boxes(doc["image_path"])))
    for (text, _), read in zip(segs, hyp):
        is_amount = money.is_amount(text, "IDR") and any(mark in text for mark in ".,")
        chars[is_amount] += len(metrics.without_spaces(text))
        edits[is_amount] += metrics.edit_distance(metrics.without_spaces(text), read)
        if is_amount:
            amounts += 1
            right += value(read) is not None and value(read) == value(text)

print("amount segments on the page:", amounts)
print("amount segments read to the right value:", right)
print("share of amount segments read wrong:", f"{(amounts - right) / amounts:.1%}")
print("line-matched CER, amount segments:", f"{edits[True] / chars[True]:.1%}")
print("line-matched CER, other segments:", f"{edits[False] / chars[False]:.1%}")

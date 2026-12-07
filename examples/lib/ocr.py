"""RapidOCR, and the chapter 1 input text of a receipt. Introduced in chapter 1 (the rough pipeline's reader).

`ocr_lines` returns the text lines in reading order (top to bottom, left to right within a row), with their scores.
The recordings and the examples call the same functions, so a recorded reply's input is the text an example computes.
"""
import functools
import hashlib
import os

from lib import THREADS


@functools.lru_cache(maxsize=1)
def _engine(threads=THREADS):
    from rapidocr.main import RapidOCR

    return RapidOCR(params={"EngineConfig.onnxruntime.intra_op_num_threads": threads,
                            "EngineConfig.onnxruntime.inter_op_num_threads": 1})


def ocr_boxes(image, threads=THREADS):
    """image: a path or a PIL image (RGB). Returns RapidOCR's text boxes as (text, score, y_top, x_left, height),
    sorted top to bottom. Each box is a detected region with the text read in it and the engine's score for it."""
    result = _engine(threads)(image)
    items = []
    for txt, score, box in zip(result.txts or [], result.scores or [], result.boxes if result.boxes is not None else []):
        ys = [p[1] for p in box]
        xs = [p[0] for p in box]
        items.append((str(txt), float(score), min(ys), min(xs), max(ys) - min(ys)))
    items.sort(key=lambda t: (t[2], t[3]))
    return items


def ocr_lines(image, threads=THREADS):
    """image: a path or a PIL image (RGB). Returns [(text, score, y_top, x_left)] in reading order: the boxes of
    ocr_boxes joined into rows, each row keeping the lowest score of its boxes."""
    items = ocr_boxes(image, threads)
    rows, current, row_top, row_h = [], [], None, 0.0
    for it in items:  # group boxes whose tops fall within half a line height into one row
        if current and it[2] - row_top > row_h / 2:
            rows.append(current)
            current = []
        if not current:
            row_top, row_h = it[2], it[4]
        current.append(it)
    if current:
        rows.append(current)
    lines = []
    for row in rows:
        row.sort(key=lambda t: t[3])
        lines.append((" ".join(t[0] for t in row), min(t[1] for t in row), row[0][2], row[0][3]))
    return lines


def receipt_text(image_path):
    """The chapter 1 receipt input: OCR text, one line per row, with no scores or boxes."""
    return "\n".join(text for text, *_ in ocr_lines(image_path))


def text_sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# Chapter 5 additions: line boxes, the CORD reference lines, image changes, and Tesseract.

TESSDATA_FILES = ("eng.traineddata", "ind.traineddata")  # the tessdata_fast files the Tesseract route names
TESSDATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "tessdata")  # shipped in the book


def ocr_text_boxes(image, threads=THREADS):
    """RapidOCR's text boxes, unjoined: [(text, score, x0, y0, x1, y1)] in top-to-bottom, left-to-right order. A box is
    one detected region, often a column of a row. Chapter 5 pairs these with CORD's reference lines: joining a row's boxes
    gives one line that overlaps several reference lines, and its text would count in each of them."""
    result = _engine(threads)(image)
    out = []
    for txt, score, box in zip(result.txts or [], result.scores or [], result.boxes if result.boxes is not None else []):
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        out.append((str(txt), float(score), min(xs), min(ys), max(xs), max(ys)))
    return sorted(out, key=lambda t: (t[3], t[2]))


def cord_lines(doc):
    """CORD's reference lines for one receipt: [(text, (x0, y0, x1, y1))] in reading order, in the pixels of the image
    file. A line's text is its words, left to right, joined with no space; its box is the union of the words' quads.
    CORD's quads are in the source size (`source_size`), and the image file is a copy at `size`, so they are scaled."""
    sx = doc["image"]["size"][0] / doc["image"]["source_size"][0]
    sy = doc["image"]["size"][1] / doc["image"]["source_size"][1]
    lines = []
    for line in doc["valid_line"]:
        words = sorted(line["words"], key=lambda w: min(w["quad"][k] for k in ("x1", "x2", "x3", "x4")))
        xs = [w["quad"][k] * sx for w in words for k in ("x1", "x2", "x3", "x4")]
        ys = [w["quad"][k] * sy for w in words for k in ("y1", "y2", "y3", "y4")]
        lines.append(("".join(w["text"] for w in words), (min(xs), min(ys), max(xs), max(ys))))
    return sorted(lines, key=lambda t: (t[1][1], t[1][0]))


def _rgb(image):
    """A PIL image in RGB, from a path or an image."""
    from PIL import Image

    return image.convert("RGB") if hasattr(image, "convert") else Image.open(image).convert("RGB")


def cord_rows(doc):
    """CORD's reference lines as printed rows: the valid_line segments whose boxes share more than half the height of the
    shorter one are one row, so a row's columns come out as one line. Returns [(text, (x0, y0, x1, y1))] top to bottom.
    CORD's segments split a printed row into groups (the count, the name, the price), where OCR often reads the row
    whole or splits it differently; pairing rows, not segments, keeps one OCR box from counting in two lines."""
    rows = []  # each row: [[(x0, text) ...], box]
    for text, box in cord_lines(doc):
        if rows:
            parts, row_box = rows[-1]
            shared = min(box[3], row_box[3]) - max(box[1], row_box[1])
            if shared > 0.5 * min(box[3] - box[1], row_box[3] - row_box[1]):
                parts.append((box[0], text))
                rows[-1][1] = (min(row_box[0], box[0]), min(row_box[1], box[1]),
                               max(row_box[2], box[2]), max(row_box[3], box[3]))
                continue
        rows.append([[(box[0], text)], box])
    return [("".join(text for _, text in sorted(parts)), box) for parts, box in rows]


def scaled(image, longest):
    """The page image scaled so its longer side is `longest` pixels, aspect kept, LANCZOS, RGB. Scaling is the only
    change; the sweep reads the same photo at each size."""
    from PIL import Image

    im = _rgb(image)
    scale = longest / max(im.size)
    size = (max(1, round(im.size[0] * scale)), max(1, round(im.size[1] * scale)))
    return im.resize(size, Image.Resampling.LANCZOS)


def turned(image, quarter_turns):
    """The image turned clockwise by a multiple of 90 degrees (exact, no resampling)."""
    from PIL import Image

    turn = {0: None, 1: Image.Transpose.ROTATE_270, 2: Image.Transpose.ROTATE_180, 3: Image.Transpose.ROTATE_90}
    im = _rgb(image)
    return im if turn[quarter_turns % 4] is None else im.transpose(turn[quarter_turns % 4])


def tessdata_missing():
    """What the Tesseract route needs and this runtime lacks: the tesserocr import, and the two tessdata files shipped in
    examples/data/tessdata. An empty list means the route can run."""
    try:
        import tesserocr  # noqa: F401
    except ImportError as err:
        return [f"tesserocr ({err.name})"]
    return [name for name in TESSDATA_FILES if not os.path.isfile(os.path.join(TESSDATA, name))]


def tesseract_boxes(image, lang="ind+eng"):
    """Tesseract with PSM 6, one uniform block of text, one recognition pass, its words as boxes, the same shape as
    ocr_text_boxes: [(text, score, x0, y0, x1, y1)]. The score is the word's confidence on Tesseract's 0 to 100 scale,
    over 100. Words are read from the page's result iterator: recognising each word's box alone gives garbage."""
    import tesserocr

    out = []
    with tesserocr.PyTessBaseAPI(path=TESSDATA, lang=lang, psm=tesserocr.PSM.SINGLE_BLOCK) as api:
        api.SetImage(_rgb(image))
        api.Recognize()
        it = api.GetIterator()
        level = tesserocr.RIL.WORD
        while True:
            try:
                text = (it.GetUTF8Text(level) or "").strip()
            except RuntimeError:  # Tesseract raises when the level has no text left, as on a blank or tiny read
                text = ""
            if text:
                x0, y0, x1, y1 = it.BoundingBox(level)
                out.append((text, it.Confidence(level) / 100, x0, y0, x1, y1))
            if not it.Next(level):
                break
    return sorted(out, key=lambda t: (t[3], t[2]))


def boxed(lines):
    """OCR boxes as (text, box), dropping the scores: the form metrics.line_matched_cer takes."""
    return [(text, (x0, y0, x1, y1)) for text, _, x0, y0, x1, y1 in lines]


def tesseract_cer(docs):
    """Tesseract's CER over the receipts, pooled, with the same pairing as RapidOCR's: line-matched against cord_rows,
    and whole-page in reading order. Returns (line_matched, whole_page), or None with the reason printed when the
    runtime lacks tesserocr or its tessdata."""
    from lib import metrics

    missing = tessdata_missing()
    if missing:
        print("Tesseract not run; missing:", "; ".join(missing))
        return None
    ref_chars = edits = page_chars = page_edits = 0
    for doc in docs:
        ref = cord_rows(doc)
        hyp = tesseract_boxes(doc["image_path"])
        result = metrics.line_matched_cer(ref, boxed(hyp))
        ref_chars += result["ref_chars"]
        edits += result["edits"]
        page_ref = metrics.without_spaces("".join(text for text, _ in ref))
        page_order = sorted(hyp, key=lambda t: ((t[3] + t[5]) / 2, t[2]))
        page_edits += metrics.edit_distance(page_ref, metrics.without_spaces("".join(t[0] for t in page_order)))
        page_chars += len(page_ref)
    return edits / ref_chars, page_edits / page_chars


# Chapter 5 fix: reading order for whole-page strings. The engine returns boxes with no order; these impose the row order
# that the chapter 1 join uses, with the same rule as ocr_lines: a box starts a new row when its top falls more than half
# a line height below the top of the row's first box.

def box_rows(boxes):
    """ocr_text_boxes' boxes grouped into printed rows: [[box, ...], ...] top to bottom, each row left to right."""
    rows, current, row_top, row_h = [], [], None, 0.0
    for box in sorted(boxes, key=lambda t: (t[3], t[2])):
        if current and box[3] - row_top > row_h / 2:
            rows.append(current)
            current = []
        if not current:
            row_top, row_h = box[3], box[5] - box[3]
        current.append(box)
    if current:
        rows.append(current)
    return [sorted(row, key=lambda t: t[2]) for row in rows]


def reading_order(boxes):
    """The boxes in reading order: row by row from the top, left to right within each row (box_rows)."""
    return [box for row in box_rows(boxes) for box in row]

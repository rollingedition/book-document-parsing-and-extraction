"""Reads 10 dev receipts, the scans of this sweep, at four sizes: longest side 320, 480 and 640 pixels, and each receipt's
own size. Both engines read each size, and each is paired with CORD's printed rows as cer-two-engines pairs it. The point
rests on the line-matched CER at each size, and on the reference lines that get no OCR box. The sizes are a fixed LANCZOS
resize, the only change to the image."""
from lib import cases, ocr, metrics  # first: lib fixes the threads and seeds before the OCR engines load
from lib.figures import ACCENT, INK, MUTED, new_figure, save

SIZES = (320, 480, 640, None)  # longest side in pixels; None keeps each receipt's own size
LABELS = ("320 px", "480 px", "640 px", "own size")
ENGINES = {"RapidOCR": ocr.ocr_text_boxes, "Tesseract": ocr.tesseract_boxes}
docs = cases.load_receipts("dev")[:10]  # the 10 scans: dev receipts 0 to 9
print("scans in the sweep:", len(docs))

cers = {name: [] for name in ENGINES}
for name, read in ENGINES.items():
    for longest, label in zip(SIZES, LABELS):
        totals = {"ref_chars": 0, "edits": 0, "unpaired": 0}
        for doc in docs:
            orig_w, orig_h = doc["image"]["size"]
            image = ocr.scaled(doc["image_path"], longest or max(orig_w, orig_h))
            factor = image.size[0] / orig_w  # the reference boxes are in the original file's pixels
            ref = [(text, tuple(v * factor for v in box)) for text, box in ocr.cord_rows(doc)]
            result = metrics.line_matched_cer(ref, ocr.boxed(read(image)))
            for key in totals:
                totals[key] += result[key]
        cers[name].append(totals["edits"] / totals["ref_chars"])
        print(f"{name}, {label}, line-matched CER:", f"{cers[name][-1]:.1%}")
        print(f"{name}, {label}, reference lines with no OCR box:", totals["unpaired"])
    print(f"{name}, reference characters (the same at every size):", totals["ref_chars"])

fig, ax = new_figure()
for (name, values), color in zip(cers.items(), (ACCENT, INK)):
    ax.plot(range(len(SIZES)), values, marker="o", color=color, label=name)
ax.set_xticks(range(len(SIZES)), LABELS)
ax.set_xlabel("image size read")
ax.set_ylabel("line-matched CER")
ax.set_ylim(0, max(max(v) for v in cers.values()) * 1.2)
ax.axhline(0, color=MUTED, linewidth=0.8)
ax.legend()
save(fig, "cer-by-resolution")

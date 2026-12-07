"""Prompt text tokens and completion tokens per receipt page, for the vision model and for the 4B model on RapidOCR's
text, over the 40 dev receipts both recordings hold. The prompt counts are text tokens only: the recordings store no
count of the image's own tokens, so the vision prompt's count leaves the image out. No timing pass is recorded, so this
example prints tokens and no seconds; the recorded seconds came from a loaded machine and are not used."""
import statistics

from lib import recorded  # first: lib fixes the threads and seeds before any model library loads

vision = recorded.replies("vlm-2b")
ocr = recorded.replies("text-4b-constrained")
shared = sorted(set(vision) & set(ocr))
print("receipts both recordings hold:", len(shared))

for name, rows in (("vision", vision), ("OCR route", ocr)):
    for key, label in (("prompt_tokens", "prompt text tokens"), ("completion_tokens", "completion tokens")):
        values = [rows[d][key] for d in shared]
        print(f"{name}, {label}, mean: {statistics.mean(values):.1f}")
        print(f"{name}, {label}, lowest: {min(values)}")
        print(f"{name}, {label}, highest: {max(values)}")

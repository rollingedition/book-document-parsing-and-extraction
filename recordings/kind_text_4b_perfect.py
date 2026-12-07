"""Recording kind `text-4b-perfect`: the 4B free reply (the book's free prompt, unchanged) on the ground-truth text of
each receipt instead of OCR: the CORD word annotations (`valid_line`), grouped into lines by `row_id`, read top to
bottom and left to right (plan section 6, "perfect reading"). Receipts only: the plan defines no perfect reading for
invoices. Items are the 40 dev receipts (plan section 6's table; the first 20 were recorded first and are skipped).

LOGPROBS is False (plan section 6, item 16).
"""
import sys

from common import BOOK, input_key, prompt
import kind_text_4b

NAME = "text-4b-perfect"
PROMPT_NAMES = {"receipt": "receipt-free"}
MAX_TOKENS = kind_text_4b.MAX_TOKENS
# Same model and same free prompt as text-4b-free, so the same MODEL_ID; the input text differs, so the key does too.
MODEL_ID = kind_text_4b.MODEL_ID
LOGPROBS = False


def cord_text(doc):
    """One line per CORD row_id: words sorted by x, lines by their top edge, duplicate word annotations dropped."""
    rows, seen = {}, set()
    for group in doc["valid_line"]:
        for word in group["words"]:
            quad = word["quad"]
            ident = (word["row_id"], quad["x1"], quad["y1"], word["text"])
            if ident in seen:
                continue
            seen.add(ident)
            rows.setdefault(word["row_id"], []).append(word)
    lines = []
    for words in rows.values():
        words.sort(key=lambda w: w["quad"]["x1"])
        top = min(w["quad"]["y1"] for w in words)
        lines.append((top, " ".join(w["text"] for w in words)))
    return "\n".join(text for _, text in sorted(lines))


def items():
    sys.path.insert(0, str(BOOK / "examples"))
    from lib import cases  # noqa: E402

    for doc in cases.load_receipts("dev"):
        yield {"kind": "receipt", "doc_id": doc["id"], "route": "cord-words", "text": cord_text(doc)}


def key(item):
    """The queue's resume key: the free prompt's input key on this item's text (the text differs, so the key does)."""
    _, sha = prompt(PROMPT_NAMES[item["kind"]])
    return input_key(item["text"], sha, "free", extra=MODEL_ID["text-4b"])


def load_model(logprobs=LOGPROBS):
    return kind_text_4b.load_model(logprobs)


def run_item(state, item):
    text, sha = prompt(PROMPT_NAMES[item["kind"]])
    return kind_text_4b.reply(state, item, text, sha, logprobs=LOGPROBS)


def manifest():
    m = kind_text_4b.manifest()
    _, receipt_sha = prompt("receipt-free")
    m["prompt_sha256_all"] = f"receipt:{receipt_sha}"
    m["prompt_sha256"] = {"receipt": receipt_sha}
    m["reading"] = "CORD word annotations (valid_line), not OCR"
    m["logprobs"] = LOGPROBS
    return m

"""Recording kind `text-4b-constrained-heldout-lp`: chapter 9's held-out run on the 40 held-out receipts, the 4B model
under the receipt grammar with token logprobs (top 3). Plan item 21: this is the one held-out kind with logprobs,
because chapter 9's held-out run feeds chapter 8's review queue.

Route: RapidOCR on the receipt image, the chapter-1 route dev uses for receipts. The plan does not name the held-out
routes (the router's choice and the best single route, plan section 6), so this kind covers receipts only.
Logprobs need `logits_all=True` (plan item 24): about 35 s a reply on the 4B model and more for a long reply.
"""
import sys

from common import BOOK
import kind_text_4b_constrained as base

NAME = "text-4b-constrained-heldout-lp"
PROMPT_NAMES = base.PROMPT_NAMES
MAX_TOKENS = base.MAX_TOKENS
LOGPROBS = True
MODEL_ID = base.MODEL_ID
key = base.key


def items():
    sys.path.insert(0, str(BOOK / "examples"))
    from lib import cases, ocr  # noqa: E402

    for doc in cases.load_receipts("held"):
        yield {"kind": "receipt", "doc_id": doc["id"], "route": "rapidocr",
               "text": ocr.receipt_text(doc["image_path"])}


def load_model(logprobs=LOGPROBS):
    return base.load_model(logprobs)


def run_item(state, item):
    text, sha = base.prompt(PROMPT_NAMES[item["kind"]])
    return base.reply(state, item, text, sha, logprobs=LOGPROBS)


def manifest():
    return dict(base.manifest(), logprobs=LOGPROBS, split="held-out",
                items="40 held-out receipts, RapidOCR text, with token logprobs (top 3)")

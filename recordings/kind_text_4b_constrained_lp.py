"""Recording kind `text-4b-constrained-lp`: the same call as `text-4b-constrained`, with token logprobs (top 3) for
chapter 8's field confidence (plan item 24). Logprobs need `logits_all=True`, which costs minutes per long invoice in
llama-cpp-python, so this kind covers a subset: the 40 dev receipts and the first 5 born-digital dev invoices, in the
order chapter 1's items use (receipts 0-19, then the invoices, then receipts 20-39)."""
import sys

import kind_text_4b
import kind_text_4b_constrained as base

NAME = "text-4b-constrained-lp"
PROMPT_NAMES = base.PROMPT_NAMES
MAX_TOKENS = base.MAX_TOKENS
LOGPROBS = True
MODEL_ID = base.MODEL_ID
key = base.key
manifest_base = base.manifest


def items():
    sys.path.insert(0, str(kind_text_4b.BOOK / "examples"))
    from lib import cases, ocr, pdfs  # noqa: E402  (the same functions the examples call)

    receipts = cases.load_receipts("dev")
    invoices = [d for d in cases.load_invoices("dev") if d["class"] == "born-digital"][:5]

    def receipt_item(doc):
        return {"kind": "receipt", "doc_id": doc["id"], "route": "rapidocr", "text": ocr.receipt_text(doc["image_path"])}

    for doc in receipts[:20]:
        yield receipt_item(doc)
    for doc in invoices:
        yield {"kind": "invoice", "doc_id": doc["id"], "route": "pypdf", "text": pdfs.invoice_text(doc)}
    for doc in receipts[20:40]:
        yield receipt_item(doc)


def load_model(logprobs=LOGPROBS):
    return kind_text_4b.load_model(logprobs)


def run_item(state, item):
    text, sha = base.prompt(PROMPT_NAMES[item["kind"]])
    return base.reply(state, item, text, sha, logprobs=True)


def manifest():
    return dict(manifest_base(), logprobs=True, items="40 dev receipts and the first 5 born-digital dev invoices")

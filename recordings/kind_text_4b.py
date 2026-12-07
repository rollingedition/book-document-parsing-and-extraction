"""Recording kind `text-4b-free`: the Qwen3-4B-Instruct-2507 Q4_K_M free reply, the book's one free prompt.

Chapter 1's route: pypdf's text layer for born-digital invoices, RapidOCR for receipts and scanned or photographed
invoices. `items()` yields all 100 dev documents: the first 30 come first, in the order they were first recorded
(20 receipts, then the first 5 born-digital and first 5 scanned invoices), so the queue skips those rows; the rest
follow in sorted order. Thinking is off: this instruct model has no thinking block, and the prompt has none.

LOGPROBS is False (plan section 6, item 16): the model loads without `logits_all` and the reply asks for no logprobs.
The first 30 rows were recorded with logprobs; their text is the reference for the equality check.
"""
import sys
import time

from common import BOOK, MODELS, MODEL_ID, sha256_bytes, RUNTIME, SAMPLING, input_key, machine, llama_build, package_versions, prompt

NAME = "text-4b-free"
PROMPT_NAMES = {"receipt": "receipt-free", "invoice": "invoice-free"}
MAX_TOKENS = 1024
LOGPROBS = False


def items():
    sys.path.insert(0, str(BOOK / "examples"))
    from lib import cases, ocr, pdfs  # noqa: E402  (the same functions the examples call)

    receipts = cases.load_receipts("dev")
    invoices = cases.load_invoices("dev")
    first_invoices = [d for d in invoices if d["class"] == "born-digital"][:5] + \
                     [d for d in invoices if d["class"] == "scanned"][:5]
    first_ids = {d["id"] for d in first_invoices}

    def invoice_item(doc):
        route = "pypdf" if doc["class"] == "born-digital" else "rapidocr"
        return {"kind": "invoice", "doc_id": doc["id"], "route": route, "text": pdfs.invoice_text(doc)}

    def receipt_item(doc):
        return {"kind": "receipt", "doc_id": doc["id"], "route": "rapidocr", "text": ocr.receipt_text(doc["image_path"])}

    for doc in receipts[:20]:
        yield receipt_item(doc)
    for doc in first_invoices:
        yield invoice_item(doc)
    for doc in receipts[20:]:
        yield receipt_item(doc)
    for doc in invoices:
        if doc["id"] not in first_ids:
            yield invoice_item(doc)


def key(item):
    """The queue's resume key: what `reply` computes, with the free schema (`run_queue._key` uses this when present)."""
    _, sha = prompt(PROMPT_NAMES[item["kind"]])
    return input_key(item["text"], sha, "free", extra=MODEL_ID["text-4b"])


def load_model(logprobs=LOGPROBS):
    from llama_cpp import Llama

    return Llama(model_path=str(MODELS["text-4b"]), n_ctx=SAMPLING["n_ctx"], n_threads=SAMPLING["n_threads"],
                 n_batch=SAMPLING["n_batch"], seed=SAMPLING["seed"], logits_all=logprobs, verbose=False)


def reply(llm, item, prompt_text, prompt_sha, logprobs=LOGPROBS):
    body = prompt_text.replace("{document}", item["text"])
    key_ = input_key(item["text"], prompt_sha, "free", extra=MODEL_ID["text-4b"])
    extra = {"logprobs": True, "top_logprobs": 3} if logprobs else {}
    t0 = time.perf_counter()
    out = llm.create_chat_completion(messages=[{"role": "user", "content": body}], temperature=0,
                                     seed=SAMPLING["seed"], max_tokens=MAX_TOKENS, **extra)
    seconds = round(time.perf_counter() - t0, 2)
    choice = out["choices"][0]
    content = choice["message"]["content"]
    return {"doc_id": item["doc_id"], "route": item["route"], "input_sha256": key_,
            "text_sha256": sha256_bytes(item["text"].encode("utf-8")), "reply": content,
            "finish_reason": choice.get("finish_reason"), "prompt_tokens": out["usage"]["prompt_tokens"],
            "completion_tokens": out["usage"]["completion_tokens"], "seconds": seconds,
            "logprobs": (choice.get("logprobs") or {}).get("content", []), "prompt_sha256": prompt_sha,
            "logprobs_requested": logprobs}


def run_item(state, item):
    name = PROMPT_NAMES[item["kind"]]
    text, sha = prompt(name)
    return reply(state, item, text, sha)


def manifest():
    _, receipt_sha = prompt("receipt-free")
    _, invoice_sha = prompt("invoice-free")
    return {"model_id": MODEL_ID["text-4b"], "model_version": "a06e946b", "runtime": RUNTIME,
            "quantisation": "Q4_K_M", "prompt_sha256_all": f"receipt:{receipt_sha} invoice:{invoice_sha}",
            "sampling": SAMPLING, "prompt_sha256": {"receipt": receipt_sha, "invoice": invoice_sha},
            "max_tokens": MAX_TOKENS, "logprobs": LOGPROBS, "machine": machine(), "llama_build": llama_build(),
            "packages": package_versions()}

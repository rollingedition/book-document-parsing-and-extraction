"""Recording kind `text-4b-constrained-heldout`: chapter 9's held-out run on the 60 held-out invoices, the 4B model
under the invoice grammar, without logprobs (plan item 21: the other held-out kinds record without them).

Route: the chapter-1 route dev uses for invoices (pypdf's text layer on born-digital; RapidOCR on scanned and photographed
invoices). The plan asks for the router's choice per document and the best single route on held-out (section 6), and
does not name them; the router is chosen on dev, so this kind records the chapter-1 route only, and the other held-out
routes (the Docling route, the vision model) wait for dev's choice. `chapter1_item` is shared with the drift kind.
"""
import sys

from common import BOOK
import kind_text_4b_constrained as base

NAME = "text-4b-constrained-heldout"
PROMPT_NAMES = base.PROMPT_NAMES
MAX_TOKENS = base.MAX_TOKENS
LOGPROBS = False
MODEL_ID = base.MODEL_ID
key = base.key


def chapter1_item(doc):
    """The chapter-1 route for one invoice: the text layer when born-digital, RapidOCR otherwise (kind_text_4b)."""
    from lib import pdfs  # noqa: E402

    route = "pypdf" if doc["class"] == "born-digital" else "rapidocr"
    return {"kind": "invoice", "doc_id": doc["id"], "route": route, "text": pdfs.invoice_text(doc)}


def items():
    sys.path.insert(0, str(BOOK / "examples"))
    from lib import cases  # noqa: E402

    for doc in cases.load_invoices("held"):
        yield chapter1_item(doc)


def load_model(logprobs=LOGPROBS):
    return base.load_model(logprobs)


def run_item(state, item):
    text, sha = base.prompt(PROMPT_NAMES[item["kind"]])
    return base.reply(state, item, text, sha, logprobs=LOGPROBS)


def manifest():
    return dict(base.manifest(), logprobs=LOGPROBS, split="held-out",
                items="60 held-out invoices, chapter-1 route (pypdf on born-digital, RapidOCR otherwise)")

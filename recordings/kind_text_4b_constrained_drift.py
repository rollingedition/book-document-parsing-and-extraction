"""Recording kind `text-4b-constrained-drift`: the drift set, 20 invoices from an existing supplier in a layout no dev
or held-out invoice uses (plan section 3 and chapter 12's `new-layout-drift`). The 4B model under the invoice grammar,
chapter-1 route, no logprobs (plan section 6: "Drift set, 4B constrained, 20 invoices").

WAITS ON: the drift set's files, examples/data/invoices/inv-drift-NNNN.json and .pdf, which are not on disk yet (the
generator writes them). `cases.load_invoices("drift")` reads them by the same glob as dev and held-out. Until they
exist, items() yields nothing and the queue reports "nothing to record".
"""
import sys

from common import BOOK
import kind_text_4b_constrained as base
from kind_text_4b_constrained_heldout import chapter1_item

NAME = "text-4b-constrained-drift"
PROMPT_NAMES = base.PROMPT_NAMES
MAX_TOKENS = base.MAX_TOKENS
LOGPROBS = False
MODEL_ID = base.MODEL_ID
key = base.key


def items():
    sys.path.insert(0, str(BOOK / "examples"))
    from lib import cases  # noqa: E402

    docs = cases.load_invoices("drift")
    if not docs:
        print(f"{NAME}: no inv-drift-*.json in examples/data/invoices; nothing to record yet", file=sys.stderr)
    for doc in docs:
        yield chapter1_item(doc)


def load_model(logprobs=LOGPROBS):
    return base.load_model(logprobs)


def run_item(state, item):
    text, sha = base.prompt(PROMPT_NAMES[item["kind"]])
    return base.reply(state, item, text, sha, logprobs=LOGPROBS)


def manifest():
    return dict(base.manifest(), logprobs=LOGPROBS, split="drift",
                items="20 drift invoices, chapter-1 route (pypdf on born-digital, RapidOCR otherwise)")

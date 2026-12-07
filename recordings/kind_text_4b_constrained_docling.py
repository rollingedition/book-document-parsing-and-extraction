"""Recording kind `text-4b-constrained-docling`: chapter 9's Docling route. Docling's Markdown of each dev invoice goes
to the 4B model under the invoice grammar (chapter 3), with the invoice free prompt unchanged.

The Markdown is read from the recorded conversions in examples/data/recorded/docling-scans and docling-invoices (group
A, Docling 2.155.0, `export_to_markdown()`); nothing is converted here, and no Docling runs live (plan section 7).
Items: the dev invoices in ID order, each with a recorded conversion in either folder. Invoices without one are skipped
and named on stderr: docling-scans holds the 20 scanned invoices, docling-invoices the 20 born-digital and 20
photographed ones (`group_a_docling.py invoices`); until that run is recorded, the missing ones are skipped and named.
LOGPROBS is False (plan item 24).
"""
import gzip
import json
import sys

from common import BOOK
import kind_text_4b_constrained as base

NAME = "text-4b-constrained-docling"
PROMPT_NAMES = base.PROMPT_NAMES
MAX_TOKENS = base.MAX_TOKENS
LOGPROBS = False
MODEL_ID = base.MODEL_ID
ROUTE = "docling"
from recorded import RECORDED  # read only: this kind writes through Recording in run_queue
CONVERSIONS = [RECORDED / "docling-scans", RECORDED / "docling-invoices"]
key = base.key


def items():
    sys.path.insert(0, str(BOOK / "examples"))
    from lib import cases  # noqa: E402

    missing = []
    for doc in cases.load_invoices("dev"):
        path = next((d / f"{doc['id']}.json.gz" for d in CONVERSIONS if (d / f"{doc['id']}.json.gz").exists()), None)
        if path is None:
            missing.append(doc["id"])
            continue
        row = json.loads(gzip.open(path, "rt", encoding="utf-8").read())
        yield {"kind": "invoice", "doc_id": doc["id"], "route": ROUTE, "text": row["markdown"]}
    if missing:
        print(f"{NAME}: {len(missing)} dev invoice(s) without a recorded Docling conversion, skipped: "
              f"{' '.join(missing)}", file=sys.stderr)


def load_model(logprobs=LOGPROBS):
    return base.load_model(logprobs)


def run_item(state, item):
    text, sha = base.prompt(PROMPT_NAMES[item["kind"]])
    return base.reply(state, item, text, sha, logprobs=LOGPROBS)


def manifest():
    return dict(base.manifest(), route=ROUTE, logprobs=LOGPROBS,
                items="dev invoices with a recorded Docling conversion (docling-scans, docling-invoices): Markdown text",
                conversions="examples/data/recorded/docling-scans and docling-invoices (Docling 2.155.0, table structure on)")

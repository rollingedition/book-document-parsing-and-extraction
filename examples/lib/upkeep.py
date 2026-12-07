"""Shared helpers for chapter 12's upkeep examples: the invoice sets and their recorded replies, the previous Docling pin's
recorded sample, and the redaction check. The examples print; these functions load, score and assert."""
import gzip
import json
import re

from lib import cases, checks, layout, metrics, recorded

ROUTE = "pypdf"  # the born-digital route: the text layer, read by pypdf


def load_sets():
    """The born-digital dev invoices and the drift invoices, after checking that no dev or held-out invoice uses the drift
    layout and that the drift set has its 20 documents."""
    dev = cases.load_invoices("dev", "born-digital")
    drift = cases.load_invoices("drift")
    assert all(d["layout"] != "drift" for d in cases.load_invoices("dev")), "a dev invoice uses the drift layout"
    assert all(d["layout"] != "drift" for d in cases.load_invoices("held")), "a held-out invoice uses the drift layout"
    assert len(drift) == 20 and all(d["split"] == "drift" for d in drift)
    return dev, drift


def read_set(recording, docs):
    """Each document's scored reply and its failed checks, as (doc, valid, checks failed, accuracy, status). The checks run
    on valid replies only: an invalid reply has no values to check, so it is wrong on every field and counted apart."""
    replies = recorded.replies(recording)
    out = []
    for doc in docs:
        row = replies[doc["id"]]
        assert row["route"] == ROUTE, "a reply is not on the pypdf route"
        valid, status = metrics.score_fields(doc, row["reply"], cases.truth_fields(doc))
        failed = []
        if valid:
            reply = metrics.model_for(doc).model_validate_json(row["reply"])
            for rule, ok in checks.arithmetic(checks.reply_values(reply)).items():
                if ok is False:
                    failed.append(f"sum rule {rule}")
            for field, (found, _, _) in checks.ground_values(doc, reply).items():
                if not found:
                    failed.append(f"not on page: {field}")
        accuracy = sum(s == "right" for s in status.values()) / len(status)
        out.append((doc, valid, failed, accuracy, status))
    return out


def load_sample(page_budget):
    """The live sample of documents and pages for a page budget, and the previous pin's manifest, after checking that both
    hold the same documents in the same order."""
    docs, pages, _ = layout.sample(page_budget)
    previous = recorded.manifest("docling-previous")
    recorded_ids = [name.removesuffix(".json.gz") for name in previous["outputs"]]
    assert [d["id"] for d in docs] == recorded_ids, "the sample is not the recorded sample"
    return docs, pages, previous


def load_previous(doc_id):
    """One document's output as the previous pin wrote it: its clean export and its Markdown."""
    return json.load(gzip.open(recorded.RECORDED / "docling-previous" / f"{doc_id}.json.gz"))


def load_current(doc_id):
    """One document's output as the current pin recorded it: its clean export and its Markdown."""
    return json.load(gzip.open(layout.RECORDED / f"{doc_id}.json.gz", "rt", encoding="utf-8"))


def differing_keys(a, b):
    """The keys of two clean exports whose values differ. Each key is one part of the DoclingDocument: its texts,
    its tables, its pages or its body, which holds the reading order."""
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


def alter(text):
    """The text with its first character changed: the one-character plant the sensitivity check counts."""
    return ("x" if text[:1] != "x" else "y") + text[1:]


def supplier_with_contacts():
    """A generated dev invoice whose supplier has both an email and a bank account, and its fields."""
    doc = next(d for d in cases.load_invoices("dev") if d["fields"]["supplier.email"] and d["fields"]["supplier.bank_account"])
    return doc, doc["fields"]


def no_account_digits(line, account):
    """Asserts that no run of four or more digits from the bank account reached the log line."""
    for run in re.findall(r"\d{4,}", account):
        assert run not in line, "four or more digits of the account reached the log"

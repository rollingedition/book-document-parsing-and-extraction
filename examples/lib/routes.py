"""Route definitions and the router.

Introduced in chapter 9. Empty until that chapter's examples are written; the writers fill it in.
"""
from lib import cases, metrics, recorded


# Chapter 9: the routes, their scores and the router. Scores follow chapter 2: a reply is valid or not, and a document's
# accuracy is the share of its schema's fields that are right, with an invalid reply wrong on every field.

CLASSES = ("receipt", "born-digital", "scan")  # a photographed invoice is a scan: both are page images, with no text layer

# route: (the recording that holds its replies, the classes it covers). The 4B and 0.6B chapter-1 routes read every
# dev document (RapidOCR on receipts and scans, pypdf on born-digital invoices); Docling reads the 60 dev invoices;
# the vision model reads the 40 dev receipts.
ROUTES = {
    "chapter-1-4b": ("text-4b-constrained", CLASSES),
    "chapter-1-06b": ("text-06b-constrained", CLASSES),
    "docling-4b": ("text-4b-constrained-docling", ("born-digital", "scan")),
    "vlm-2b": ("vlm-2b", ("receipt",)),
}

# held out: the recording of each route's replies per class, for the routes recorded on held-out. The 4B chapter-1 route
# has receipts with logprobs and invoices without. The vision model has the 40 held-out receipts (no logprobs), on the
# same route as dev.
HELDOUT = {
    "chapter-1-4b": {
        "receipt": "text-4b-constrained-heldout-lp",
        "born-digital": "text-4b-constrained-heldout",
        "scan": "text-4b-constrained-heldout",
    },
    "vlm-2b": {
        "receipt": "vlm-2b-heldout",
    },
}

_replies = {}


def replies(name):
    """A recording's replies by document ID, read once per recording."""
    if name not in _replies:
        _replies[name] = recorded.replies(name)
    return _replies[name]


def doc_class(doc):
    """The class a router can tell apart: a receipt, a born-digital invoice (it has a text layer), or a scan."""
    if doc["id"].startswith("rcp-"):
        return "receipt"
    return "born-digital" if doc["class"] == "born-digital" else "scan"


def dev_docs():
    """The 100 dev documents: 40 receipts, then 60 invoices."""
    return cases.load_receipts("dev") + cases.load_invoices("dev")


def held_docs():
    """The 100 held-out documents: 40 receipts, then 60 invoices."""
    return cases.load_receipts("held") + cases.load_invoices("held")


def recording_for(route, cls, split="dev"):
    """The recording a route reads a class from on a split, or None when the route does not cover that class there."""
    if split == "held":
        return HELDOUT.get(route, {}).get(cls)
    name, classes = ROUTES[route]
    return name if cls in classes else None


def scores(route, docs, split="dev"):
    """Each covered document's score under a route: {doc_id: dict}, with valid, accuracy (the share of fields right),
    status (per field, as metrics.score_fields gives it), cut_off (the reply stopped at the token limit) and row. A
    document the route does not cover, or whose reply the recording does not hold, is left out."""
    from lib import cases, metrics

    out = {}
    for doc in docs:
        name = recording_for(route, doc_class(doc), split)
        if name is None:
            continue
        row = replies(name).get(doc["id"])
        if row is None:
            continue
        valid, status = metrics.score_fields(doc, row["reply"], cases.truth_fields(doc))
        out[doc["id"]] = {
            "valid": valid,
            "accuracy": sum(s == "right" for s in status.values()) / len(status),
            "status": status,
            "cut_off": row.get("finish_reason") == "length",
            "row": row,
        }
    return out


def mean_accuracy(scored):
    """The mean document accuracy over a route's scored documents, as a float (0.0 when there are none)."""
    values = [s["accuracy"] for s in scored.values()]
    return sum(values) / len(values) if values else 0.0


def best_by_class(dev_scores_by_route, docs):
    """The router's rule, chosen on dev: each class's route with the highest mean document accuracy on the class's
    dev documents. A tie goes to the route listed first in ROUTES. Returns {class: route}."""
    choice = {}
    for cls in CLASSES:
        in_class = [d["id"] for d in docs if doc_class(d) == cls]
        best, best_mean = None, -1.0
        for route in ROUTES:
            scored = {k: v for k, v in dev_scores_by_route[route].items() if k in in_class}
            if not scored or len(scored) < len(in_class):
                continue  # a route that does not cover the whole class is not a candidate for that class
            mean = mean_accuracy(scored)
            if mean > best_mean:
                best, best_mean = route, mean
        choice[cls] = best
    return choice

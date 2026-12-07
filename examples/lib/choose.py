"""Chapter 9's shared code: the dev and held-out scores of each route, the router's rule and its held-out run, the review
queue's cut, the timing recording without its after-load rows, and the printed lines the route examples share.

Numbers are exact (fractions, integers) until they are printed. Setup lives here so each example reads as one idea (W-18).
"""
import json
from fractions import Fraction
from statistics import median

from lib import checks, recorded, routes, stats

TIMING = "timing"
# the timing recording names each route's rows by its model and reader; the route examples name a route by its key in routes.ROUTES
TIMING_ROUTE = {
    "chapter-1-4b": "4b-constrained",
    "chapter-1-06b": "06b-constrained",
    "docling-4b": "4b-constrained-docling",
    "vlm-2b": "vlm-receipts",
}
GRID = [0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 3.0]  # surprisal cuts, in nats, as in review-queue
_timing_rows = {}


def fixed(x, places=2):
    """An exact non-negative number, rounded half up to `places` decimal places, as text. Rounding happens only here."""
    x = Fraction(x)
    scale = 10 ** places
    n = (2 * x * scale + 1) // 2  # the integer nearest x * scale, halves up
    return f"{n // scale}.{n % scale:0{places}d}" if places else str(n)


def interval(label, values):
    """Prints the mean of one value per document and its 95% bootstrap interval, low and high, under one label."""
    mean, low, high = stats.bootstrap_interval(values)
    print(f"{label}: {mean:.3f}")
    print(f"{label}, 95% interval low: {low:.3f}")
    print(f"{label}, 95% interval high: {high:.3f}")


def dev_scores():
    """The 100 dev documents, and every route's scores on them: (docs, {route: scored})."""
    docs = routes.dev_docs()
    return docs, {route: routes.scores(route, docs) for route in routes.ROUTES}


def route_lines(route, s):
    """Prints one route's counts on the dev documents it covers, and its document accuracy."""
    print(f"{route}, documents covered: {len(s)}")
    print(f"{route}, valid replies: {sum(x['valid'] for x in s.values())}")
    print(f"{route}, valid share: {sum(x['valid'] for x in s.values()) / len(s):.3f}")
    print(f"{route}, cut-off replies (stopped at 1,024 tokens): {sum(x['cut_off'] for x in s.values())}")
    print(f"{route}, document accuracy: {routes.mean_accuracy(s):.3f}")


def validity(label, s, ref, shared):
    """Prints route s minus reference ref on validity over the shared documents, with its interval."""
    interval(f"{label}, validity difference", [s[d]["valid"] - ref[d]["valid"] for d in shared])


def accuracy(label, s, ref, shared):
    """Prints route s minus reference ref on document accuracy over the shared documents, with its interval."""
    interval(f"{label}, document accuracy difference", [s[d]["accuracy"] - ref[d]["accuracy"] for d in shared])


def both_valid(label, s, ref, shared):
    """Prints the shared documents valid both ways, then the field accuracy difference on them with its interval. An
    invalid reply has no fields to compare, so only the documents valid both ways enter the interval."""
    ids = [d for d in shared if s[d]["valid"] and ref[d]["valid"]]
    print(f"{label}, documents valid both ways: {len(ids)}")
    if ids:
        interval(f"{label}, field accuracy difference on documents valid both ways",
                 [s[d]["accuracy"] - ref[d]["accuracy"] for d in ids])


def best_single(docs, scored):
    """The routes that cover every dev document, and the one of them with the highest document accuracy: (covering, best)."""
    covering = [r for r in routes.ROUTES if len(scored[r]) == len(docs)]
    return covering, max(covering, key=lambda r: routes.mean_accuracy(scored[r]))


def class_lines(docs, scored, best):
    """Per class: its dev count, each other route's accuracy difference from the best single route on the class's documents
    that the route covers, and the best route's own document accuracy there."""
    for cls in routes.CLASSES:
        ids = [d["id"] for d in docs if routes.doc_class(d) == cls]
        print(f"{cls}, dev documents: {len(ids)}")
        for route in routes.ROUTES:
            shared = [d for d in ids if d in scored[route]]
            if route == best or not shared:
                continue  # the route does not read this class, or it is the reference itself
            print(f"{cls}, {route}, documents: {len(shared)}")
            interval(f"{cls}, {route} minus {best}, document accuracy difference",
                     [scored[route][d]["accuracy"] - scored[best][d]["accuracy"] for d in shared])
        print(f"{cls}, {best}, document accuracy: {routes.mean_accuracy({d: scored[best][d] for d in ids}):.3f}")


def class_accuracy(route, cls, docs, scored):
    """A route's mean document accuracy on the dev documents of one class."""
    return routes.mean_accuracy({d["id"]: scored[route][d["id"]] for d in docs if routes.doc_class(d) == cls})


def held_router(choice, held):
    """The router on the held-out documents: each class on its dev route, read from that route's held-out recording. A dev
    route with no held-out recording for its class stops the run, because the router would not be the one chosen on dev.
    Prints each class's route and recording; returns ({class: route}, {doc_id: scored})."""
    chosen, scored = {}, {}
    for cls in routes.CLASSES:
        route = choice[cls]
        name = routes.recording_for(route, cls, "held")
        if name is None:
            raise SystemExit(f"no held-out recording for dev route {route}, {cls}; the router cannot run")
        n = sum(routes.doc_class(d) == cls for d in held)
        chosen[cls] = route
        print(f"held-out route, {cls}: {route}")
        print(f"held-out replies, {cls}: recording {name}, documents {n}")
        scored.update(routes.scores(route, [d for d in held if routes.doc_class(d) == cls], "held"))
    return chosen, scored


def print_queue(dev, held, single, has_logprobs):
    """The review queue as held-out-once reports it: the cut chosen on the dev receipts, then the queue on the held-out receipts
    with logprobs, against the single route with no queue, and a random pick of the same number of receipts for comparison.
    The queue's own result, not the router's: the router's receipt route has no logprobs."""
    dev_fields, dev_invalid = checks.queue_fields(recorded.replies("text-4b-constrained-lp"), {d["id"]: d for d in dev})
    cut = checks.choose_cut(dev_fields, dev_invalid, GRID)  # the highest grid cut that catches two in three wrong dev fields
    print(f"dev cut, nats (chosen on dev): {cut}")
    print("dev cut target, wrong fields caught: 2 in 3")
    held_receipts = {d["id"]: d for d in held if routes.doc_class(d) == "receipt"}
    print("QUEUE (4B receipts, text-4b-constrained-heldout-lp, not the router's route)")
    if not has_logprobs:
        print("queue, router receipt route has no logprobs; the queue runs on the 4B receipts only")
    print("queue, receipts with logprobs, queue runs here:", len(held_receipts))
    print("queue, invoices, queue not run (no logprobs):", len(held) - len(held_receipts))
    fields, invalid = checks.queue_fields(recorded.replies("text-4b-constrained-heldout-lp"), held_receipts)
    _, caught, documents = checks.queue_at(fields, invalid, cut)  # documents: the receipts sent, invalid ones whole
    wrong = sum(w for _, _, w, _ in fields)
    sent_ids = {d for d, c, w, rule in fields if checks.surprisal(c) > cut or rule} | set(invalid)
    print("receipts, valid replies:", sum(1 for d in held_receipts if d not in invalid))
    print("receipts, invalid replies sent whole:", len(invalid))
    print("receipts sent to a person:", documents)
    print("valid receipts sent at the cut:", documents - len(invalid))
    print("wrong scalar fields on valid receipts:", wrong)
    print("wrong fields caught by the queue:", caught)
    print("wrong fields missed by the queue:", wrong - caught)
    receipts = sorted(held_receipts)
    wrong_now = [int(single[d]["accuracy"] < 1) for d in receipts]
    wrong_queue = [int(single[d]["accuracy"] < 1 and d not in sent_ids) for d in receipts]
    print("receipts with a wrong field, single route, no queue:", sum(wrong_now))
    print("receipts with a wrong field passing the queue unsent:", sum(wrong_queue))
    # a random pick of the same number of receipts leaves this many wrong ones unsent, in expectation: exact, then rounded
    random_unsent = Fraction(sum(wrong_now) * (len(receipts) - documents), len(receipts))
    print("receipts with a wrong field left unsent by a random pick of the same size (expected): " + fixed(random_unsent, 1))
    mean, low, high = stats.bootstrap_interval([q - n for q, n in zip(wrong_queue, wrong_now)])
    print(f"queue minus no queue, receipts with a wrong field passing: {mean:.3f}")
    print(f"queue minus no queue, 95% interval low: {low:.3f}")
    print(f"queue minus no queue, 95% interval high: {high:.3f}")


def timed(route, cls, docs):
    """The dev documents of one class that the timing pass timed on a route, as (doc, row) pairs in dev order. The
    after-load rows are left out: the first call after a model loads counts the load, not the reading."""
    if not _timing_rows:
        for line in (recorded.RECORDED / TIMING / "replies.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)  # read from the file: recorded.replies keeps one row per document, not one per route
            if not row["after_load"]:
                _timing_rows[(row["route"], row["doc_id"])] = row
    name = TIMING_ROUTE[route]
    return [(d, _timing_rows[(name, d["id"])]) for d in docs
            if routes.doc_class(d) == cls and (name, d["id"]) in _timing_rows]


def _median(pairs, value):
    """The median over (doc, row) pairs of value(doc, row), per page: each value divided by the document's pages, exact."""
    return median([value(d, r) / d.get("pages", 1) for d, r in pairs])


def cost(route, cls, docs):
    """One route's timed documents of one class, with the medians per page, exact: the count, the median seconds, prompt
    tokens and completion tokens, and for the vision route the median image tokens (None on the text routes). Seconds are
    the timing pass's model-call seconds; the image tokens come from the timing manifest's llama.cpp log."""
    pairs = timed(route, cls, docs)
    image = None
    if route == "vlm-2b":
        tokens = recorded.manifest(TIMING)["vlm_image_tokens"]["by_doc"]
        image = _median(pairs, lambda d, r: Fraction(tokens[d["id"]]))
    return {
        "n": len(pairs),
        "seconds": _median(pairs, lambda d, r: Fraction(str(r["seconds"]))),  # the seconds as printed, read exactly
        "prompt": _median(pairs, lambda d, r: Fraction(r["prompt_tokens"])),
        "completion": _median(pairs, lambda d, r: Fraction(r["completion_tokens"])),
        "image": image,
    }

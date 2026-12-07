"""Shared setup for chapter 3's decoding examples: the paired comparison of free and grammar-constrained replies, the
discount check, the cut-off and key-order counts, the 0.6B pairing, Instructor's retry rows, and the failure counts of
free replies. Each function returns the values its example prints. Introduced in chapter 3."""
import json
import re
from collections import Counter

from lib import cases, metrics, recorded, schemas, stats

FORCED = "instructor-tools-forced-truncation"  # the route whose first request is capped at 24 tokens
MONEY = {"subtotal", "tax", "total"}  # the invoice money fields the grammar writes after line_items
THINK_BODY = re.compile(r"<think>(.*?)</think>", re.DOTALL)  # the text inside a think block, empty or not


def read_rows(name):
    """Every row of a recording's replies file, in file order."""
    path = recorded.RECORDED / name / "replies.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def dev_docs():
    """The dev receipts and invoices by document ID: the truth the recorded replies are scored against."""
    return {d["id"]: d for d in cases.load_receipts("dev") + cases.load_invoices("dev")}


def paired(docs, free, constrained):
    """The documents both recordings hold, sorted, with each route's validity there (1 or 0). Both routes read the same
    OCR or text layer on each document, which the assert checks."""
    shared = sorted(set(free) & set(constrained))
    assert all(free[d]["route"] == constrained[d]["route"] for d in shared)
    fv = [metrics.reply_valid(docs[d], free[d]) for d in shared]
    cv = [metrics.reply_valid(docs[d], constrained[d]) for d in shared]
    return shared, fv, cv


def cause_text(doc, row):
    """The route's result on one document: valid, or the cause, with pydantic's message for a broken rule."""
    errs = metrics.schema_errors(doc, row)
    if not errs:
        return "valid"
    cause = metrics.invalid_cause(row, errs)
    return f"{cause} ({errs[0]['msg']})" if cause.startswith("rule broken") else cause


def discordant(docs, free, constrained, shared, pairs):
    """Each document where the two routes differ, as (document, free result, constrained result), in ID order."""
    return [(d, cause_text(docs[d], free[d]), cause_text(docs[d], constrained[d]))
            for d, (f, c) in zip(shared, pairs) if f != c]


def string_type_count(docs, replies, shared):
    """How many of the documents' replies have a string_type error: a value pydantic expected as a string, and did not."""
    return sum(any(e["type"] == "string_type" for e in metrics.schema_errors(docs[d], replies[d])) for d in shared)


def first_discount(docs, free, constrained):
    """The first 4B receipt, in ID order, whose free reply's first error is on discount: (document, the grammar route's
    discount line, the grammar route's first pydantic message or 'valid'). None when no receipt has that error."""
    for d in sorted(free):
        errs = metrics.schema_errors(docs[d], free[d]) if free[d]["finish_reason"] == "stop" else []
        if errs and errs[0]["loc"] == ("discount",):
            match = re.search(r'"discount": (?:"[^"]*"|null)', constrained[d]["reply"])
            grammar = metrics.schema_errors(docs[d], constrained[d])
            return d, (match.group(0) if match else "none"), (grammar[0]["msg"] if grammar else "valid")
    return None


def grammar_rows(docs, free, constrained, shared):
    """The grammar route's counts as constrained-against-free prints them, as (label, value) pairs in print order. The
    two asserts check that the replies that parse are the replies that stopped, and that each keeps the schema's order."""
    stopped = [r for r in constrained.values() if r["finish_reason"] == "stop"]
    parsed_ids = {d for d, r in constrained.items() if schemas.parses(r["reply"])}
    stopped_ids = {d for d, r in constrained.items() if r["finish_reason"] == "stop"}
    assert parsed_ids == stopped_ids
    in_order = sum(schemas.top_level_keys(r["reply"]) == schemas.sorted_properties(metrics.model_for(docs[r["doc_id"]]))
                   for r in stopped)
    assert in_order == len(stopped)
    broken = Counter()
    for r in stopped:
        errs = metrics.schema_errors(docs[r["doc_id"]], r)
        if errs:
            broken[(metrics.invalid_cause(r, errs), metrics.group_of(docs[r["doc_id"]]))] += 1
    cut = [r for r in constrained.values() if r["finish_reason"] == "length"]
    last = [schemas.top_level_keys(r["reply"])[-1] for r in cut]
    return [
        ("valid replies, constrained, on all its documents:",
         sum(metrics.reply_valid(docs[d], r) for d, r in constrained.items())),
        ("constrained replies read as JSON:", sum(schemas.parses(r["reply"]) for r in constrained.values())),
        ("parsing replies are the replies that stopped:", "yes" if parsed_ids == stopped_ids else "no"),
        ("constrained replies that stopped:", len(stopped)),
        ("stopped constrained replies in grammar key order:", in_order),
        ("constrained replies that stopped and broke a rule:",
         sum(not metrics.reply_valid(docs[r["doc_id"]], r) for r in stopped)),
        *[(f"constrained, {cause}, {group}:", n) for (cause, group), n in sorted(broken.items())],
        ("constrained replies cut off at the token limit:", len(cut)),
        ("cut-off constrained replies that are invoices:",
         sum(metrics.group_of(docs[r["doc_id"]]) == "invoices" for r in cut)),
        ("cut-off constrained replies whose last key is line_items:", sum(k == "line_items" for k in last)),
        ("cut-off constrained replies that reach subtotal, tax or total:",
         sum(bool(MONEY & set(schemas.top_level_keys(r["reply"]))) for r in cut)),
    ]


def small_rows(docs):
    """The 0.6B pairing as constrained-against-free prints it: free replies with the think block stripped, against the
    grammar route, as (label, value) pairs in print order."""
    small_free = recorded.replies("text-06b-free")
    small_constrained = recorded.replies("text-06b-constrained")
    small = sorted(set(small_free) & set(small_constrained))
    stripped = {d: {**small_free[d], "reply": schemas.strip_think(small_free[d]["reply"])} for d in small}
    sf = [metrics.reply_valid(docs[d], stripped[d]) for d in small]
    sc = [metrics.reply_valid(docs[d], small_constrained[d]) for d in small]
    mean, low, high = stats.bootstrap_interval([c - f for c, f in zip(sc, sf)])
    return [
        ("0.6B, documents both recordings hold:", len(small)),
        ("0.6B, free replies read as JSON after stripping:", sum(schemas.parses(stripped[d]["reply"]) for d in small)),
        ("0.6B, constrained replies read as JSON:", sum(schemas.parses(small_constrained[d]["reply"]) for d in small)),
        ("0.6B, constrained replies cut off at the token limit:",
         sum(small_constrained[d]["finish_reason"] == "length" for d in small)),
        ("0.6B, valid replies, free after stripping:", sum(sf)),
        ("0.6B, valid replies, constrained:", sum(sc)),
        ("0.6B, paired difference in the valid share, constrained minus free:", f"{mean:.3f}"),
        ("0.6B, 95% interval low:", f"{low:.3f}"),
        ("0.6B, 95% interval high:", f"{high:.3f}"),
        ("0.6B, established difference:", "yes" if low > 0 or high < 0 else "no"),
    ]


def free_failures(docs, name):
    """The failure counts for one free recording, with each reply's think block stripped before it is read: the think
    blocks, the parses, and each failure by its cause and document class, cut off first."""
    rows = read_rows(name)
    stripped = [schemas.strip_think(row["reply"]) for row in rows]
    causes, valid, limit, complete, whole, multi = Counter(), 0, 0, 0, [], 0
    for row, reply in zip(rows, stripped):
        doc = docs[row["doc_id"]]
        copy = {**row, "reply": reply}  # the same row, with the think block stripped
        at_limit = row["finish_reason"] == "length"
        limit += at_limit
        errs = metrics.schema_errors(doc, copy)
        if errs:
            cause = metrics.invalid_cause(copy, errs)
            causes[(cause, metrics.group_of(doc))] += 1
            if cause.startswith("rule broken") and len({e["loc"][0] for e in errs if e["loc"]}) > 1:
                multi += 1  # a rule broken on more than one field; each is still counted under the first
        else:
            valid += 1
            complete += at_limit  # the JSON closed exactly at the limit, so the reply is whole and valid
            if at_limit:
                whole.append(row["doc_id"])
    kinds = Counter()  # the failures by kind, before the field: cut off, not JSON, or a rule broken
    for (cause, _group), n in causes.items():
        kinds[cause.split(" on ")[0]] += n
    return {
        "replies": len(rows),
        "think": sum(s != row["reply"] for s, row in zip(stripped, rows)),
        "think_body": sum(any(b.strip() for b in THINK_BODY.findall(row["reply"])) for row in rows),
        "json_before": sum(schemas.parses(row["reply"]) for row in rows),
        "json_after": sum(schemas.parses(s) for s in stripped),
        "valid": valid,
        "limit": limit,
        "complete": complete,
        "whole": whole,
        "cut_off": kinds["cut off at the token limit"],
        "not_json": kinds["not valid JSON"],
        "rule": kinds["rule broken"],
        "multi": multi,
        "causes": sorted(causes.items()),
    }


def first_broken_reply(docs, name):
    """The first receipt, in ID order, whose reply in this recording breaks a rule on discount first: (document, the
    reply's discount line, pydantic's message). None when no reply does."""
    recording = recorded.replies(name)
    for doc_id in sorted(recording):
        row, doc = recording[doc_id], docs[doc_id]
        errs = metrics.schema_errors(doc, row) if row["finish_reason"] == "stop" else []
        if errs and errs[0]["loc"] == ("discount",):
            line = next(l.strip() for l in row["reply"].splitlines() if l.strip().startswith('"discount"'))
            return doc_id, line, errs[0]["msg"]
    return None


def instructor_rows():
    """The recorded Instructor exchanges, one row per receipt and route, in file order."""
    return read_rows("instructor-http")


def choice(exchange):
    """The first choice of one recorded response."""
    return exchange["response"]["choices"][0]


def arguments(exchange):
    """The tool-call arguments of one recorded response, or an empty string when it made no call."""
    calls = choice(exchange)["message"].get("tool_calls") or []
    return calls[0]["function"]["arguments"] if calls else ""


def retry_message(exchange):
    """The tool message Instructor adds to the request that starts the next attempt."""
    return [m for m in exchange["request"]["messages"] if m["role"] == "tool"][-1]["content"]


def error_types(message):
    """The pydantic error types named in a retry message, in order."""
    return re.findall(r"\[type=(\w+)", message)


def outcome(row, number):
    """What attempt `number` (counted from 1) led to: the error types the next request carries, or the final result."""
    exchanges = row["exchanges"]
    if number < len(exchanges):
        return "error " + ", ".join(error_types(retry_message(exchanges[number])))
    return "validated" if row["error"] is None else f"error {row['error']}"


def forced_row(rows):
    """The row of the forced-truncation retry."""
    return next(row for row in rows if row["route"] == FORCED)


def main_rows(rows):
    """The rows that are not the forced-truncation retry."""
    return [row for row in rows if row["route"] != FORCED]


def grammar_route(docs, rows, ids):
    """On the grammar route's recording, whether it read the same OCR text as the Instructor rows on each receipt, and
    how many of its replies are valid on those receipts."""
    constrained = recorded.replies("text-4b-constrained")
    main = {row["doc_id"]: row for row in main_rows(rows)}
    same = all(constrained[d]["text_sha256"] == main[d]["text_sha256"] for d in ids)
    return same, sum(metrics.reply_valid(docs[d], constrained[d]) for d in ids)


def score_final(docs, row):
    """One final result scored against the truth: (valid, fields right, fields scored)."""
    doc = docs[row["doc_id"]]
    valid, status = metrics.score_fields(doc, json.dumps(row["result"]), cases.truth_fields(doc))
    return valid, sum(s == "right" for s in status.values()), len(status)

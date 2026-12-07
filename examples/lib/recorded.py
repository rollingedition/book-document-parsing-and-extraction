"""Reads recorded replies by document ID and route, and counts input mismatches. Introduced in chapter 1.

A recording's rows are keyed by (doc_id, route) and carry the SHA-256 of the input text the recording used. An example
computes the same input live (the same OCR or text layer). On another CPU, OCR may differ by a character (Risk 2), so
the reader never fails on a hash mismatch: it returns the recorded row and counts the mismatches. Examples print the
count beside their results, with the replies' hash check in their output.
"""
import hashlib
import json
from pathlib import Path

RECORDED = Path(__file__).resolve().parent.parent / "data" / "recorded"
_mismatches = {}


def manifest(name):
    return json.loads((RECORDED / name / "manifest.json").read_text(encoding="utf-8"))


def _rows(name):
    path = RECORDED / name / "replies.jsonl"
    rows = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            rows[(row["doc_id"], row["route"])] = row  # the last row for a key wins
    return rows


_cache = {}


def lookup(name, doc_id, route, input_text=None):
    """The recorded row for (doc_id, route), or None. With input_text, compares its SHA-256 with the recorded one
    and adds a mismatch to the count for this recording; the row is returned either way."""
    if name not in _cache:
        _cache[name] = _rows(name)
    row = _cache[name].get((doc_id, route))
    if row is not None and input_text is not None:
        digest = hashlib.sha256(input_text.encode("utf-8")).hexdigest()
        if row.get("text_sha256") not in (None, digest):
            _mismatches[name] = _mismatches.get(name, 0) + 1
    return row


def mismatch_count(name):
    """How many inputs checked so far differ from the recorded inputs (print this beside the results)."""
    return _mismatches.get(name, 0)


def replies(name):
    """A recording's replies by document ID, read from its file. A document has one reply in each recording."""
    path = RECORDED / name / "replies.jsonl"
    return {row["doc_id"]: row for row in map(json.loads, path.read_text(encoding="utf-8").splitlines())}

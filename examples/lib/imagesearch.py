"""Helpers for chapter 11's image-search examples: the recorded page and query vectors, the difference per query between
two rankings, the groups of queries, the recall ceiling, rounding, and the answers read from the page images and from
the Markdown.

Introduced in chapter 11. The vectors and judgments come from `pages`; the replies come from the recording
data/recorded/answer-from-page.
"""
import json
import re

import numpy

from . import pages, stats

ROUTES = ("vlm-page-image", "4b-page-markdown")
NUMBER = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")  # digits, grouping commas, an optional decimal part
# The "page doesn't hold it" test is a plain phrase match: "not on the page" or "not in this page", any article, any case.
NOT_ON_PAGE = re.compile(r"not (?:on|in) (?:the|this) page", re.IGNORECASE)


def load_image_inputs():
    """The page-image vectors, the query vectors and the sorted judged query IDs, from the pplx-embed-v2-late-0.6b recording."""
    return pages.vectors("pplx-pages", "images"), pages.vectors("pplx-text", "queries"), sorted(pages.judgments())


def per_query_gaps(first, second, judged):
    """Recall at five and nDCG at ten, each as a list over the judged queries: first's score minus second's."""
    recall = [first[q][0] - second[q][0] for q in judged]
    ndcg = [first[q][1] - second[q][1] for q in judged]
    return recall, ndcg


def query_groups(judged, ndcg_gap):
    """The nDCG@10 gaps of each group of queries, {label: list of gaps}, in the order of the judged queries."""
    grades = pages.judgments()
    page_rows = pages.pages()
    tags = pages.queries()
    gap_of = dict(zip(judged, ndcg_gap))

    def sets_of(q):
        """The page sets of a query's relevant pages: one set when the query stays in one set of documents."""
        return {page_rows[p]["set"] for p, grade in grades[q].items() if grade > 0}

    groups = {
        "generated queries": [q for q in judged if tags[q]["query_generator"] == "generated"],
        "people-written queries": [q for q in judged if tags[q]["query_generator"] == "people"],
        "report pages": [q for q in judged if sets_of(q) == {"report"}],
        "deck pages": [q for q in judged if sets_of(q) == {"deck"}],
    }
    return {label: [gap_of[q] for q in members] for label, members in groups.items()}


def recall_ceiling(judged):
    """How many judged queries have more than five relevant pages, and the mean of the recall at five ceilings over them."""
    grades = pages.judgments()
    many = [q for q in judged if sum(grade > 0 for grade in grades[q].values()) > 5]
    ceilings = [5 / sum(grade > 0 for grade in grades[q].values()) for q in many]
    return len(many), float(numpy.mean(ceilings))


def rounded(x):
    """Rounded to three places, so a rounded -0.0 prints as 0.0."""
    return round(float(x), 3) + 0.0


def both_span_zero(gaps):
    """True when every gap's 95% percentile interval has a low end at or below zero and a high end at or above it."""
    intervals = [stats.bootstrap_interval(gap) for gap in gaps]
    return all(low <= 0 <= high for _, low, high in intervals)


def numbers(text):
    """The set of numbers in a text, each as a float, so 1,200 and 1200.0 are one value."""
    return {float(m.group(0).replace(",", "")) for m in NUMBER.finditer(text)}


def answer_rows():
    """The queries, the judgments, the replies by (query ID, route), and the sorted IDs of the queries that have replies."""
    queries = pages.queries()
    judged = pages.judgments()
    path = pages.RECORDED / "answer-from-page" / "replies.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_key = {(row["doc_id"], row["route"]): row for row in rows}
    return queries, judged, by_key, sorted({row["doc_id"] for row in rows})


def relevant_pages(judged, by_key, chosen):
    """How many queries' retrieved pages were judged relevant to them. Both routes must have read the same page."""
    relevant = 0
    for qid in chosen:
        page_id = by_key[(qid, ROUTES[0])]["page_id"]
        assert by_key[(qid, ROUTES[1])]["page_id"] == page_id
        if judged.get(qid, {}).get(page_id, 0) > 0:
            relevant += 1
    return relevant


def diagnostics(by_key, judged, chosen, route, flags):
    """For one route: replies holding any number, replies saying the page lacks the answer, the matches (flags maps each
    query ID to whether its reply matched), and the matches on pages judged relevant."""
    replies = [by_key[(qid, route)]["reply"] for qid in chosen]
    with_number = sum(1 for reply in replies if numbers(reply))
    says_absent = sum(1 for reply in replies if NOT_ON_PAGE.search(reply))
    matched = [qid for qid in chosen if flags[qid]]
    matched_relevant = sum(
        1 for qid in matched if judged.get(qid, {}).get(by_key[(qid, route)]["page_id"], 0) > 0
    )
    return with_number, says_absent, len(matched), matched_relevant

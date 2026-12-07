"""Recall at five for each kind of unit, split by the query's content tags: queries tagged table or chart against the rest.
This is descriptive. It prints the counts and the means, and takes no interval, so it names no winner."""
import lib  # first: lib fixes the threads and seeds before numpy and Docling load
from lib import chunks, pages
import numpy

ORDER = ["markdown", "element", "section", "table", "hybrid"]
LABEL = {"markdown": "page Markdown", "element": "element", "section": "section", "table": "table", "hybrid": "hybrid"}

tags = pages.queries()
grades = pages.judgments()
judged = sorted(grades)
queries = pages.vectors("pplx-text", "queries")
page_ids = list(pages.pages())

# A query is a table or chart query when one of its content tags is table or chart; a query can carry several tags.
visual = [q for q in judged if {t.lower() for t in tags[q]["content_type"]} & {"table", "chart"}]
rest = [q for q in judged if q not in visual]
assert len(visual) + len(rest) == len(judged)
print("queries judged:", len(judged))
print("table or chart queries:", len(visual))
print("other queries:", len(rest))

judged_vectors = {q: queries[q] for q in judged}
for kind in ORDER:
    scores = chunks.kind_page_scores(judged_vectors, kind)  # the page's best unit, as recall-by-unit scores it
    recall = {q: pages.ranking_metrics(scores[q], page_ids, grades[q])[0] for q in judged}
    print(f"recall@5, {LABEL[kind]}, table or chart queries: {numpy.mean([recall[q] for q in visual]):.3f}")
    print(f"recall@5, {LABEL[kind]}, other queries: {numpy.mean([recall[q] for q in rest]):.3f}")

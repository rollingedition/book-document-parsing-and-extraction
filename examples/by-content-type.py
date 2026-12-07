"""Scores by content type: each query carries the content types its answer shows, and counts in every type it carries.
The point is descriptive: each type's paired difference has its own interval over its queries, and the count beside each
rate shows how many queries sit under it. The figure draws the same nDCG@10 rates, with each type's count on its label."""
import lib  # first: lib fixes the threads and seeds before numpy loads
from lib import pages, retrieval

queries = pages.vectors("pplx-text", "queries")
image_scores = pages.evaluate(queries, pages.vectors("pplx-pages", "images"))  # {query ID: (recall at 5, nDCG at 10)}
text_scores = pages.evaluate(queries, pages.vectors("pplx-text", "markdown"))
tags = pages.queries()
judged = sorted(image_scores)

print("all queries:", len(judged))
print("all queries, nDCG@10 images:", round(retrieval.mean_ndcg(judged, image_scores), 3))
print("all queries, nDCG@10 Markdown:", round(retrieval.mean_ndcg(judged, text_scores), 3))

# a query can carry several types, so the groups overlap: each query counts once in every type it carries
rows = retrieval.type_rows(judged, tags, image_scores, text_scores)
for kind, n, image, text, (mean, low, high) in rows:
    print(f"{kind} queries:", n)
    print(f"{kind} nDCG@10 images:", round(image, 3))
    print(f"{kind} nDCG@10 Markdown:", round(text, 3))
    print(f"{kind} nDCG@10 gap, images minus Markdown:", round(mean, 3))
    print(f"{kind} nDCG@10 gap, 95% interval low:", round(low, 3))
    print(f"{kind} nDCG@10 gap, 95% interval high:", round(high, 3))
retrieval.draw_type_figure(rows)

"""Reciprocal rank fusion of the two rankings from one model: its page-image ranking and its Markdown ranking, each
over every page in the sample. The constant k is 60, the Primer's value, and is not tuned here. The point rests on the paired
differences over queries: fusion beats the Markdown ranking, and its interval with the image ranking includes zero."""
import lib  # first: lib fixes the threads and seeds before numpy loads
from lib import SEED, pages, stats
import numpy

K = 60  # the constant in 1 / (K + rank), from Cormack et al. (2009); fixed before any query is scored

images = pages.vectors("pplx-pages", "images")
markdown = pages.vectors("pplx-text", "markdown")
queries = pages.vectors("pplx-text", "queries")
judged = pages.judgments()
page_ids = list(images)
assert list(images) == list(markdown)  # both inputs rank the same pages in the same order
print("pages ranked:", len(page_ids))
print("reciprocal rank fusion constant:", K)
print(f"bootstrap seed: {SEED}")

image_scores = pages.scores(queries, images)       # MaxSim of each query against each page image
text_scores = pages.scores(queries, markdown)      # the same queries against the Markdown pages

fused_scores = {q: pages.fuse([image_scores[q], text_scores[q]], K) for q in judged}  # 1 / (K + rank) per ranking
fused_eval = {q: pages.ranking_metrics(fused_scores[q], page_ids, judged[q]) for q in judged}
image_eval = pages.evaluate(queries, images)
text_eval = pages.evaluate(queries, markdown)
print("recall@5, fused, mean:", round(numpy.mean([fused_eval[q][0] for q in judged]), 3))
print("nDCG@10, fused, mean:", round(numpy.mean([fused_eval[q][1] for q in judged]), 3))

for name, base in (("images", image_eval), ("Markdown", text_eval)):
    recall_gap = [fused_eval[q][0] - base[q][0] for q in judged]
    ndcg_gap = [fused_eval[q][1] - base[q][1] for q in judged]
    mean, low, high = stats.bootstrap_interval(ndcg_gap)  # 95% percentile interval, 2,000 resamples over queries
    print(f"nDCG@10 gap, fused minus {name}:", round(mean, 3))
    print(f"nDCG@10 gap, fused minus {name}, 95% interval low:", round(low, 3))
    print(f"nDCG@10 gap, fused minus {name}, 95% interval high:", round(high, 3))
    print(f"nDCG@10 gap, fused minus {name}, interval excludes zero:", low > 0 or high < 0)  # verdict on this interval
    mean, low, high = stats.bootstrap_interval(recall_gap)
    print(f"recall@5 gap, fused minus {name}:", round(mean, 3) + 0.0)  # + 0.0 prints a rounded -0.0 as 0.0
    print(f"recall@5 gap, fused minus {name}, 95% interval low:", round(low, 3))
    print(f"recall@5 gap, fused minus {name}, 95% interval high:", round(high, 3))
    print(f"recall@5 gap, fused minus {name}, interval excludes zero:", low > 0 or high < 0)  # verdict on this interval

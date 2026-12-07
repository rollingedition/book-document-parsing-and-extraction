"""The same model, pplx-embed-v2-late-0.6b, scores each query against the page images and against the pages' Markdown,
with the same query vectors. The point rests on the paired difference per query, with its 95% percentile bootstrap
interval over queries: the nDCG at ten interval excludes zero, and the recall at five interval includes it."""
from lib import SEED, imagesearch, pages, stats  # first: lib fixes the threads and seeds before numpy loads
import numpy

images, queries, judged = imagesearch.load_image_inputs()
markdown = pages.vectors("pplx-text", "markdown")
print("queries judged:", len(judged))

image_scores = pages.evaluate(queries, images)      # {query ID: (recall at 5, nDCG at 10)} over page images
text_scores = pages.evaluate(queries, markdown)     # the same queries over the same pages' Markdown
print("storage, page images, MB:", round(pages.storage_bytes(images) / 1e6, 1))  # pool factor 1, float16
print("storage, Markdown, MB:", round(pages.storage_bytes(markdown) / 1e6, 1))
print("recall@5, images, mean:", round(numpy.mean([image_scores[q][0] for q in judged]), 3))
print("recall@5, Markdown, mean:", round(numpy.mean([text_scores[q][0] for q in judged]), 3))
print("nDCG@10, images, mean:", round(numpy.mean([image_scores[q][1] for q in judged]), 3))
print("nDCG@10, Markdown, mean:", round(numpy.mean([text_scores[q][1] for q in judged]), 3))

# one difference per query, images minus Markdown: the paired comparison the intervals are taken over
recall_gap, ndcg_gap = imagesearch.per_query_gaps(image_scores, text_scores, judged)
mean, low, high = stats.bootstrap_interval(recall_gap)  # 95% percentile interval, 2,000 resamples, lib.SEED
print(f"bootstrap seed: {SEED}")
print("recall@5 gap, images minus Markdown:", round(mean, 3))
print("recall@5 gap, 95% interval low:", round(low, 3))
print("recall@5 gap, 95% interval high:", round(high, 3))
print("recall@5 gap, interval excludes zero:", low > 0)  # printed, not asserted: a verdict on the sample

mean, low, high = stats.bootstrap_interval(ndcg_gap)
print("nDCG@10 gap, images minus Markdown:", round(mean, 3))
print("nDCG@10 gap, 95% interval low:", round(low, 3))
print("nDCG@10 gap, 95% interval high:", round(high, 3))
print("nDCG@10 gap, interval includes zero:", low < 0 < high)  # printed, not asserted: a verdict on the sample

# how many queries each side wins on nDCG at ten, with the ties counted apart
print("queries where images score higher, nDCG@10:", sum(g > 0 for g in ndcg_gap))
print("queries where Markdown scores higher, nDCG@10:", sum(g < 0 for g in ndcg_gap))
print("queries tied on nDCG@10:", sum(g == 0 for g in ndcg_gap))

# the nDCG@10 difference again, for each group of queries, with its own interval over that group's queries
for label, gaps in imagesearch.query_groups(judged, ndcg_gap).items():
    mean, low, high = stats.bootstrap_interval(gaps)
    print(f"queries, {label}:", len(gaps))
    print(f"nDCG@10 gap, {label}, images minus Markdown:", round(mean, 3))
    print(f"nDCG@10 gap, {label}, 95% interval low:", round(low, 3))
    print(f"nDCG@10 gap, {label}, 95% interval high:", round(high, 3))

# queries with more than five relevant pages cannot reach a recall at five of one
many, ceiling = imagesearch.recall_ceiling(judged)
print("queries with more than five relevant pages:", many)
print("recall@5 ceiling, those queries, mean:", round(ceiling, 3))

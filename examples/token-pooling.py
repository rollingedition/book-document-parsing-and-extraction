"""Pool factors 1, 2 and 4 for the page-image vectors of pplx-embed-v2-late-0.6b, each computed from the recorded pool-1
vectors by pages.pool, which calls sentence-transformers' HierarchicalTokenPooling. The point rests on the storage each
factor takes against the paired change in recall at five and nDCG at ten, with a 95% percentile bootstrap interval over
queries. The recommended factor is the largest one whose recall and nDCG intervals both span zero."""
from lib import SEED, imagesearch, pages, stats  # first: lib fixes the threads and seeds before numpy loads
import numpy

images, queries, judged = imagesearch.load_image_inputs()   # pool factor 1, as recorded
print("pages:", len(images))
print("bytes per vector:", images["CDER_New_Drugs_Program_2019_Update-p000"][0].nbytes)  # float16, 128 numbers

base = pages.evaluate(queries, images)
print(f"bootstrap seed: {SEED}")
storage = {}
recommended = 1
for factor in (1, 2, 4):
    pooled = images if factor == 1 else pages.pool_all(images, factor)
    counts = [array.shape[0] for array in pooled.values()]
    size = pages.storage_bytes(pooled)
    storage[factor] = size
    scores = base if factor == 1 else pages.evaluate(queries, pooled)
    print(f"pool factor {factor}, vectors per page, mean:", round(float(numpy.mean(counts)), 1))
    print(f"pool factor {factor}, storage, MB:", round(size / 1e6, 1))
    print(f"pool factor {factor}, storage, bytes:", size)
    print(f"pool factor {factor}, recall@5, mean:", round(numpy.mean([scores[q][0] for q in judged]), 3))
    print(f"pool factor {factor}, nDCG@10, mean:", round(numpy.mean([scores[q][1] for q in judged]), 3))
    if factor == 1:
        continue
    # one difference per query, pooled minus pool 1, with its 95% percentile interval over queries
    recall_gap, ndcg_gap = imagesearch.per_query_gaps(scores, base, judged)
    for name, gap in (("recall@5", recall_gap), ("nDCG@10", ndcg_gap)):
        mean, low, high = stats.bootstrap_interval(gap)
        print(f"pool factor {factor}, {name} change from pool 1:", imagesearch.rounded(mean))
        print(f"pool factor {factor}, {name} change, 95% interval low:", imagesearch.rounded(low))
        print(f"pool factor {factor}, {name} change, 95% interval high:", imagesearch.rounded(high))
    spans_zero = imagesearch.both_span_zero((recall_gap, ndcg_gap))  # an end at zero counts
    if spans_zero:
        recommended = factor
    if factor == 2:  # both intervals of pool 2 include zero
        print("pool factor 2, both intervals include zero:", spans_zero)  # a verdict, printed not asserted
print("recommended pool factor:", recommended)
print("recommended pool factor, storage, MB:", round(storage[recommended] / 1e6, 1))

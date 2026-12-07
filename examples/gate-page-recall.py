"""The same gate as gate-field-accuracy, on page recall: the pool-4 index is the candidate release, and the page vectors
as recorded (pool factor 1) are the current index. Each judged query is one pair: its recall at five under each index,
over the 133 queries the sample judges. The gate blocks when the paired 95% interval lies wholly below zero. A pass here
means no established loss at this size, not that the pool-4 index loses nothing."""
import lib  # first: threads and seeds are fixed before any library loads
from lib import pages, stats
import numpy

CURRENT_FACTOR, RELEASE_FACTOR = 1, 4  # the index as recorded, and the pooled index the gate would release

images = pages.vectors("pplx-pages", "images")  # pool factor 1, as recorded
queries = pages.vectors("pplx-text", "queries")
judged = sorted(pages.judgments())
release_index = pages.pool_all(images, RELEASE_FACTOR)  # HierarchicalTokenPooling, as chapter 11 sets it up

current = pages.evaluate(queries, images)
release = pages.evaluate(queries, release_index)
assert sorted(current) == judged == sorted(release), "the indexes do not score the same judged queries"


def rounded(x):
    """Rounded to three places, so a rounded -0.0 prints as 0.0."""
    return round(float(x), 3) + 0.0


print("judged queries:", len(judged))
print("pages in index:", len(images))
print("vectors per page, current:", rounded(numpy.mean([a.shape[0] for a in images.values()])))
print("vectors per page, release:", rounded(numpy.mean([a.shape[0] for a in release_index.values()])))
print("recall@5, current (mean over queries):", rounded(numpy.mean([current[q][0] for q in judged])))
print("recall@5, release (mean over queries):", rounded(numpy.mean([release[q][0] for q in judged])))

# One difference per query, release minus current: the paired comparison the gate's interval is taken over.
diffs = [release[q][0] - current[q][0] for q in judged]
mean, low, high = stats.bootstrap_interval(diffs)  # 2,000 resamples of the queries, 95% percentile interval
print("paired difference, release minus current:", rounded(mean))
print("95% interval low:", rounded(low))
print("95% interval high:", rounded(high))

verdict = "blocked" if high < 0 else "passes"  # the same rule as the field gate: block an established drop only
print("gate verdict:", verdict)
assert verdict == "passes", "the gate blocked the pool-4 index, which shows no established loss"

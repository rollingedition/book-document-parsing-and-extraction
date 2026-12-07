"""Each unit kind of the research pages is scored against the judged queries by MaxSim, and a page takes the score of its
best unit. The recall and nDCG lines are the means over the judged queries, and each kind's paired difference from page
Markdown is read against its interval: an interval that excludes zero is an established difference."""
import lib  # first: lib fixes the threads and seeds before numpy and Docling load
from lib import SEED, retrieval

ORDER = ["markdown", "element", "section", "table", "hybrid"]  # page Markdown first; ORDER[1:] are the four unit kinds
LABEL = {"markdown": "page Markdown", "element": "element", "section": "section", "table": "table", "hybrid": "hybrid"}
KS = list(range(1, 11))  # the figure draws recall at k for each k from one to ten

page_ids, judged, grades, judged_vectors = retrieval.judged_sample()
manifest = retrieval.manifest()
print("pages:", len(page_ids))
print("queries judged:", len(judged))
print("queries left out, no judgment:", manifest["withheld"]["queries_dropped"])

# Counts for each kind: units recorded, and the pages each kind covers. Page Markdown covers every page.
for kind, (units, covered) in retrieval.unit_counts(ORDER[1:]).items():
    print(f"units, {LABEL[kind]}: {units}")
    print(f"pages covered, {LABEL[kind]}: {covered}")
print(f"pages covered, {LABEL['markdown']}: {len(page_ids)}")

# The encoder's truncation facts, from the pplx-chunks manifest: no unit was longer than the encoder's document length.
print("encoder document length:", manifest["encoder_document_length"])
for kind in ORDER[1:]:
    print(f"longest encoder tokens, {LABEL[kind]}:", manifest["encoder_tokens_longest_by_kind"][kind])
print("units over encoder length:", manifest["units_over_encoder_length"])
assert manifest["units_over_encoder_length"] == 0  # no unit was truncated by the encoder
assert max(manifest["encoder_tokens_longest_by_kind"][k] for k in ORDER[1:]) <= manifest["encoder_document_length"]

# Each kind's page score for each judged query, then recall at five and nDCG at ten per query. A page with no unit of
# the kind is scored minus infinity, so it ranks last. No BM25 scorer is run: lib has no BM25 helper.
per_query, rows = retrieval.metrics_by_kind(ORDER, judged_vectors, page_ids, grades)
for kind in ORDER:
    recall, ndcg = retrieval.kind_means(rows, kind)
    print(f"recall@5, {LABEL[kind]}, mean over {len(judged)} queries: {recall:.3f}")
    print(f"nDCG@10, {LABEL[kind]}, mean over {len(judged)} queries: {ndcg:.3f}")

# Each kind against page Markdown, paired over queries: one difference per query, its bootstrap interval over queries.
for index, name in ((0, "recall@5"), (1, "nDCG@10")):
    for kind in ORDER[1:]:
        mean, low, high = retrieval.paired_gap(rows, kind, index)  # 95% percentile interval, 2,000 resamples, lib.SEED
        established = low > 0 or high < 0
        print(f"{name} gap, {LABEL[kind]}, minus page Markdown: {mean:.3f}")
        print(f"{name} gap, {LABEL[kind]}, 95% interval low: {low:.3f}")
        print(f"{name} gap, {LABEL[kind]}, 95% interval high: {high:.3f}")
        print(f"{name} gap, {LABEL[kind]}: {'established' if established else 'not established'}")
print(f"bootstrap seed: {SEED}")

# Recall at k for each k in the figure, the mean over the judged queries, then three of its values printed.
curves = retrieval.recall_curves(per_query, page_ids, grades, judged, KS)
for kind in ORDER:
    for k in (1, 5, 10):
        print(f"curve, {LABEL[kind]}, k {k}: {curves[kind][k - 1]:.3f}")  # k - 1: KS starts at k = 1, so the curve for k sits at k - 1
retrieval.draw_recall_curves(curves, KS, LABEL)

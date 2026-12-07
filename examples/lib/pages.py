"""Page vectors, pooling, MaxSim and the ranking metrics over the research sample.

Introduced in chapter 11. The recorded vectors ship packed (plan item 25): each recording folder holds `.npz` shards
per group (`images`, `markdown`, `queries`), keyed by page or query ID, float16 unchanged, and its manifest lists the
shards. `vectors` reads them. The sample's pages, queries and judgments are in data/research.
"""
import json
from pathlib import Path

import numpy

RECORDED = Path(__file__).resolve().parent.parent / "data" / "recorded"
RESEARCH = Path(__file__).resolve().parent.parent / "data" / "research"
RECALL_K = 5    # recall@5: the share of a query's relevant pages in the top five
NDCG_K = 10     # nDCG@10


def vectors(name, group):
    """Every recorded array of one group of a vector recording, as {item ID: float16 array}, in ID order."""
    folder = RECORDED / name
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    out = {}
    for shard in manifest["shards"][group]:
        with numpy.load(folder / shard) as z:
            out.update({key: z[key] for key in z.files})
    return dict(sorted(out.items()))


def _rows(name):
    return [json.loads(line) for line in (RESEARCH / name).read_text(encoding="utf-8").splitlines() if line.strip()]


def pages():
    """The sample's pages, {page ID: row}, in ID order. Each row names its document, its set and its licence."""
    return {row["page_id"]: row for row in sorted(_rows("pages.jsonl"), key=lambda row: row["page_id"])}


def queries():
    """The sample's queries, {query ID: row}, in ID order. A row's content_type is a list of tags, one query may have
    several."""
    return {row["query_id"]: row for row in sorted(_rows("queries.jsonl"), key=lambda row: row["query_id"])}


def withheld():
    """The pages left out of the shipped sample, {page ID: row}, in ID order. Each row names its dataset, corpus ID, set
    and the reason it was left out."""
    return {row["page_id"]: row for row in sorted(_rows("withheld.jsonl"), key=lambda row: row["page_id"])}


def judgments():
    """The graded judgments, {query ID: {page ID: grade}}, where a grade is 1 (relevant) or 2 (fully relevant)."""
    out = {}
    for row in _rows("qrels.jsonl"):
        out.setdefault(row["query_id"], {})[row["page_id"]] = row["relevance"]
    return out


def pool(page, factor):
    """One page's vectors pooled by the HierarchicalTokenPooling module of sentence-transformers: the first vector is
    kept apart, the rest are clustered by Ward linkage on cosine distance into about len(page) / factor clusters, each
    cluster is replaced by its mean, and the means are normalized. Pool factor 1 returns the page unchanged."""
    page = page.astype(numpy.float32)
    if factor == 1:
        return page
    import torch  # imported here, so examples that never pool don't load the encoder library
    from sentence_transformers.multi_vector_encoder.modules import HierarchicalTokenPooling
    pooler = HierarchicalTokenPooling(pool_factor=factor)  # defaults: one protected token, normalized output
    return pooler.pool_one(torch.from_numpy(page)).numpy()


def pool_all(pages_by_id, factor):
    """Every page pooled by `pool`, in the same ID order."""
    return {page_id: pool(array, factor) for page_id, array in pages_by_id.items()}


def maxsim(query, page):
    """MaxSim: for each query vector, its best dot product with any page vector, summed over the query's vectors.
    Both sides are unit vectors, so each dot product is a cosine."""
    similarity = query.astype(numpy.float32) @ page.astype(numpy.float32).T
    return float(similarity.max(axis=1).sum())


def scores(query_vectors, page_vectors):
    """MaxSim of every query against every page: {query ID: array of scores in the pages' ID order}. Pages are joined
    into one matrix, so each query is one matrix product and a segment maximum per page."""
    ids = list(page_vectors)
    joined = numpy.concatenate([page_vectors[i] for i in ids]).astype(numpy.float32)
    starts = numpy.cumsum([0] + [len(page_vectors[i]) for i in ids[:-1]])
    out = {}
    for query_id, query in query_vectors.items():
        similarity = query.astype(numpy.float32) @ joined.T
        best = numpy.maximum.reduceat(similarity, starts, axis=1)  # best page vector per query vector, per page
        out[query_id] = best.sum(axis=0)
    return out


def ranking_metrics(score_row, page_ids, grades):
    """Recall at RECALL_K and nDCG at NDCG_K for one query. Recall is the share of the query's relevant pages in the
    top five. nDCG uses the grade itself as the gain, and divides the ranking's DCG by the ideal ranking's DCG."""
    # Ties go to page-ID order: the stable sort keeps the pages' order, which is ID order.
    order = [page_ids[i] for i in numpy.argsort(-score_row, kind="stable")]
    relevant = {page_id for page_id, grade in grades.items() if grade > 0}
    recall = len(relevant.intersection(order[:RECALL_K])) / len(relevant)
    gains = [grades.get(page_id, 0) for page_id in order[:NDCG_K]]
    ideal = sorted(grades.values(), reverse=True)[:NDCG_K]
    discount = [1 / numpy.log2(rank + 2) for rank in range(NDCG_K)]
    dcg = sum(gain * d for gain, d in zip(gains, discount))
    idcg = sum(gain * d for gain, d in zip(ideal, discount))
    return float(recall), float(dcg / idcg)


def fuse(score_rows, k):
    """Reciprocal rank fusion of several score rows over the same pages: each page adds 1 / (k + rank) for each row,
    where rank 1 is the row's best page. Returns one fused score per page, in the pages' order."""
    total = numpy.zeros(len(score_rows[0]))
    # Ties go to page-ID order: the stable sort keeps the pages' order, which is ID order.
    for row in score_rows:
        rank = numpy.empty(len(row))
        rank[numpy.argsort(-row, kind="stable")] = numpy.arange(1, len(row) + 1)
        total += 1 / (k + rank)
    return total


def evaluate(query_vectors, page_vectors):
    """Each query's (recall at RECALL_K, nDCG at NDCG_K) for MaxSim over these page vectors, {query ID: (recall, nDCG)}.
    Only the queries that have judgments are scored, and the judgments are the sample's."""
    judged = judgments()
    ids = list(page_vectors)
    per_query = scores({q: query_vectors[q] for q in judged}, page_vectors)
    return {q: ranking_metrics(per_query[q], ids, judged[q]) for q in sorted(judged)}


def storage_bytes(page_vectors):
    """Bytes the vectors take as shipped: float16, 2 bytes a number, so a vector of 128 numbers takes 256 bytes."""
    return int(sum(array.shape[0] * array.shape[1] * 2 for array in page_vectors.values()))

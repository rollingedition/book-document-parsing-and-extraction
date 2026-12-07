"""Setup shared by the retrieval examples of chapters 10 and 11: the research sample's judged queries, the units built
from the recorded pages, the MaxSim rankings of each unit kind, the content-type rows, and the two figures. The functions
that read a chunks recording or draw a figure import it when called, so an example that never needs Docling or matplotlib
doesn't load them."""
import json

import numpy

from . import pages, stats


def judged_sample():
    """The sample's page IDs, its judged query IDs, the graded judgments, and the judged queries' recorded vectors as
    {query ID: array}."""
    page_ids = list(pages.pages())
    grades = pages.judgments()
    judged = sorted(grades)
    assert len(judged) == len(pages.queries())  # every query in the sample has a judgment
    queries = pages.vectors("pplx-text", "queries")
    return page_ids, judged, grades, {q: queries[q] for q in judged}


def manifest():
    """The pplx-chunks recording's manifest: its counts, what was withheld, and the encoder's lengths."""
    from . import chunks
    return json.loads((chunks.PPLX_CHUNKS / "manifest.json").read_text(encoding="utf-8"))


def unit_counts(kinds):
    """The units recorded and the pages they cover for each kind, {kind: (units, pages)}."""
    from . import chunks
    recorded = chunks.recorded_units()
    out = {}
    for kind in kinds:
        rows = [row for row in recorded.values() if row["kind"] == kind]
        out[kind] = (len(rows), len({row["page_id"] for row in rows}))
    return out


def metrics_by_kind(kinds, judged_vectors, page_ids, grades):
    """Each kind's MaxSim page scores per judged query, and each query's (recall at five, nDCG at ten) through that kind:
    returns (per_query, rows), both {kind: ...}, with rows in the judged queries' order."""
    from . import chunks
    per_query = {kind: chunks.kind_page_scores(judged_vectors, kind) for kind in kinds}
    rows = {kind: [pages.ranking_metrics(per_query[kind][q], page_ids, grades[q]) for q in judged_vectors]
            for kind in kinds}
    return per_query, rows


def kind_means(rows, kind):
    """A kind's mean recall at five and mean nDCG at ten over its queries."""
    return numpy.array([r for r, _ in rows[kind]]).mean(), numpy.array([n for _, n in rows[kind]]).mean()


def paired_gap(rows, kind, index):
    """A kind minus page Markdown, one difference per query, with its 95% bootstrap interval over the queries as
    (mean, low, high). Index 0 picks recall at five, index 1 nDCG at ten."""
    gap = [a[index] - b[index] for a, b in zip(rows[kind], rows["markdown"])]
    return stats.bootstrap_interval(gap)


def recall_curves(per_query, page_ids, grades, judged, ks):
    """Mean recall at each k in ks, for each kind: {kind: [recall at k, ...]} over the judged queries."""
    from . import chunks
    return {kind: [float(numpy.mean([chunks.recall_at(per_query[kind][q], page_ids, grades[q], k) for q in judged]))
                   for k in ks] for kind in per_query}


def draw_recall_curves(curves, ks, labels):
    """The recall-at-k figure, one line per kind. The colour and the dash tell the five apart, since the brand's palette
    has three colours."""
    from .figures import ACCENT, INK, MUTED, new_figure, save
    style = {"markdown": (ACCENT, "-"), "element": (INK, "-"), "section": (MUTED, "-"), "table": (INK, "--"),
             "hybrid": (ACCENT, "--")}
    fig, ax = new_figure()
    for kind, values in curves.items():
        color, line = style[kind]
        ax.plot(ks, values, color=color, linestyle=line, marker="o", markersize=3, label=labels[kind])
    ax.set_xlabel("k")
    ax.set_ylabel("recall at k")
    ax.set_xticks(ks)
    ax.set_ylim(0, 1)
    ax.legend()
    save(fig, "recall-at-k-by-unit")


def built_units():
    """The recorded pages, the pplx-chunks manifest, and every page's units of each kind, {kind: [units]}, built by the
    chunker: (pages, manifest, units)."""
    from . import chunks
    found = chunks.pages()
    chunker = chunks.make_chunker()  # HybridChunker with the pinned tokenizer; its limit is the tokenizer's max_tokens
    units = {kind: [] for kind in chunks.KINDS}
    for page in found:
        for kind, page_units in chunks.all_units(page, chunker).items():
            units[kind].extend(page_units)
    return found, manifest(), units


def hash_check(units, kinds):
    """Each rebuilt unit's text hashed as the recording hashed it, for the kinds the recording encoded: returns
    (units that match, units recorded, units rebuilt)."""
    from . import chunks
    recorded = chunks.recorded_units()
    made = {u.unit_id: u for kind in kinds for u in units[kind]}
    matched = sum(chunks.text_sha256(made[i].text) == row["sha256"] for i, row in recorded.items())
    return matched, len(recorded), len(made)


def page_keys(units, kind):
    """The (document, page) pairs that have at least one unit of the kind."""
    return {(u.doc_id, u.page) for u in units[kind]}


def mean_ndcg(selected, scores):
    """Mean nDCG at ten over the selected queries, from {query ID: (recall at five, nDCG at ten)}."""
    return numpy.mean([scores[q][1] for q in selected])


def type_rows(judged, tags, image_scores, text_scores):
    """One row per content type, in name order: (type, queries, images' mean nDCG at ten, Markdown's, (gap, low, high)).
    A query counts in every type it carries. The gap is images minus Markdown, paired within the type, with its interval."""
    rows = []
    for kind in sorted({t for q in judged for t in tags[q]["content_type"]}):
        selected = [q for q in judged if kind in tags[q]["content_type"]]
        gaps = [image_scores[q][1] - text_scores[q][1] for q in selected]
        rows.append((kind, len(selected), mean_ndcg(selected, image_scores), mean_ndcg(selected, text_scores),
                     stats.bootstrap_interval(gaps)))
    return rows


def draw_type_figure(rows):
    """The nDCG@10 figure by content type: the largest group first, each bar with its value, each type's query count on
    its label."""
    from .figures import ACCENT, MUTED, new_figure, save
    rows = sorted(rows, key=lambda row: -row[1])
    fig, ax = new_figure(height=3.6)
    y = numpy.arange(len(rows))
    image_bars = ax.barh(y - 0.2, [row[2] for row in rows], height=0.38, color=ACCENT, label="page images")
    text_bars = ax.barh(y + 0.2, [row[3] for row in rows], height=0.38, color=MUTED, hatch="///", edgecolor=MUTED,
                        label="Markdown")
    ax.bar_label(image_bars, fmt="%.3f", padding=3, fontsize=8)
    ax.bar_label(text_bars, fmt="%.3f", padding=3, fontsize=8)
    ax.set_yticks(y, [f"{kind} (n={n})" for kind, n, *_ in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 0.9)
    ax.set_xlabel("nDCG@10, mean over the queries")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    ax.grid(axis="y", visible=False)
    save(fig, "ndcg-by-content-type")


def lengths(arrays):
    """The length of every vector in {ID: array of vectors}, as one float32 array over all of them."""
    return numpy.concatenate([numpy.linalg.norm(array.astype(numpy.float32), axis=1) for array in arrays.values()])


def sample_tallies():
    """The sample's counts as (label, count) rows, in the order page-vectors prints them: pages and queries by set and by
    generator, the pages left out for their licence, and the page images shipped."""
    page_rows = pages.pages()
    query_rows = pages.queries()
    left_out = pages.withheld()
    shipped = [p for p, row in page_rows.items() if row["image"]]
    rows = [("pages in sample:", len(page_rows))]
    rows += [(f"pages in set {name}:", sum(row["set"] == name for row in page_rows.values()))
             for name in ("report", "deck")]
    rows += [("queries in sample:", len(query_rows))]
    rows += [(f"queries from {gen}:", sum(row["query_generator"] == gen for row in query_rows.values()))
             for gen in ("people", "generated")]
    rows += [("pages left out:", len(left_out))]
    rows += [(f"pages left out, set {name}:", sum(row["set"] == name for row in left_out.values()))
             for name in ("report", "deck")]
    rows += [("page images shipped:", len(shipped)),
             ("page images shipped, report:", sum(page_rows[p]["set"] == "report" for p in shipped)),
             ("page images shipped, deck:", sum(page_rows[p]["set"] == "deck" for p in shipped)),
             ("page images not shipped:", len(page_rows) - len(shipped))]
    return rows

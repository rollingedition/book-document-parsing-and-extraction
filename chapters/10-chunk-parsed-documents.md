---
chapter_id: chunk-parsed-documents
---

# Chunk parsed documents for retrieval

Staff bring the research desk questions whose answer sits on one page, and the answer has to cite that page. A retriever does not search a document as one block. It searches units, pieces of the document that it scores against a query and returns one at a time. Cut the pieces too big and a query about one table finds its whole page, where the match is diluted by everything else on the page. Cut them too small and a piece loses its context, so a sentence about a rate no longer says which rate. By its end you can cut parsed pages into five kinds of unit and keep each unit's page and box. It ends on the question an index owner has to answer: does a kind of unit beat the whole page on the queries that users ask?

## Units from parsing {#units-from-parsing}

A unit is what an index stores and a query matches. This chapter uses five kinds. The page is the whole page as Markdown. An element is one text item, such as a paragraph, a heading or a list item. A section is a heading with the text and tables that follow it, up to the next heading. Text before the first heading is a section of its own. A table is one table as Markdown, with its header row first. The hybrid kind is what Docling's HybridChunker makes: pieces that fill a token limit, each with its headings in front. At docling-core {{version:docling-core}}, it cuts a table into pieces and writes each cell as a row label, a column name and a value, so every piece names its columns. The chunker counts tokens with a MiniLM tokenizer and a limit of 256. The limit is counted in MiniLM tokens, not the encoder's: the longest hybrid chunk is {{out:recall-by-unit:longest encoder tokens, hybrid}} encoder tokens. Count with your own encoder's tokenizer. That limit is a choice this chapter states, not one tuned on the research queries.

The sample is the research sample that [chapter 11](../11-retrieve-page-images.md) uses: {{out:recall-by-unit:pages}} pages from two public ViDoRe V3 datasets, with {{out:recall-by-unit:queries judged}} judged queries. Pages whose figures credit an outside source were left out, because their redistribution couldn't be cleared. That removed {{out:chunk-three-ways:pages left out, withheld}} pages, {{out:chunk-three-ways:pages left out, withheld, set report}} of them from the HR reports and {{out:chunk-three-ways:pages left out, withheld, set deck}} from the decks, and {{out:recall-by-unit:queries left out, no judgment}} queries, which had no judgment left once their pages were gone. The queries and judgments are under CC BY 4.0, by both dataset cards. The pages keep their publishers' terms, which each dataset records in a per-document license field: `cc-by-4.0` for both EU reports, and the FDA website's public-domain notice for the three FDA decks. The file `withheld.jsonl` in the book's data lists each left-out page with its dataset and corpus ID. A reader who wants the full set downloads both datasets at the revisions below, takes each listed page from its dataset, and runs this chapter's steps on the result:

```python
from huggingface_hub import snapshot_download

pharmaceuticals = snapshot_download(
    repo_id="vidore/vidore_v3_pharmaceuticals", repo_type="dataset",
    revision="3abd4aa8a9445fb5538a78a19ba50bd57bd22b5c")
hr = snapshot_download(
    repo_id="vidore/vidore_v3_hr", repo_type="dataset",
    revision="0cdf0979f2c5a0fd3e335e6373b9da48a9fe3bc3")
```

The units come from the Docling document that [chapter 6](../06-recover-layout-and-tables.md#the-docling-document) builds for each page. The parsed documents come from a recording, for two reasons. Converting every page live would take longer than the live budget allows. And the layout and table models' output differs between CPUs at the same pins: the release's AMD machine found 7 elements on a page where this book's machine found 9, as [chapter 12](../12-keep-the-pipeline-right.md#diff-a-parsers-versions) explains, so a live page would not match its recording everywhere. To convert the pages live, run `python recordings/group_a_docling.py`; it writes the recording the example reads.

[Example: chunk-three-ways](../examples/chunk-three-ways.py)

Building the five kinds for each of the {{out:chunk-three-ways:pages recorded}} recorded pages shows how many units each kind makes.

| Kind | Units | Median tokens | Over 256 tokens |
| --- | --- | --- | --- |
| Page | {{out:chunk-three-ways:units page}} | {{out:chunk-three-ways:median tokens page}} | {{out:chunk-three-ways:units over 256 tokens page}} |
| Element | {{out:chunk-three-ways:units element}} | {{out:chunk-three-ways:median tokens element}} | {{out:chunk-three-ways:units over 256 tokens element}} |
| Section | {{out:chunk-three-ways:units section}} | {{out:chunk-three-ways:median tokens section}} | {{out:chunk-three-ways:units over 256 tokens section}} |
| Table | {{out:chunk-three-ways:units table}} | {{out:chunk-three-ways:median tokens table}} | {{out:chunk-three-ways:units over 256 tokens table}} |
| Hybrid | {{out:chunk-three-ways:units hybrid}} | {{out:chunk-three-ways:median tokens hybrid}} | {{out:chunk-three-ways:units over 256 tokens hybrid}} |

The sizes differ more than the counts. The table kind has the longest median, and the element kind the shortest.

The chunker's limit holds only the hybrid kind to its size: none of the {{out:chunk-three-ways:units hybrid}} hybrid chunks is over 256 tokens. The other kinds are not chunked, so the limit does not reach them, and {{out:chunk-three-ways:units over 256 tokens page}} of the page units and {{out:chunk-three-ways:units over 256 tokens section}} of the sections are over it. A unit's kind sets its size. Whether a long unit hurts depends on the model that reads it, and [scoring each unit](#score-each-unit) measures that.

The counts matter as much as the sizes. An index that stores units returns units, so a page cut into many elements is many candidates, each with its own score, and the index holds more results for that page as its kind gets finer.

## Keep provenance to the page {#keep-provenance-to-the-page}

A unit that the reader cannot find on the page is no help in checking an answer. Each unit keeps its document, its page number and its box, the smallest rectangle in the page's own coordinates that holds every item the unit was built from. [Chapter 8](../08-check-values-against-the-page.md) uses a box to show a reader where a value sits on the page. Each recorded document holds one page, which Docling numbers 1, so the page number comes from the page ID instead. Page IDs count from 0, as ViDoRe stores them: page 22 is the 23rd page of its PDF.

The same output prints how many units of each kind keep both a page and a box. {{out:chunk-three-ways:kept page and box, all kinds}} units keep both. A retriever that returns a unit should also return its page and its box, so the reader can check the value in the place the unit came from, and a unit without them sends the reader to a document with no place to look.

A stronger check compares the text itself. The recording kept a SHA-256 fingerprint of each unit's text, and the example rebuilds the units and hashes them. {{out:chunk-three-ways:recorded units matching their hash}} units hash to the value that the recording kept.

## Score each unit {#score-each-unit}

A unit is scored as a page is in [chapter 11](../11-retrieve-page-images.md#late-interaction-on-page-images). Its text is encoded as vectors, each query vector finds its best match among them, and the matches add up to the score ([MaxSim](#late-interaction-on-page-images), the same rule as [the Primer's](https://rollingedition.com/concepts/search-and-recommendation/maxsim)). A page's score is the best score of its units, so a page matches a query when one of its units answers it. A page with no unit of a kind has nothing to match, and it scores lowest. For tables that matters: only {{out:recall-by-unit:pages covered, table}} of the {{out:recall-by-unit:pages}} pages have one.

The recording encoded every unit once, with pplx-embed-v2-late-0.6b, the model that [chapter 11](../11-retrieve-page-images.md#late-interaction-on-page-images) uses, and the queries are the recorded vectors that chapter 11 reads. The encoder reads documents of up to {{out:recall-by-unit:encoder document length}} tokens, and {{out:recall-by-unit:units over encoder length}} units were longer than that, so none was truncated. The longest section unit has {{out:recall-by-unit:longest encoder tokens, section}} tokens and still fits.

[Example: recall-by-unit](../examples/recall-by-unit.py)

Page Markdown has the highest mean [recall at five](#one-model-two-inputs) among the five kinds, at {{out:recall-by-unit:recall@5, page Markdown, mean over 133 queries}}. On nDCG at ten, the section and hybrid kinds read above it, at {{out:recall-by-unit:nDCG@10, section, mean over 133 queries}} and {{out:recall-by-unit:nDCG@10, hybrid, mean over 133 queries}}, against {{out:recall-by-unit:nDCG@10, page Markdown, mean over 133 queries}} for page Markdown. [Against page Markdown](#against-page-markdown) tests whether those gaps hold.

Taking the best unit is itself a choice. A page's score is the single best match among its units, so a query that needs two passages from one page is scored on one of them, while a whole page holds both. Our guess, which the example does not test, is that this is part of why page Markdown scores highest on recall at five.

| Unit kind | Units | Pages covered | Recall at five | nDCG at ten |
| --- | --- | --- | --- | --- |
| Page Markdown | {{out:recall-by-unit:pages}} | {{out:recall-by-unit:pages covered, page Markdown}} | {{out:recall-by-unit:recall@5, page Markdown, mean over 133 queries}} | {{out:recall-by-unit:nDCG@10, page Markdown, mean over 133 queries}} |
| Element | {{out:recall-by-unit:units, element}} | {{out:recall-by-unit:pages covered, element}} | {{out:recall-by-unit:recall@5, element, mean over 133 queries}} | {{out:recall-by-unit:nDCG@10, element, mean over 133 queries}} |
| Section | {{out:recall-by-unit:units, section}} | {{out:recall-by-unit:pages covered, section}} | {{out:recall-by-unit:recall@5, section, mean over 133 queries}} | {{out:recall-by-unit:nDCG@10, section, mean over 133 queries}} |
| Table | {{out:recall-by-unit:units, table}} | {{out:recall-by-unit:pages covered, table}} | {{out:recall-by-unit:recall@5, table, mean over 133 queries}} | {{out:recall-by-unit:nDCG@10, table, mean over 133 queries}} |
| Hybrid | {{out:recall-by-unit:units, hybrid}} | {{out:recall-by-unit:pages covered, hybrid}} | {{out:recall-by-unit:recall@5, hybrid, mean over 133 queries}} | {{out:recall-by-unit:nDCG@10, hybrid, mean over 133 queries}} |

HybridChunker makes no chunk from a page that holds only headings and pictures, so {{out:chunk-three-ways:pages with elements but no hybrid chunk}} pages can't be reached through it.

The two measures answer different questions. [Recall at five](../11-retrieve-page-images.md#one-model-two-inputs), as chapter 11 defines it, can't reach 1 for a query with more than five relevant pages. nDCG at ten also counts the pages ranked six to ten, and it rewards a relevant page more the higher it sits. nDCG's gain is the judged grade, so a grade-two page counts twice a grade-one page. A kind can therefore lead on one measure and trail on the other. The section kind's mean is below page Markdown's on recall at five and above it on nDCG at ten, and only the first of those gaps is established.

### Against page Markdown {#against-page-markdown}

A mean on its own does not show a difference. The comparison is paired: each query gets one difference, the unit kind's score minus page Markdown's score for that query, and a seeded 95% bootstrap over the queries gives the interval. A difference is established when its interval excludes zero. The element, section and table kinds are established below page Markdown on recall at five, and only the table kind on nDCG at ten. No kind is established above it. Two verdicts sit on the edge: the section interval on recall at five ends a thousandth below zero, and the element interval on nDCG at ten ends at zero, so a slightly different sample of queries could turn either one.

| Kind | Measure | Gap to page Markdown | 95% interval | Established |
| --- | --- | --- | --- | --- |
| Element | Recall at five | {{out:recall-by-unit:recall@5 gap, element, minus page Markdown}} | {{out:recall-by-unit:recall@5 gap, element, 95% interval low}} to {{out:recall-by-unit:recall@5 gap, element, 95% interval high}} | {{out:recall-by-unit:recall@5 gap, element}} |
| Section | Recall at five | {{out:recall-by-unit:recall@5 gap, section, minus page Markdown}} | {{out:recall-by-unit:recall@5 gap, section, 95% interval low}} to {{out:recall-by-unit:recall@5 gap, section, 95% interval high}} | {{out:recall-by-unit:recall@5 gap, section}} |
| Table | Recall at five | {{out:recall-by-unit:recall@5 gap, table, minus page Markdown}} | {{out:recall-by-unit:recall@5 gap, table, 95% interval low}} to {{out:recall-by-unit:recall@5 gap, table, 95% interval high}} | {{out:recall-by-unit:recall@5 gap, table}} |
| Hybrid | Recall at five | {{out:recall-by-unit:recall@5 gap, hybrid, minus page Markdown}} | {{out:recall-by-unit:recall@5 gap, hybrid, 95% interval low}} to {{out:recall-by-unit:recall@5 gap, hybrid, 95% interval high}} | {{out:recall-by-unit:recall@5 gap, hybrid}} |
| Element | nDCG at ten | {{out:recall-by-unit:nDCG@10 gap, element, minus page Markdown}} | {{out:recall-by-unit:nDCG@10 gap, element, 95% interval low}} to {{out:recall-by-unit:nDCG@10 gap, element, 95% interval high}} | {{out:recall-by-unit:nDCG@10 gap, element}} |
| Section | nDCG at ten | {{out:recall-by-unit:nDCG@10 gap, section, minus page Markdown}} | {{out:recall-by-unit:nDCG@10 gap, section, 95% interval low}} to {{out:recall-by-unit:nDCG@10 gap, section, 95% interval high}} | {{out:recall-by-unit:nDCG@10 gap, section}} |
| Table | nDCG at ten | {{out:recall-by-unit:nDCG@10 gap, table, minus page Markdown}} | {{out:recall-by-unit:nDCG@10 gap, table, 95% interval low}} to {{out:recall-by-unit:nDCG@10 gap, table, 95% interval high}} | {{out:recall-by-unit:nDCG@10 gap, table}} |
| Hybrid | nDCG at ten | {{out:recall-by-unit:nDCG@10 gap, hybrid, minus page Markdown}} | {{out:recall-by-unit:nDCG@10 gap, hybrid, 95% interval low}} to {{out:recall-by-unit:nDCG@10 gap, hybrid, 95% interval high}} | {{out:recall-by-unit:nDCG@10 gap, hybrid}} |

The figure draws recall at k for each k from one to ten, one line per kind. {{fig:recall-at-k-by-unit}} Page Markdown is the solid accent line. The table line lies lowest at each value in the table below, and the section line runs close to the Markdown line.

| Kind | k = 1 | k = 5 | k = 10 |
| --- | --- | --- | --- |
| Page Markdown | {{out:recall-by-unit:curve, page Markdown, k 1}} | {{out:recall-by-unit:curve, page Markdown, k 5}} | {{out:recall-by-unit:curve, page Markdown, k 10}} |
| Element | {{out:recall-by-unit:curve, element, k 1}} | {{out:recall-by-unit:curve, element, k 5}} | {{out:recall-by-unit:curve, element, k 10}} |
| Section | {{out:recall-by-unit:curve, section, k 1}} | {{out:recall-by-unit:curve, section, k 5}} | {{out:recall-by-unit:curve, section, k 10}} |
| Table | {{out:recall-by-unit:curve, table, k 1}} | {{out:recall-by-unit:curve, table, k 5}} | {{out:recall-by-unit:curve, table, k 10}} |
| Hybrid | {{out:recall-by-unit:curve, hybrid, k 1}} | {{out:recall-by-unit:curve, hybrid, k 5}} | {{out:recall-by-unit:curve, hybrid, k 10}} |

At k of one, the section and hybrid lines sit above page Markdown; no interval was taken there.

![Recall at k for five kinds of unit, one line each: page Markdown and section run close together, and the table line sits lowest](../examples/figures/recall-at-k-by-unit.svg "Recall at k, from one to ten, averaged over the judged queries, one line per unit kind")

This section scores the units with the late-interaction model alone. BM25 over the same units would be the usual lexical comparison, but this example runs no lexical scorer, so the example does not run it. Nothing on the research desk is tuned on these queries, which means there is no held-out split. The intervals describe the {{out:recall-by-unit:queries judged}} queries here, on the shipped sample, not ViDoRe V3's mix, and a different set of queries may show different gaps.

**Working rule:** Before a unit kind replaces page Markdown in an index, score both on your own judged queries, pair the scores per query, and read the interval. Switch only when the interval excludes zero on the side you want. On this sample, no unit kind's interval excludes zero on the side of beating page Markdown.

## What text loses {#what-text-loses}

Page Markdown keeps a table's columns, because Docling exports tables as Markdown tables, but it loses chart values that never became text. The table kind is the one unit that is a table and nothing else; page and section units hold the same table among other text. Sorting the judged queries by their content tags comes first. A query is a table or chart query when one of its tags is table or chart, and {{out:table-queries:table or chart queries}} of the {{out:table-queries:queries judged}} queries are tagged that way.

[Example: table-queries](../examples/table-queries.py)

The table units score higher on table and chart queries than on the rest. Their recall at five is {{out:table-queries:recall@5, table, table or chart queries}} on those queries, against {{out:table-queries:recall@5, table, other queries}} on the other {{out:table-queries:other queries}} queries. Page Markdown still reaches {{out:table-queries:recall@5, page Markdown, table or chart queries}} on the same table and chart queries, so the table units find fewer of those queries than the whole page does. Even on the queries about tables, they trail the whole page.

The other four kinds score lower on table and chart queries than on the rest, as the table below shows. This comparison is descriptive. Its groups are {{out:table-queries:table or chart queries}} and {{out:table-queries:other queries}} queries, and it takes no interval, so it names no winner for these queries. The means suggest that table and chart queries are harder for the text, and that a unit kind built around tables doesn't close that gap on its own. [Chapter 11](../11-retrieve-page-images.md#one-model-two-inputs) tests the other route, which keeps the page image and so the chart and table layout, against the Markdown of the same page.

The table below gives recall at five on each group of queries.

| Kind | Table or chart queries | Other queries |
| --- | --- | --- |
| Page Markdown | {{out:table-queries:recall@5, page Markdown, table or chart queries}} | {{out:table-queries:recall@5, page Markdown, other queries}} |
| Element | {{out:table-queries:recall@5, element, table or chart queries}} | {{out:table-queries:recall@5, element, other queries}} |
| Section | {{out:table-queries:recall@5, section, table or chart queries}} | {{out:table-queries:recall@5, section, other queries}} |
| Table | {{out:table-queries:recall@5, table, table or chart queries}} | {{out:table-queries:recall@5, table, other queries}} |
| Hybrid | {{out:table-queries:recall@5, hybrid, table or chart queries}} | {{out:table-queries:recall@5, hybrid, other queries}} |

Units are a real option for a retriever. They keep a box and a page, and they fit the encoder. A team that wants units should measure them against the page on its own queries, before the index changes.

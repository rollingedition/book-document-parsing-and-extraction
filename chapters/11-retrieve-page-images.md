---
chapter_id: retrieve-page-images
---

# Retrieve page images instead of text

A parser turns a page into text, and whatever the text leaves out is gone before retrieval starts: the axis of a chart, the values in a chart that never became text, the picture that carries a figure's point. This chapter measures what a retriever gains by reading the page image instead, and what that costs. You'll score one model on a page's image and on the Markdown that OCR reads from the same page, measure the gap with an interval over queries, and finish with a rule for when the image earns its place in the index.

The research desk's questions are often answered by a chart or a table in a deck, and parsed text flattens that into words. The pipeline in this book reads PDFs, scans and receipts into fields, and its retrieval index holds the Markdown that parsing wrote for each document. This chapter tests whether the page image can find what that Markdown loses. The sample is the one that [chapter 10](../10-chunk-parsed-documents.md#units-from-parsing) introduces, from ViDoRe V3 ([Loison et al., arXiv:2601.08620](https://arxiv.org/abs/2601.08620)), and its counts and licences are set out there.

Pages whose redistribution couldn't be cleared were left out; [chapter 10](../10-chunk-parsed-documents.md#units-from-parsing) gives the counts and says how a reader downloads the full set. The book ships text and vectors for the {{out:page-vectors:pages with image vectors}} pages in the sample, and none for the pages left out. It ships {{out:page-vectors:page images shipped}} page images, {{out:page-vectors:page images shipped, report}} from the reports and {{out:page-vectors:page images shipped, deck}} from the decks, to stay small, and no image for the other {{out:page-vectors:page images not shipped}} pages.

## Late interaction on page images {#late-interaction-on-page-images}

A single-vector retriever squeezes a page into one vector and compares it with one vector for the query. Late interaction is a retrieval method that stores one vector per token of a document, instead of one for the whole document, and compares them with the query's token vectors at search time. It keeps more detail but needs a larger index. It is late because the comparison waits until a query arrives ([the Primer's late interaction](https://rollingedition.com/concepts/search-and-recommendation/late-interaction)).

MaxSim is the score used in late-interaction search, where queries and documents keep one vector per token. For each query vector it takes the highest similarity to any document vector, then adds up those maxima. Here each document is a page, so the score compares the query's vectors with the page's ([the Primer's MaxSim](https://rollingedition.com/concepts/search-and-recommendation/maxsim)). ColBERT introduced the pattern for passages of text ([Khattab and Zaharia, 2020](https://arxiv.org/abs/2004.12832)).

ColPali applies the same matching to page images. Its authors train a vision-language model to produce multi-vector embeddings from images of document pages, and they pair those embeddings with a late interaction mechanism ([Faysse et al., arXiv:2407.01449](https://arxiv.org/abs/2407.01449), revised in 2025 and listed as ICLR 2025). The model this chapter uses is [pplx-embed-v2-late-0.6b](https://huggingface.co/perplexity-ai/pplx-embed-v2-late-0.6b), at revision `7bba8e7cf2075dec747fa8557f41eb90e70361ed`, under the MIT license, built on Qwen3.5 by its card. We call it pplx here. Its card reports nDCG@10 on the public ViDoRe V3 benchmarks, vendor numbers on a benchmark that this book doesn't run. The ViDoRe V3 paper reports that visual retrievers outperform textual ones in its evaluation of RAG pipelines. That paper is a single preprint, and its abstract gives no scores.

The recording encoded the pages and the queries with sentence-transformers {{version:sentence-transformers}} and its multi-vector encoder, and stored the vectors as float16. The same weights encoded both the page images and the Markdown. The examples read the recorded vectors. pplx is not in the book's offline model list, so the examples read recorded query vectors. To encode your own, load pplx at the pinned revision with sentence-transformers and call `encode_query`, which adds the model's prompt `[Q] `; pages go through `encode_document`, with `[D] `.

[Example: page-vectors](../examples/page-vectors.py)

A page is not one vector. It is a block of several hundred, and the block is what the index stores. The median page has {{out:page-vectors:vectors per page, median}} vectors, with the fewest at {{out:page-vectors:vectors per page, fewest}} and the most at {{out:page-vectors:vectors per page, most}}. Each vector takes {{out:page-vectors:bytes per vector}} bytes, so the image vectors of all {{out:page-vectors:pages with image vectors}} pages take {{out:page-vectors:bytes in all pages at pool factor 1}} bytes. The queries are shorter, between {{out:page-vectors:query vectors, fewest}} and {{out:page-vectors:query vectors, most}} vectors each. Every vector is also checked to have a length of one, within float16 rounding. With unit vectors, each dot product in MaxSim is a cosine, and MaxSim is a sum of cosines.

## One model, two inputs {#one-model-two-inputs}

The same model reads each page twice: as its image, and as the Markdown that the Docling conversion wrote out for it. Both inputs start from one reduced page, at most 1,000 pixels on its long side, JPEG quality 85. The Markdown is Docling's OCR of that image, not the PDF's text layer. [Chapter 6](../06-recover-layout-and-tables.md#the-docling-document) covers the document that conversion builds. The query vectors are the same on both sides, so any difference in the scores comes from the page side. [Chapter 10](../10-chunk-parsed-documents.md#what-text-loses) covers what the text side loses, and this section measures how much of that loss shows up in retrieval.

[Example: image-against-text](../examples/image-against-text.py)

Each of the {{out:image-against-text:queries judged}} queries is scored against all {{out:page-vectors:pages with image vectors}} pages, once per input, and each query keeps one difference. The comparison reports two measures. Recall at five (recall@5) is the share of all the documents relevant to a query that appear in its first five results, usually averaged over queries. It measures how much was found, not how well those five are ordered. Here the documents are pages ([the Primer's recall at k](https://rollingedition.com/concepts/search-and-recommendation/recall-at-k)). nDCG at ten rewards relevant pages near the top and gives a grade-two page twice the gain of a grade-one page ([the Primer's nDCG](https://rollingedition.com/concepts/search-and-recommendation/ndcg)).

Recall at five averages {{out:image-against-text:recall@5, images, mean}} for the images and {{out:image-against-text:recall@5, Markdown, mean}} for the OCR'd Markdown. The paired difference is {{out:image-against-text:recall@5 gap, images minus Markdown}}, with a 95% interval from {{out:image-against-text:recall@5 gap, 95% interval low}} to {{out:image-against-text:recall@5 gap, 95% interval high}}. That interval includes zero, so this sample doesn't establish that page images find more of the relevant pages in the top five. {{out:image-against-text:queries with more than five relevant pages}} queries have more than five relevant pages, so their recall at five averages at most {{out:image-against-text:recall@5 ceiling, those queries, mean}}.

On nDCG at ten the sample does show a gap. The images average {{out:image-against-text:nDCG@10, images, mean}} and the Markdown {{out:image-against-text:nDCG@10, Markdown, mean}}, and the paired difference is {{out:image-against-text:nDCG@10 gap, images minus Markdown}}. Its interval runs from {{out:image-against-text:nDCG@10 gap, 95% interval low}} to {{out:image-against-text:nDCG@10 gap, 95% interval high}}, which excludes zero, so this sample establishes that the images rank relevant pages higher near the top. The gap is small, and its lower end lies close to zero.

Per query, the images score higher on {{out:image-against-text:queries where images score higher, nDCG@10}} queries, the Markdown on {{out:image-against-text:queries where Markdown scores higher, nDCG@10}}, and {{out:image-against-text:queries tied on nDCG@10}} tie. The intervals are 95% percentile bootstraps over queries, with 2,000 resamples seeded at {{out:image-against-text:bootstrap seed}}, the method [chapter 2](../02-score-extraction-by-field.md#intervals-over-documents) uses for its scores.

A sample of {{out:image-against-text:queries judged}} queries is small, and the two measures disagree about how far it reaches. The sentence-transformers documentation says "NanoViDoRe is a small benchmark which shouldn't replace evaluation on your own data" ([Sentence Transformers](https://www.sbert.net/docs/multi_vector_encoder/pretrained_models.html)). This sample is small in the same way.

The nDCG@10 gap shows in generated queries, {{out:image-against-text:nDCG@10 gap, generated queries, images minus Markdown}}, with an interval from {{out:image-against-text:nDCG@10 gap, generated queries, 95% interval low}} to {{out:image-against-text:nDCG@10 gap, generated queries, 95% interval high}}, and in the FDA decks, {{out:image-against-text:nDCG@10 gap, deck pages, images minus Markdown}}, with an interval from {{out:image-against-text:nDCG@10 gap, deck pages, 95% interval low}} to {{out:image-against-text:nDCG@10 gap, deck pages, 95% interval high}}. People-written queries show no detectable difference, {{out:image-against-text:nDCG@10 gap, people-written queries, images minus Markdown}}, with an interval from {{out:image-against-text:nDCG@10 gap, people-written queries, 95% interval low}} to {{out:image-against-text:nDCG@10 gap, people-written queries, 95% interval high}}, and the report pages show none either, {{out:image-against-text:nDCG@10 gap, report pages, images minus Markdown}}, with an interval from {{out:image-against-text:nDCG@10 gap, report pages, 95% interval low}} to {{out:image-against-text:nDCG@10 gap, report pages, 95% interval high}}. The groups overlap, and this sample doesn't test whether they differ from each other, so it can't say whether the generated queries or the decks account for the gap. The content types split the queries another way.

[Example: by-content-type](../examples/by-content-type.py)

Each query carries the content types that its relevant pages show, as the benchmark's card defines them. A query carries every type it touches, so the groups overlap, and the count of queries sits beside each rate. The table gives the rates for each type, and {{fig:ndcg-by-content-type}} draws the same rates.

| Content type | Queries | nDCG@10, page images | nDCG@10, Markdown |
| --- | --- | --- | --- |
| Text | {{out:by-content-type:Text queries}} | {{out:by-content-type:Text nDCG@10 images}} | {{out:by-content-type:Text nDCG@10 Markdown}} |
| Table | {{out:by-content-type:Table queries}} | {{out:by-content-type:Table nDCG@10 images}} | {{out:by-content-type:Table nDCG@10 Markdown}} |
| Chart | {{out:by-content-type:Chart queries}} | {{out:by-content-type:Chart nDCG@10 images}} | {{out:by-content-type:Chart nDCG@10 Markdown}} |
| Infographic | {{out:by-content-type:Infographic queries}} | {{out:by-content-type:Infographic nDCG@10 images}} | {{out:by-content-type:Infographic nDCG@10 Markdown}} |
| Image | {{out:by-content-type:Image queries}} | {{out:by-content-type:Image nDCG@10 images}} | {{out:by-content-type:Image nDCG@10 Markdown}} |

The infographic gap lies above zero: {{out:by-content-type:Infographic nDCG@10 gap, images minus Markdown}} nDCG@10, with an interval from {{out:by-content-type:Infographic nDCG@10 gap, 95% interval low}} to {{out:by-content-type:Infographic nDCG@10 gap, 95% interval high}}, which excludes zero. Text queries also show a gap that excludes zero, {{out:by-content-type:Text nDCG@10 gap, images minus Markdown}}, with an interval from {{out:by-content-type:Text nDCG@10 gap, 95% interval low}} to {{out:by-content-type:Text nDCG@10 gap, 95% interval high}}. Chart queries have a smaller point estimate, {{out:by-content-type:Chart nDCG@10 gap, images minus Markdown}}, with an interval from {{out:by-content-type:Chart nDCG@10 gap, 95% interval low}} to {{out:by-content-type:Chart nDCG@10 gap, 95% interval high}} that includes zero. On table queries the two are level, {{out:by-content-type:Table nDCG@10 gap, images minus Markdown}} with an interval from {{out:by-content-type:Table nDCG@10 gap, 95% interval low}} to {{out:by-content-type:Table nDCG@10 gap, 95% interval high}}, and the two bars for tables in the figure are the same length. The image group has only {{out:by-content-type:Image queries}} queries, too few to read a rate from, so its row is there for completeness.

![Page images have a higher mean nDCG@10 than OCR'd Markdown on infographic queries, a smaller lead on text and chart queries, and the same on table queries](../examples/figures/ndcg-by-content-type.svg "nDCG@10 by content type, page images against Markdown, with the number of queries in each type")

## Image, text and fused {#image-text-and-fused}

Each input won queries that the other lost ([One model, two inputs](#one-model-two-inputs)), so the next step merges the two rankings.

Fusion takes two rankings and merges them without reading their scores. Reciprocal rank fusion gives each page 1 / (k + its rank) in each ranking, and sums the two ([the Primer's reciprocal rank fusion](https://rollingedition.com/concepts/search-and-recommendation/reciprocal-rank-fusion)). Ranks share one scale, so the fusion needs no normalization of the scores. The constant k is {{out:fuse-image-and-text:reciprocal rank fusion constant}}, the value the Primer takes from Cormack and colleagues' 2009 paper, whose authors found in a pilot study that the exact choice mattered little. It is fixed before any query is scored, and the book never tunes it.

[Example: fuse-image-and-text](../examples/fuse-image-and-text.py)

The fused ranking reaches a recall at five of {{out:fuse-image-and-text:recall@5, fused, mean}} and an nDCG at ten of {{out:fuse-image-and-text:nDCG@10, fused, mean}}. Against the page images alone, the nDCG gap is {{out:fuse-image-and-text:nDCG@10 gap, fused minus images}}, and its interval runs from {{out:fuse-image-and-text:nDCG@10 gap, fused minus images, 95% interval low}} to {{out:fuse-image-and-text:nDCG@10 gap, fused minus images, 95% interval high}}, which includes zero. Fusion matches the images on this sample. Ties go to page-ID order.

Against the Markdown alone, the nDCG gap is {{out:fuse-image-and-text:nDCG@10 gap, fused minus Markdown}}, with an interval from {{out:fuse-image-and-text:nDCG@10 gap, fused minus Markdown, 95% interval low}} to {{out:fuse-image-and-text:nDCG@10 gap, fused minus Markdown, 95% interval high}}, which excludes zero. The recall gap over the Markdown, {{out:fuse-image-and-text:recall@5 gap, fused minus Markdown}}, has an interval from {{out:fuse-image-and-text:recall@5 gap, fused minus Markdown, 95% interval low}} to {{out:fuse-image-and-text:recall@5 gap, fused minus Markdown, 95% interval high}}, which includes zero, so the sample doesn't establish a recall gain there. The price is two indexes, one of {{out:image-against-text:storage, page images, MB}} MB (1 MB is 1,000,000 bytes) and one of {{out:image-against-text:storage, Markdown, MB}} MB, and a search reads both.

## The index size {#the-index-size}

The page images take {{out:image-against-text:storage, page images, MB}} MB against {{out:image-against-text:storage, Markdown, MB}} MB for the Markdown, and pooling shrinks them.

Pooling trades vectors for storage. The pool factor, in search that stores many vectors for each document, says roughly how many of them are merged into each stored vector. A factor of 2 keeps about half the vectors, and 4 about a quarter, which shrinks the index. Here each document is a page. The recording stored pool factor 1 only, so the factor 2 and factor 4 vectors come from the book's own pooling of the pool-1 vectors. `pages.pool` calls the `HierarchicalTokenPooling` module of sentence-transformers {{version:sentence-transformers}}: Ward-linkage clusters on cosine distance, first vector kept apart, each cluster averaged and normalized. pplx ships no pooler. The pooled vectors are computed when the examples run, and the book doesn't ship them. Pooling also shrinks the matrix that MaxSim multiplies, since each query is compared with fewer vectors per page. This chapter doesn't time that work.

[Example: token-pooling](../examples/token-pooling.py)

Factor 2 halves the storage with no change the sample can detect, and factor 4 quarters it with no established loss either. The table gives each factor's vectors and storage, and each paired change from pool 1 with its interval.

| Pool factor | Vectors per page | Storage, MB | Change in recall@5 (95% interval) | Change in nDCG@10 (95% interval) |
| --- | --- | --- | --- | --- |
| 1 | {{out:token-pooling:pool factor 1, vectors per page, mean}} | {{out:token-pooling:pool factor 1, storage, MB}} | none | none |
| 2 | {{out:token-pooling:pool factor 2, vectors per page, mean}} | {{out:token-pooling:pool factor 2, storage, MB}} | {{out:token-pooling:pool factor 2, recall@5 change from pool 1}} ({{out:token-pooling:pool factor 2, recall@5 change, 95% interval low}} to {{out:token-pooling:pool factor 2, recall@5 change, 95% interval high}}) | {{out:token-pooling:pool factor 2, nDCG@10 change from pool 1}} ({{out:token-pooling:pool factor 2, nDCG@10 change, 95% interval low}} to {{out:token-pooling:pool factor 2, nDCG@10 change, 95% interval high}}) |
| 4 | {{out:token-pooling:pool factor 4, vectors per page, mean}} | {{out:token-pooling:pool factor 4, storage, MB}} | {{out:token-pooling:pool factor 4, recall@5 change from pool 1}} ({{out:token-pooling:pool factor 4, recall@5 change, 95% interval low}} to {{out:token-pooling:pool factor 4, recall@5 change, 95% interval high}}) | {{out:token-pooling:pool factor 4, nDCG@10 change from pool 1}} ({{out:token-pooling:pool factor 4, nDCG@10 change, 95% interval low}} to {{out:token-pooling:pool factor 4, nDCG@10 change, 95% interval high}}) |

Every interval in the table includes zero, so this sample detects no loss at either factor. The factor 2 recall interval ends at {{out:token-pooling:pool factor 2, recall@5 change, 95% interval high}}, so it touches zero without crossing it. Factor {{out:token-pooling:recommended pool factor}} is the largest factor with both intervals including zero, so the chapter recommends it, and it stores {{out:token-pooling:recommended pool factor, storage, MB}} MB against {{out:token-pooling:pool factor 1, storage, MB}} MB at pool 1.

## Answer from the page {#answer-from-the-page}

Retrieval is only the first step. Once a page is retrieved, a model has to read it and answer, and the page image may give the reader something the Markdown lost. This section puts one question to two routes: the vision model reads the retrieved page image, and the 4B model reads that page's Markdown. Both routes read the same page and get the same question.

[Example: answer-from-page](../examples/answer-from-page.py)

The example takes the {{out:answer-from-page:value-bearing queries}} queries whose reference answers carry a number. An answer matches when every number in its reference appears in the answer, with grouping commas dropped and words and units ignored. The rule was set before any reply was scored, and this section keeps it. The [money normalizer in chapter 2](../02-score-extraction-by-field.md) doesn't apply, because none of these references holds a currency amount, so the example reads the numbers itself.

Retrieval came first, and it was the weak step. Only {{out:answer-from-page:retrieved pages judged relevant (of 20)}} of the {{out:answer-from-page:value-bearing queries}} retrieved pages were judged relevant to their query. Half of the pages the answer models were given didn't hold the answer, so a reader could only guess, or report that the page had nothing.

Both routes matched rarely, and the page-image lead is not established. The table gives each route's counts, which the example prints beside its matches. The "does not hold" column comes from a phrase test for "not on the page" and its close variants, and a single answer can give a figure and also disclaim the rest, so the columns don't add up.

| Route | Answers matching the reference | Answers with any number | Answers saying the page does not hold the answer |
| --- | --- | --- | --- |
| Page image, vision model | {{out:answer-from-page:vlm-page-image, answers whose value matches (of 20)}} | {{out:answer-from-page:vlm-page-image, answers containing any number (of 20)}} | {{out:answer-from-page:vlm-page-image, answers saying the page does not hold the answer (of 20)}} |
| Markdown, 4B model | {{out:answer-from-page:4b-page-markdown, answers whose value matches (of 20)}} | {{out:answer-from-page:4b-page-markdown, answers containing any number (of 20)}} | {{out:answer-from-page:4b-page-markdown, answers saying the page does not hold the answer (of 20)}} |

Both routes committed to figures, so silence doesn't explain the misses. The one page-image match fell on a page judged relevant, and the Markdown route had no match to check. The paired difference, page image minus Markdown, is {{out:answer-from-page:paired difference, page image minus Markdown}}, with a 95% interval from {{out:answer-from-page:paired difference, 95% interval low}} to {{out:answer-from-page:paired difference, 95% interval high}}. The interval includes zero, so this sample doesn't establish that the page image answers better.

The result is an honest null on answering. Neither route answers well on this sample, and retrieval is the bottleneck: a reader can't recover a value from a page it never received. In the one query where the routes differ, the page-image answer matched and the Markdown answer did not, which is the kind of single case the interval is there to discount.

A better reader wouldn't fix this. Before you compare the answer models, measure retrieval on your own queries, and check that the page judged relevant is the one the reader sees.

## When to skip extraction {#when-to-skip-extraction}

In this book, skipping extraction means indexing a picture of each page for search instead of the text that parsing writes out. Charts and layout that the text would lose then stay in what is searched. The measurements in this chapter cover retrieval only. They don't show whether an answer built from the page is right, and they don't show what each route costs to run. [Chapter 9](../09-choose-a-route.md#cost-per-page) measures cost per page for the routes that extract fields, and [its winners by field and class](../09-choose-a-route.md#winners-by-field-and-class) say which route read each field best. The rule below covers retrieval; weighing it against what extraction costs waits for those sections.

Three things go wrong in production, and the numbers above show the first two. The index grows: the page images cost {{out:image-against-text:storage, page images, MB}} MB for {{out:page-vectors:pages with image vectors}} pages, and a fused search keeps the Markdown index as well. The license of each page sets what you may index: this book left out {{out:page-vectors:pages left out}} pages because their figures credit outside sources, and your corpus needs the same check on each page before its images ship. And keep the page image attached to each result, so that a reader can check an answer against the page.

Measure any rule like this on your own queries before you adopt it. [One model, two inputs](#one-model-two-inputs) says why this sample can't settle it.

**Working rule:** When your pages reach the index as images or scans, index the page images rather than OCR'd Markdown, since this sample establishes a higher nDCG@10 for them but not a higher recall@5. Store them at pool factor {{out:token-pooling:recommended pool factor}}. Expect the largest point estimate on infographic pages, where the gap is established. Don't add a fused index on top, because here fusion matched the images alone and cost both indexes. If your queries are written by people, this sample shows no detectable difference, so measure on your own queries first. Indexing images also doesn't make answers right: on the sample in [Answer from the page](#answer-from-the-page), neither route answered well, because half the retrieved pages were wrong.

## What the page-image route decided {#what-page-images-decided}

- Compare the two inputs per query with a paired interval over queries, not by their averages alone.
- Page images ranked relevant pages higher than OCR'd Markdown on nDCG@10, by {{out:image-against-text:nDCG@10 gap, images minus Markdown}} (interval {{out:image-against-text:nDCG@10 gap, 95% interval low}} to {{out:image-against-text:nDCG@10 gap, 95% interval high}}). Their recall at five was higher by {{out:image-against-text:recall@5 gap, images minus Markdown}}, with an interval from {{out:image-against-text:recall@5 gap, 95% interval low}} to {{out:image-against-text:recall@5 gap, 95% interval high}} that includes zero, so the sample doesn't establish that gain.
- Fusion added nothing over the page images ({{out:fuse-image-and-text:nDCG@10 gap, fused minus images}} nDCG@10, with an interval that includes zero).
- The recommended factor, {{out:token-pooling:recommended pool factor}}, cut the index to {{out:token-pooling:recommended pool factor, storage, MB}} MB against {{out:token-pooling:pool factor 1, storage, MB}} MB, and pool 1 ships so every factor can be derived.

The page image ranks relevant pages higher than parsed text on nDCG@10, and the sample doesn't yet show the same on recall at five. The index is sized by its vectors per page, which pooling can cut.

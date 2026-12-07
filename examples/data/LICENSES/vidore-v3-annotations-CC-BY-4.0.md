# ViDoRe V3: annotation licence and attribution

The query-document relevance judgments (qrels), queries, answers and related metadata in `examples/data/research/` come from ViDoRe V3. They are used under the Creative Commons Attribution 4.0 International licence (CC BY 4.0): https://creativecommons.org/licenses/by/4.0/legalcode

The dataset cards state, for `vidore/vidore_v3_hr` (revision `0cdf0979f2c5a0fd3e335e6373b9da48a9fe3bc3`) and `vidore/vidore_v3_pharmaceuticals` (revision `3abd4aa8a9445fb5538a78a19ba50bd57bd22b5c`):

> All annotations, query-document relevance judgments (qrels), and related metadata generated for this corpus are distributed under the Creative Commons Attribution 4.0 International License (CC BY 4.0).

The page text and page images are not covered by this statement. Their licence is set per document; see `FDA-public-domain.md` for the three pharma decks and `EU-reports-CC-BY-4.0.md` for the two HR reports.

## Attribution

Cite the benchmark as:

> Loison, A., Macé, Q., Edy, A., Xing, V., Balough, T., Moreira, G., Liu, B., Faysse, M., Hudelot, C. and Viaud, G. (2026). ViDoRe V3: A Comprehensive Evaluation of Retrieval Augmented Generation in Complex Real-World Scenarios. arXiv:2601.08620. https://arxiv.org/abs/2601.08620

Dataset: `vidore/vidore_v3_pharmaceuticals` and `vidore/vidore_v3_hr` on the Hugging Face Hub. Changes made here: a subset of documents, English queries only, and the query fields and relevance grades renamed and re-keyed for the book (see `notes/data-build-research.md`).

---
description: "Build and test a pipeline that turns PDFs, scans, receipts, invoices and slide decks into text, tables and validated fields. Covers sorting documents, OCR, layout parsing, a vision model, schema validation, field-level scoring with intervals, checks against the page, chunking for retrieval and regression gates. Use it when a coding agent builds, compares or tests document extraction."
---

## Pin the schema before the parser

1. Write the fields as one pydantic model per document kind, with each line item as its own model. Follow [The JSON Schema that pydantic writes](#the-json-schema-pydantic-writes).
2. Export the JSON Schema that the model is given. Run [the example](examples/schema-to-json-schema.py) with `uv run python examples/schema-to-json-schema.py` and confirm the output matches the model. Pin pydantic at {{version:pydantic}}.
3. Read a model's reply only after its finish reason is checked and it parses. Follow [What this chapter decided](#what-the-chapter-decided).
4. Count failures in three kinds: cut off at the token limit, not valid JSON, and broken on a rule for one field. Run [the example](examples/free-output-failures.py), and follow [Count free output failures](#count-free-output-failures).
5. Use a grammar when the goal is fewer parse failures. Compare it with the free route on the same documents, using [the example](examples/constrained-against-free.py). A grammar does not stop a cut-off reply, as [Constrain decoding with a grammar](#constrain-decoding-with-a-grammar) explains.
6. If you retry on validation errors, record each retry as its own route. Run [the example](examples/instructor-retries.py), following [Validate and retry with Instructor](#validate-and-retry-with-instructor). Pin instructor at {{version:instructor}}.
7. Do not expect the schema to catch an invented value. A required field can be filled with a plausible value that is not on the page. Run [the example](examples/required-field-invented.py), and follow [What a constraint cannot fix](#what-a-constraint-cannot-fix).

## Score the rough pipeline on dev documents

1. Split the labeled documents into dev and held-out sets before any tuning. Follow [What scoring decided](#what-scoring-decided), which keeps the held-out split unread.
2. Read what the pipeline does with each document: text from the file, then a reply, then a check against the schema. Follow [The rough pipeline](#the-rough-pipeline).
3. Score each field with [the example](examples/score-rough-set.py), and follow [Score the rough set](#score-the-rough-set).
4. Normalize amounts and text before comparing them. Run [the example](examples/normalize-amounts.py), following [Normalize before comparing](#normalize-before-comparing).
5. Match line items one to one, not by count alone. Run [the example](examples/match-line-items.py), following [Match line items one to one](#match-line-items-one-to-one).
6. Count missing, wrong and extra values apart, using [the example](examples/field-scores-with-intervals.py). Follow [Count missing, wrong and extra apart](#missing-wrong-and-extra).
7. Put an interval over documents on every score. Follow [Put an interval on every score](#intervals-over-documents).
8. Compare two systems by their paired difference per document. Call a difference established only when its interval excludes zero, as [Put an interval on every score](#intervals-over-documents) explains.
9. Attribute errors to a stage, so a broken reply is not blamed on the field reader. Run [the example](examples/attribute-errors.py), following [Attribute errors to a stage](#attribute-errors-to-a-stage).

## Sort and read born-digital PDFs

1. Sort each PDF before reading it: text characters per page, the share of the page covered by images, and text drawn in invisible mode. Run [the example](examples/triage-inbox.py), following [Triage the inbox](#triage-the-inbox).
2. Pin pypdf at {{version:pypdf}} and compare the extractors on one page before you pick one. Run [the example](examples/four-extractors-one-page.py), following [Reading order and ligatures](#reading-order-and-ligatures).
3. Count hidden text on each document. Run [the example](examples/hidden-text-census.py), following [Hidden text](#hidden-text).
4. Read table cells from the positioned words, and check that each amount sits on the row of its description. Run [the example](examples/invoice-table-cells.py), following [Tables from positioned words](#tables-from-positioned-words).
5. Turn the checks into unit tests: text presence, text absence and reading order. Run [the example](examples/born-digital-unit-tests.py), following [Unit tests for parsed pages](#unit-tests-for-parsed-pages). The test kinds come from the [olmOCR-bench README](https://github.com/allenai/olmocr/blob/main/olmocr/bench/README.md).

## Read scans with OCR

1. Choose the render resolution by a sweep over your own scans, not by a fixed guess. Run [the example](examples/resolution-sweep.py), following [Render a page at a chosen resolution](#render-a-page-at-a-chosen-resolution).
2. Check rotation explicitly. A direction classifier may not turn a page a quarter turn. Run [the example](examples/rotate-before-reading.py), following [Turn a sideways photograph before reading it](#resolution-and-rotation-measured).
3. Pin RapidOCR at {{version:rapidocr}}. Measure the character error rate of each engine on your dev lines. Run [the example](examples/cer-two-engines.py), following [Character error rate](#character-error-rate).
4. Order the text boxes into rows before you read them. Sorting by box center fails on printed rows. Run [the example](examples/boxes-in-row-order.py), following [Boxes into lines](#boxes-into-lines).
5. Do not read an OCR confidence score as the chance that a box is right. Run [the example](examples/confidence-against-errors.py), following [Trust OCR confidence](#trust-ocr-confidence).
6. Check amounts apart from other text. A dot or a comma can be a thousands separator or a decimal mark, and one lost digit changes the value. Run [the example](examples/amounts-misread.py), following [The characters money breaks](#the-characters-money-breaks).

## Recover layout and tables with Docling

1. Pin docling-slim at {{version:docling-slim}}, with its table and layout model revisions. Check that each model link points at the pinned snapshot, and keep remote services and external plugins off. Follow [Pin and run offline](#pin-and-run-offline).
2. Convert one page and inspect the DoclingDocument it returns. Run [the example](examples/convert-one-report-page.py), following [The DoclingDocument](#the-docling-document).
3. Keep layout only where it changes a check the desk runs. Run [the example](examples/layout-unit-tests.py), following [Where layout helps](#where-layout-helps).
4. Read the cells of each table and match them to the line items. Run [the example](examples/table-structure-invoices.py), following [Table structure](#table-structure).

## Read pages with a vision model

1. Parse each page image into elements with their place on the page, then run the same text tests as for born-digital PDFs. Run [the example](examples/granite-docling-one-page.py), following [Parse invoice pages with a vision model](#a-vision-model-as-parser).
2. Count the failures of the model's replies by kind before you compare it. Run [the example](examples/invented-amounts.py), following [Count a vision model's failures](#count-a-vision-models-failures). Use [the example](examples/vlm-direct-receipts.py) for the replies themselves.
3. Compare the vision route with the OCR route field by field, on the documents both routes get valid. Run [the example](examples/vision-against-ocr-fields.py), following [Compare it with the OCR route field by field](#against-the-ocr-route).
4. Record tokens for each page, counting text tokens only, and note that image tokens are not in the count. Run [the example](examples/tokens-per-receipt-page.py), following [Tokens the recordings count](#seconds-and-tokens-per-page).
5. Send the picture route's output through the checks in the next procedure. A valid reply is not a checked one. Follow [What the picture route decided](#what-the-picture-route-decided).

## Check values against the page

1. Run the sum rules on valid replies only, with one unit of rounding. Measure each rule's false flags on the truth first. Run [the example](examples/cross-field-checks.py), following [Check the arithmetic](#check-the-arithmetic).
2. Search for each value on the page. The search tests whether the value appears, not whether it sits in the right field. Run [the example](examples/ground-each-value.py), following [Find each value on the page](#find-each-value-on-the-page).
3. Treat a value that is not found as an answer that needs a person, not as a pass. Follow [Not found is an answer](#not-found-is-an-answer).
4. Use the field confidence as a ranking, not as a probability of being right. Run [the example](examples/calibrate-field-confidence.py), following [A confidence for each field](#a-confidence-for-each-field).
5. Build a review queue from failed checks and low-ranked fields. Send an invalid reply whole. Run [the example](examples/review-queue.py), following [A review queue](#a-review-queue).
6. Watch how many documents the queue sends to a person, since a check that flags a correct document costs a look. Follow [What the checks decided](#what-the-checks-decided).

## Choose a route on held-out documents

1. Define each route as a reader plus a model, and score the routes side by side on the dev set. Run [the example](examples/route-scoreboard.py), following [Routes side by side](#routes-side-by-side).
2. Pick a winner per field and per document class, not one overall. Run [the example](examples/route-by-class.py), following [Winners by field and class](#winners-by-field-and-class).
3. If you route by document class, fix the rule from dev scores only. The router needs a detector for the class, which the book does not build. Follow [Route with triage](#route-with-triage).
4. Read the held-out set once, with the rule and the queue's cut fixed from dev. Run [the example](examples/held-out-once.py), following [Report the held-out set once](#report-held-out-once).

## Chunk parsed documents and retrieve from page images

1. Define the retrieval units: the page, the element, the section, the table and the chunk. Run [the example](examples/chunk-three-ways.py), following [Units from parsing](#units-from-parsing).
2. Keep each unit's page with it, so an answer can cite the page. Follow [Keep provenance to the page](#keep-provenance-to-the-page).
3. Score recall for each unit on judged queries. Run [the example](examples/recall-by-unit.py), following [Score each unit](#score-each-unit).
4. Sort queries by content tags. Table and chart queries are where text units lose values. Run [the example](examples/table-queries.py), following [What text loses](#what-text-loses).
5. Compare page images with OCR'd Markdown per query, with a paired interval over queries. Run [the example](examples/image-against-text.py), following [One model, two inputs](#one-model-two-inputs).
6. Count the vectors per page to size the index, and pool them if the index is too large. Run [the example](examples/token-pooling.py), following [The index size](#the-index-size).
7. Check the answer built from the page, not only the retrieval. Run [the example](examples/answer-from-page.py), following [Answer from the page](#answer-from-the-page).
8. Skip extraction only when retrieval on page images holds up on your queries. Follow [When to skip extraction](#when-to-skip-extraction).

## Keep the pipeline right with gates

1. Gate each model change on field accuracy and page recall. Run [the example](examples/gate-field-accuracy.py) and [the example](examples/gate-page-recall.py), following [Gate on field accuracy and recall](#gate-on-field-accuracy-and-recall).
2. Diff the outputs of a parser's old and new versions before you merge. Run [the example](examples/diff-parser-versions.py), following [Diff a parser's versions](#diff-a-parsers-versions).
3. Run the checks on each new invoice layout. A new layout that fails checks is a finding, not noise. Run [the example](examples/new-layout-drift.py), following [A new layout shows as failed checks](#a-new-layout-shows-as-failed-checks).
4. Limit each untrusted file by size, page count and time, and reject a file over the limit. Run [the example](examples/limits-refuse-oversize.py), following [Limit untrusted files](#limit-untrusted-files).
5. Remove personal data from each log line before it is written. Run [the example](examples/redact-before-logging.py), following [Keep personal data out of logs](#keep-personal-data-out-of-logs).
6. Show that each check fails on a planted change before you trust a clean result. Follow [What keeps the pipeline right](#what-keeps-the-pipeline-right).

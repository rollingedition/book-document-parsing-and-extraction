---
chapter_id: choose-a-route
---

# Choose a route for each document and field

Receipts, born-digital invoices and scanned invoices each suit a different reader, and no single route can be trusted for all three until it has been measured on each. This chapter compares several routes on the same documents, says which differences between them are real, and builds a router that sends each kind of document to the route that reads it best on the dev set. Then it runs that router once on the held-out set and reports what that run did, including where it could not test the router at all.

The finance desk, which we call the desk, reads an inbox that holds more than one kind of document. Receipts are photographs taken at a register. Born-digital invoices arrive with a text layer. Scanned and photographed invoices are page images with no text layer, and [chapter 4](../04-read-born-digital-pdf.md#triage-the-inbox) sorts both as image-only, so this chapter calls the two groups together invoice images. Chapters 1 to 8 built the readers, the schema, the checks and the review queue, and each was measured on one route at a time. A route that reads receipts well can read scans badly, so the question for the desk is which route should read each kind of document, and whether that choice holds on documents it was not picked on.

## Routes side by side {#routes-side-by-side}

The routes here are the [routes](../01-receipt-to-checked-fields.md#the-rough-pipeline) chapter 1 first set up: a reader turns the file into text or into a picture, a model answers, and a decoding sets how it writes. Four routes run on the dev set of {{out:route-scoreboard:dev documents}} documents, which are {{out:route-by-class:receipt, dev documents}} receipts and {{out:triage-inbox:dev invoices}} invoices. The 4B route is the chapter 1 route with Qwen3-4B-Instruct-2507 under the grammar from [chapter 3](../03-force-a-valid-schema.md#constrain-decoding-with-a-grammar). It reads every dev document, with RapidOCR {{version:rapidocr}} on receipts and scans, and the text layer through pypdf {{version:pypdf}} on born-digital invoices. The 0.6B route is the same chapter 1 route with the smaller Qwen3-0.6B model. Docling, pinned as docling-slim {{version:docling-slim}}, reads the invoices, and the 4B model answers from its text. The vision model route is [chapter 7's picture route](../07-read-pages-with-a-vision-model.md#what-the-picture-route-decided): Qwen3.5-2B reads a photo of the receipt directly, with no text reader before it. When Docling finds no table on an invoice, the fallback to text lines that [chapter 6](../06-recover-layout-and-tables.md#table-structure) sets out applies to that invoice. Tesseract is not one of the routes; [chapter 5](../05-read-scans-with-ocr.md#character-error-rate) measured it alone. Pins and licenses for the libraries are in [chapter 6](../06-recover-layout-and-tables.md#pin-and-run-offline). In the code the routes carry the names `chapter-1-4b`, `chapter-1-06b`, `docling-4b` and `vlm-2b`, and the prose uses the reader's names for them.

[Example: route-scoreboard](../examples/route-scoreboard.py)

The scoreboard scores every route with the rules of [chapter 2](../02-score-extraction-by-field.md#intervals-over-documents). A reply is valid or not, as [chapter 1](../01-receipt-to-checked-fields.md#score-the-rough-set) set out, and an invalid reply counts wrong on every field. Document accuracy here is the measure [chapter 2](../02-score-extraction-by-field.md#intervals-over-documents) defines. The table holds each route's counts, which the example prints in full. The replies are recordings made on our machine, not live calls, as [chapter 1](../01-receipt-to-checked-fields.md#ask-a-model-for-fields) says.

| Route | Documents | Valid replies | Cut off at the {{out:replay-a-failure:token limit}}-token limit |
| --- | --- | --- | --- |
| 4B route | {{out:route-scoreboard:chapter-1-4b, documents covered}} | {{out:route-scoreboard:chapter-1-4b, valid replies}} of {{out:route-scoreboard:chapter-1-4b, documents covered}} | {{out:route-scoreboard:chapter-1-4b, cut-off replies (stopped at 1,024 tokens)}} of {{out:route-scoreboard:chapter-1-4b, documents covered}} |
| 0.6B route | {{out:route-scoreboard:chapter-1-06b, documents covered}} | {{out:route-scoreboard:chapter-1-06b, valid replies}} of {{out:route-scoreboard:chapter-1-06b, documents covered}} | {{out:route-scoreboard:chapter-1-06b, cut-off replies (stopped at 1,024 tokens)}} of {{out:route-scoreboard:chapter-1-06b, documents covered}} |
| Docling | {{out:route-scoreboard:docling-4b, documents covered}} | {{out:route-scoreboard:docling-4b, valid replies}} of {{out:route-scoreboard:docling-4b, documents covered}} | {{out:route-scoreboard:docling-4b, cut-off replies (stopped at 1,024 tokens)}} of {{out:route-scoreboard:docling-4b, documents covered}} |
| Vision model | {{out:route-scoreboard:vlm-2b, documents covered}} | {{out:route-scoreboard:vlm-2b, valid replies}} of {{out:route-scoreboard:vlm-2b, documents covered}} | {{out:route-scoreboard:vlm-2b, cut-off replies (stopped at 1,024 tokens)}} of {{out:route-scoreboard:vlm-2b, documents covered}} |

The 4B route is the best single route. It covers every dev document, and of the two routes that cover them all it has the higher document accuracy, at {{out:route-scoreboard:chapter-1-4b, document accuracy}}. Every cut-off reply is invalid, so each one counts wrong on every field. The 4B route and Docling were cut off on the same {{out:route-scoreboard:docling-4b, cut-off replies (stopped at 1,024 tokens)}} invoices, and the 0.6B route had {{out:route-scoreboard:chapter-1-06b, cut-off replies (stopped at 1,024 tokens)}} cut-off replies. The vision model had none. [Chapter 1](../01-receipt-to-checked-fields.md#replay-the-cut-off-reply) explains how a cut-off reply is handled in the pipeline.

The 0.6B route is there to test a narrower question: whether a smaller model on the same reader is enough. On these dev documents it is not, and the rest of the chapter keeps the 4B route as the reference. The difference in document accuracy, 0.6B minus 4B, is {{out:route-scoreboard:chapter-1-06b minus chapter-1-4b, document accuracy difference}}, and it gives fewer valid replies, by {{out:route-scoreboard:chapter-1-06b minus chapter-1-4b, validity difference}}. A difference counts as established only where its interval excludes zero, the rule [chapter 2](../02-score-extraction-by-field.md#intervals-over-documents) sets out, and both of these do. The table below gives each paired difference with its interval.

Docling is a different case. On all {{out:route-scoreboard:docling-4b, documents covered}} invoices, Docling minus the 4B route is {{out:route-scoreboard:docling-4b minus chapter-1-4b, document accuracy difference}} in document accuracy, and the two routes are not established as different on it. Restrict the comparison to the {{out:route-scoreboard:docling-4b minus chapter-1-4b, documents valid both ways}} documents where both routes give a valid reply, and the field difference is {{out:route-scoreboard:docling-4b minus chapter-1-4b, field accuracy difference on documents valid both ways}}. On the documents that both routes parse, the 4B route gets more of the fields right. On the whole set, the scoreboard shows no established difference.

| Comparison, dev | Measure | Difference | 95% interval | Documents |
| --- | --- | --- | --- | --- |
| 0.6B route minus 4B route | validity | {{out:route-scoreboard:chapter-1-06b minus chapter-1-4b, validity difference}} | {{out:route-scoreboard:chapter-1-06b minus chapter-1-4b, validity difference, 95% interval low}} to {{out:route-scoreboard:chapter-1-06b minus chapter-1-4b, validity difference, 95% interval high}} | {{out:route-scoreboard:chapter-1-4b, documents covered}} |
| 0.6B route minus 4B route | document accuracy | {{out:route-scoreboard:chapter-1-06b minus chapter-1-4b, document accuracy difference}} | {{out:route-scoreboard:chapter-1-06b minus chapter-1-4b, document accuracy difference, 95% interval low}} to {{out:route-scoreboard:chapter-1-06b minus chapter-1-4b, document accuracy difference, 95% interval high}} | {{out:route-scoreboard:chapter-1-4b, documents covered}} |
| Docling minus 4B route | document accuracy | {{out:route-scoreboard:docling-4b minus chapter-1-4b, document accuracy difference}} | {{out:route-scoreboard:docling-4b minus chapter-1-4b, document accuracy difference, 95% interval low}} to {{out:route-scoreboard:docling-4b minus chapter-1-4b, document accuracy difference, 95% interval high}} | {{out:route-scoreboard:docling-4b, documents covered}} |
| Docling minus 4B route | field accuracy, documents valid both ways | {{out:route-scoreboard:docling-4b minus chapter-1-4b, field accuracy difference on documents valid both ways}} | {{out:route-scoreboard:docling-4b minus chapter-1-4b, field accuracy difference on documents valid both ways, 95% interval low}} to {{out:route-scoreboard:docling-4b minus chapter-1-4b, field accuracy difference on documents valid both ways, 95% interval high}} | {{out:route-scoreboard:docling-4b minus chapter-1-4b, documents valid both ways}} |

## Winners by field and class {#winners-by-field-and-class}

Pairing by document is what lets a class be judged on its own: both routes score the same documents, and each difference is taken over those documents. Each class gets its own lines, with the count of documents beside them. The paired intervals in the scoreboard name a winner where they exclude zero, for validity, for document accuracy, and for fields on the documents both routes parse validly. The per-field counts in the class example are descriptive: each field's right count sits beside the number of documents, and no field gets a winner from them.

[Example: route-by-class](../examples/route-by-class.py)

On receipts, the vision model beats the 4B route on document accuracy, by {{out:route-scoreboard:receipt, vlm-2b minus chapter-1-4b, document accuracy difference}}, and that difference is established.

The lead is in valid replies, not in reading fields. The validity difference is {{out:route-scoreboard:vlm-2b minus chapter-1-4b, validity difference}}, and the field difference on the {{out:route-scoreboard:vlm-2b minus chapter-1-4b, documents valid both ways}} documents that both routes read validly is {{out:route-scoreboard:vlm-2b minus chapter-1-4b, field accuracy difference on documents valid both ways}}. The class table gives both intervals.

The vision route changes the model as well as the input, so this compares route and model together, as [chapter 7](../07-read-pages-with-a-vision-model.md#what-the-picture-route-decided) found. The 0.6B route is behind the 4B route on receipts too, by {{out:route-scoreboard:receipt, chapter-1-06b minus chapter-1-4b, document accuracy difference}}.

On born-digital invoices, the 4B route leads Docling. Docling minus the 4B route is {{out:route-scoreboard:born-digital, docling-4b minus chapter-1-4b, document accuracy difference}}. That lead is established, but it is a small difference that a larger set could move.

The 0.6B route is far behind on these invoices, at {{out:route-scoreboard:born-digital, chapter-1-06b minus chapter-1-4b, document accuracy difference}}, and it is the weakest route here. Of its replies on these invoices, {{out:route-by-class:born-digital, chapter-1-06b, cut-off replies}} were cut off at the token limit.

On invoice images, the 4B route and Docling are not separated. Docling minus the 4B route is {{out:route-scoreboard:scan, docling-4b minus chapter-1-4b, document accuracy difference}}, and its interval includes zero.

Triage sent every scanned and photographed invoice to the image-only route: {{out:triage-inbox:scanned documents triaged image only}} scanned, and {{out:triage-inbox:photo documents triaged image only}} photographed.

The 0.6B route is behind, at {{out:route-scoreboard:scan, chapter-1-06b minus chapter-1-4b, document accuracy difference}}. Both the 4B route and Docling cut off many replies on invoice images: {{out:route-by-class:scan, chapter-1-4b, cut-off replies}} for the 4B route, and {{out:route-by-class:scan, docling-4b, cut-off replies}} for Docling.

| Class and comparison | Measure | Difference | 95% interval | Documents |
| --- | --- | --- | --- | --- |
| Receipts, vision model minus 4B route | validity | {{out:route-scoreboard:vlm-2b minus chapter-1-4b, validity difference}} | {{out:route-scoreboard:vlm-2b minus chapter-1-4b, validity difference, 95% interval low}} to {{out:route-scoreboard:vlm-2b minus chapter-1-4b, validity difference, 95% interval high}} | {{out:route-scoreboard:vlm-2b, documents covered}} |
| Receipts, vision model minus 4B route | document accuracy | {{out:route-scoreboard:receipt, vlm-2b minus chapter-1-4b, document accuracy difference}} | {{out:route-scoreboard:receipt, vlm-2b minus chapter-1-4b, document accuracy difference, 95% interval low}} to {{out:route-scoreboard:receipt, vlm-2b minus chapter-1-4b, document accuracy difference, 95% interval high}} | {{out:route-by-class:receipt, vlm-2b, documents}} |
| Receipts, vision model minus 4B route | field accuracy, documents valid both ways | {{out:route-scoreboard:vlm-2b minus chapter-1-4b, field accuracy difference on documents valid both ways}} | {{out:route-scoreboard:vlm-2b minus chapter-1-4b, field accuracy difference on documents valid both ways, 95% interval low}} to {{out:route-scoreboard:vlm-2b minus chapter-1-4b, field accuracy difference on documents valid both ways, 95% interval high}} | {{out:route-scoreboard:vlm-2b minus chapter-1-4b, documents valid both ways}} |
| Receipts, 0.6B route minus 4B route | document accuracy | {{out:route-scoreboard:receipt, chapter-1-06b minus chapter-1-4b, document accuracy difference}} | {{out:route-scoreboard:receipt, chapter-1-06b minus chapter-1-4b, document accuracy difference, 95% interval low}} to {{out:route-scoreboard:receipt, chapter-1-06b minus chapter-1-4b, document accuracy difference, 95% interval high}} | {{out:route-by-class:receipt, chapter-1-06b, documents}} |
| Born-digital, Docling minus 4B route | document accuracy | {{out:route-scoreboard:born-digital, docling-4b minus chapter-1-4b, document accuracy difference}} | {{out:route-scoreboard:born-digital, docling-4b minus chapter-1-4b, document accuracy difference, 95% interval low}} to {{out:route-scoreboard:born-digital, docling-4b minus chapter-1-4b, document accuracy difference, 95% interval high}} | {{out:route-by-class:born-digital, docling-4b, documents}} |
| Born-digital, 0.6B route minus 4B route | document accuracy | {{out:route-scoreboard:born-digital, chapter-1-06b minus chapter-1-4b, document accuracy difference}} | {{out:route-scoreboard:born-digital, chapter-1-06b minus chapter-1-4b, document accuracy difference, 95% interval low}} to {{out:route-scoreboard:born-digital, chapter-1-06b minus chapter-1-4b, document accuracy difference, 95% interval high}} | {{out:route-by-class:born-digital, chapter-1-06b, documents}} |
| Invoice images, Docling minus 4B route | document accuracy | {{out:route-scoreboard:scan, docling-4b minus chapter-1-4b, document accuracy difference}} | {{out:route-scoreboard:scan, docling-4b minus chapter-1-4b, document accuracy difference, 95% interval low}} to {{out:route-scoreboard:scan, docling-4b minus chapter-1-4b, document accuracy difference, 95% interval high}} | {{out:route-by-class:scan, docling-4b, documents}} |
| Invoice images, 0.6B route minus 4B route | document accuracy | {{out:route-scoreboard:scan, chapter-1-06b minus chapter-1-4b, document accuracy difference}} | {{out:route-scoreboard:scan, chapter-1-06b minus chapter-1-4b, document accuracy difference, 95% interval low}} to {{out:route-scoreboard:scan, chapter-1-06b minus chapter-1-4b, document accuracy difference, 95% interval high}} | {{out:route-by-class:scan, chapter-1-06b, documents}} |

On the dev set, then, the 4B route has the higher mean on invoice images, though its lead over Docling is not established. The [router's rule](#route-with-triage) takes the route with the highest mean, so it sends invoice images to the 4B route. That is a choice made under uncertainty. The data do not separate the two routes on invoice images, and the [held-out run](#report-held-out-once) shows what the choice does and does not show.

## Cost per page {#cost-per-page}

This section prices each route in seconds per page, and counts the vision route's image tokens, which [chapter 7](../07-read-pages-with-a-vision-model.md#what-the-picture-route-decided) left for this chapter. The seconds come from a timing pass recorded after the other recordings, on a machine with {{out:seconds-per-page:machine}}. They count model calls only, per page. Reading the file, by OCR or by Docling, is not in the timing pass, so each number is the model's share of a page and not the whole route's cost. The vision route and the 0.6B route were each timed on {{out:seconds-per-page:vlm-2b, receipt, documents timed}} of the {{out:route-by-class:receipt, dev documents}} receipts.

[Example: seconds-per-page](../examples/seconds-per-page.py)

The recordings from earlier chapters hold tokens but no timing pass, and [chapter 7](../07-read-pages-with-a-vision-model.md#what-the-picture-route-decided) notes that their stored seconds were taken while other jobs ran on the same machine. This section therefore uses only the timing pass. Seconds from a loaded machine would overstate the routes by different amounts, and no comparison between them could be trusted.

On receipts, the vision route takes {{out:seconds-per-page:vlm-2b, receipt, median seconds per page}} seconds per page at the median, against {{out:seconds-per-page:chapter-1-4b, receipt, median seconds per page}} for the 4B route. The 0.6B route is faster still, at {{out:seconds-per-page:chapter-1-06b, receipt, median seconds per page}} seconds, and it is the weakest reader on receipts.

On born-digital invoices the 4B route takes {{out:seconds-per-page:chapter-1-4b, born-digital, median seconds per page}} seconds, and Docling takes {{out:seconds-per-page:docling-4b, born-digital, median seconds per page}}. On invoice images the 4B route takes {{out:seconds-per-page:chapter-1-4b, scan, median seconds per page}} and Docling takes {{out:seconds-per-page:docling-4b, scan, median seconds per page}}.

Docling is not established as different from the 4B route on invoice images. Its model calls take a few seconds longer per page, a gap with no interval, and Docling's own reading time is not in the timing pass, so the choice of the 4B route rests on its higher mean and its shorter pipeline, not on a measured speed.

The vision route's prompt is the picture plus text. Its receipts send a median of {{out:seconds-per-page:vlm-2b, receipt, median image tokens per page}} image tokens, beside a median of {{out:seconds-per-page:vlm-2b, receipt, median prompt tokens per page}} text prompt tokens. The 4B route's receipts carry {{out:seconds-per-page:chapter-1-4b, receipt, median prompt tokens per page}} text prompt tokens and no image, so the two prompts cannot be compared by their text alone.

The router sends receipts to the vision route and invoices to the 4B route. Its dev-weighted mean is {{out:seconds-per-page:router, dev-weighted mean seconds per page, over 100 documents}} seconds per page over the dev documents.

[Example: route-accuracy-by-seconds](../examples/route-accuracy-by-seconds.py)

![Dots of dev document accuracy against median seconds per page, one per route and class](../examples/figures/route-accuracy-by-seconds.svg "Document accuracy against median seconds per page, one point per route and class, with the documents timed beside each median")

{{fig:route-accuracy-by-seconds}} places each route and class at its dev document accuracy and its median seconds per page, with the documents timed beside each median. The router's routes are in the accent color, so the choices can be read off the figure.

The receipt gain costs the vision route {{out:seconds-per-page:vlm-2b, receipt, median seconds per page}} seconds per page against {{out:seconds-per-page:chapter-1-4b, receipt, median seconds per page}} for the 4B route. That is the price of the receipt choice. On held-out, the [held-out run](#report-held-out-once) shows that the router's lead is in validity, not in fields, so the extra seconds buy validity and no measured gain in fields. For [chapter 11](../11-retrieve-page-images.md) to weigh, extraction's cost per page on the dev set is the router's dev-weighted mean of {{out:seconds-per-page:router, dev-weighted mean seconds per page, over 100 documents}} seconds per page of model time; reading the file comes on top.

## Route with triage {#route-with-triage}

A router is the part of a system that looks at each input, such as a message or a document, and sends it to one of several handlers: a model, a processing pipeline, a team or a person. This chapter's router is a rule that reads a document's class and sends the document to one route. For each document it looks up the route for that class and keeps that route's reply, so every document gets exactly one reply. The rule here comes straight from the dev scores: for each class, take the route with the highest mean document accuracy on that class's dev documents, and where two routes tie, take the one listed first. A route is a candidate for a class only if it covers every document of that class. Docling reads invoices alone, so it is never a candidate for receipts, and the vision model is a candidate for receipts alone. On dev, that gives the vision model for receipts, and the 4B route for born-digital and invoice images. The [comparison by class](#winners-by-field-and-class) found the receipt result to be established. The invoice-image result is the one the router takes on a higher mean alone.

The rule takes the mean, not the paired interval, because a router has to name one route for each class, and a class with no established winner still needs one. Where the interval does not separate the routes, the rule takes the higher mean and says so. The held-out run is the only test of that choice in this chapter, and the router's result there is reported with the same care as any other.

The examples take each document's class from the labels in the example data, not from a detector. A production router needs a detector for the class, and that detector is the part this chapter does not build. [Chapter 4](../04-read-born-digital-pdf.md#triage-the-inbox) is the place to start, because a born-digital invoice carries a text layer that a reader can check before any model runs. Receipts and invoice images are all page images, and telling them apart is a separate job.

The router's review step is the queue from [chapter 8](../08-check-values-against-the-page.md#a-review-queue). The queue combines the search of the page with the model's token probabilities, and it sends a document to a person when a field's signal passes a cut, or when a sum rule flags it. The queue reads the logprobs of the 4B route's receipt replies, so it covers receipts only. The held-out run below applies the queue at a cut read from dev.

## Report the held-out set once {#report-held-out-once}

A held-out set, also called a test split, is the part of a dataset kept out of training and every tuning decision, then scored once at the end. Because nothing was chosen on it, its score fairly estimates performance on new data. In this book it is a share of the documents: no rule or cut is set on it, and it is read only for the book's final check. It holds {{out:held-out-once:held-out documents}} documents in the same proportions as dev: {{out:held-out-once:held-out documents, receipt}} receipts, {{out:held-out-once:held-out documents, born-digital}} born-digital invoices and {{out:held-out-once:held-out documents, scan}} scans. The rule and the cut are read from dev and were not changed after held-out was seen.

[Example: held-out-once](../examples/held-out-once.py)

This example ran twice. The first run read the single route and the queue on held-out and fell back to the single route for receipts, so it tested no router. The vision model was then recorded on the {{out:held-out-once:held-out documents, receipt}} held-out receipts, the fallback became a stop, and the example ran again. The rule and the cut did not change, so held-out was read twice, and the second run is the one reported here.

The router runs each class on its dev route: the vision model on the {{out:held-out-once:held-out documents, receipt}} receipts, and the 4B route on the invoices. The router and the single route each cover all {{out:held-out-once:router, documents covered}} documents, and the single route, the 4B route, reads the same held-out receipt replies that the queue reads.

The router has {{out:held-out-once:router, valid replies}} valid replies, against {{out:held-out-once:single route, valid replies}} for the single route. Its document accuracy is higher by {{out:held-out-once:router minus single route, document accuracy difference}}, and that difference is established.

The lead is in validity, not in fields: on the {{out:held-out-once:router minus single route, documents valid both ways}} documents valid both ways, the field difference includes zero, as it does on dev.

This is the router with the true class of every document. A detector that misclassifies documents would do worse, and this run does not measure by how much. On the invoices the two runs are the same route, so the whole difference comes from the receipts.

| Measure, held-out | Difference | 95% interval | Documents |
| --- | --- | --- | --- |
| Valid replies, router minus single route | {{out:held-out-once:router minus single route, validity difference}} | {{out:held-out-once:router minus single route, validity difference, 95% interval low}} to {{out:held-out-once:router minus single route, validity difference, 95% interval high}} | {{out:held-out-once:single route, documents covered}} |
| Document accuracy, router minus single route | {{out:held-out-once:router minus single route, document accuracy difference}} | {{out:held-out-once:router minus single route, 95% interval low}} to {{out:held-out-once:router minus single route, 95% interval high}} | {{out:held-out-once:single route, documents covered}} |
| Field accuracy, documents valid both ways, router minus single route | {{out:held-out-once:router minus single route, field accuracy difference on documents valid both ways}} | {{out:held-out-once:router minus single route, field accuracy difference on documents valid both ways, 95% interval low}} to {{out:held-out-once:router minus single route, field accuracy difference on documents valid both ways, 95% interval high}} | {{out:held-out-once:router minus single route, documents valid both ways}} |

The queue can run on held-out, but only on receipts, and only on the 4B route. The vision model's receipts have no logprobs, so the queue reads the 4B receipts as its own result, apart from the router. It runs on {{out:held-out-once:queue, receipts with logprobs, queue runs here}} receipts, the only held-out documents with logprobs, and not on the {{out:held-out-once:queue, invoices, queue not run (no logprobs)}} invoices, which have none.

The dev cut is the highest grid cut that catches at least {{out:held-out-once:dev cut target, wrong fields caught}} of the wrong fields on dev, and it is {{out:held-out-once:dev cut, nats (chosen on dev)}} nats. That cut sits near the bottom of the grid that the example searched, so the queue sends a receipt whenever any field carries even a little surprisal.

The queue sends almost every held-out receipt, and the cut is only half the reason. Of the {{out:held-out-once:receipts sent to a person}} receipts sent, {{out:held-out-once:receipts, invalid replies sent whole}} are invalid replies. Those go to a person whole at any cut, because an invalid reply has no fields for the queue to score. The other {{out:held-out-once:valid receipts sent at the cut}} are valid receipts sent at the cut.

On the valid receipts, {{out:held-out-once:wrong scalar fields on valid receipts}} scalar fields are wrong. These are the fields that hold one value, not the line items. The queue catches {{out:held-out-once:wrong fields caught by the queue}} of them and misses {{out:held-out-once:wrong fields missed by the queue}} (not sent by its own signal or a sum rule); some missed fields sit in receipts that a person reads anyway.

The number a reader should weigh is the receipts that pass unread with a wrong field. Without the queue, {{out:held-out-once:receipts with a wrong field, single route, no queue}} receipts have a wrong field on the 4B route, and with it {{out:held-out-once:receipts with a wrong field passing the queue unsent}} do.

The queue minus no queue difference is {{out:held-out-once:queue minus no queue, receipts with a wrong field passing}}, with an interval from {{out:held-out-once:queue minus no queue, 95% interval low}} to {{out:held-out-once:queue minus no queue, 95% interval high}}. Its price is the count of documents it sends to a person.

A random pick of the same {{out:held-out-once:receipts sent to a person}} receipts would leave {{out:held-out-once:receipts with a wrong field left unsent by a random pick of the same size (expected)}} unsent, as many as the queue does. So on held-out the queue's effect comes from how many receipts it sends, not from its ranking. Invalid replies go to a person at any cut, and the outcome counts line items, which the queue does not score.

| Queue measure, held-out receipts | Count |
| --- | --- |
| Receipts sent to a person | {{out:held-out-once:receipts sent to a person}} |
| Invalid replies sent whole | {{out:held-out-once:receipts, invalid replies sent whole}} |
| Valid receipts sent at the cut | {{out:held-out-once:valid receipts sent at the cut}} |
| Wrong scalar fields on valid receipts | {{out:held-out-once:wrong scalar fields on valid receipts}} |
| Wrong fields caught by the queue | {{out:held-out-once:wrong fields caught by the queue}} |
| Wrong fields missed by the queue | {{out:held-out-once:wrong fields missed by the queue}} |
| Receipts with a wrong field, no queue | {{out:held-out-once:receipts with a wrong field, single route, no queue}} |
| Receipts with a wrong field passing the queue unsent | {{out:held-out-once:receipts with a wrong field passing the queue unsent}} |
| Receipts with a wrong field left unsent by a random pick of the same size (expected) | {{out:held-out-once:receipts with a wrong field left unsent by a random pick of the same size (expected)}} |

## What routing decided {#what-routing-decided}

The four points below each come from a section above, and none rests on a number that the chapter does not print. The held-out run is where a router meets documents it was not picked on, so the last point is the one a reader should check first.

- The router takes one route per class, from dev means: the vision model for receipts, and the 4B route for born-digital and invoice images.
- The receipt choice rests on valid replies, not on fields. The lead is in validity, and the fields on the documents both routes read validly do not separate them.
- The invoice-image choice rests on a higher mean alone. Docling is not established as different from the 4B route there.
- On held-out the queue does no better than a random pick of the same size, so its effect comes from how many receipts it sends.

The held-out run is one sample of {{out:held-out-once:held-out documents}} documents, so its intervals are as wide as that sample allows. Running the same recordings again would not test the router again. Only new held-out documents would.

**Working rule:** Report a router on held-out only after every route it names has been recorded on held-out, and beside the single route with its paired interval. Where a route it names has no recording there, report the single route as the held-out result, and the router's dev rule as untested. Run a queue at a cut chosen on dev, count the documents it sends to a person beside the wrong fields it catches, and compare it against a random pick of the same size. When the cut sends nearly every document, the queue is not a review step, and it needs a higher cut or a second signal before anyone relies on it.

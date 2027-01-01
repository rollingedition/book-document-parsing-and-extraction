---
chapter_id: read-pages-with-a-vision-model
---

# Read pages with a small vision-language model

A photo of a receipt can go straight to a model that looks at the picture and writes the fields, with no text layer and no OCR step between them. The finance desk's other road is the OCR route that [chapter 1](../01-receipt-to-checked-fields.md#read-a-receipt-with-ocr) built: OCR reads the printed words, and a text model fills the fields from them, and [chapter 5](../05-read-scans-with-ocr.md) shows how right that text is. The desk is weighing the picture route against it, asking whether the picture route is more right and at what cost a page. This chapter tries the picture route on the same receipts. The chapter puts three questions to the model, in the order the sections answer them: how often its reply breaks the schema, how often it writes an amount the receipt doesn't print, and which fields it gets right. Seconds and image tokens belong to [chapter 9](../09-choose-a-route.md), because the recordings here don't measure them. A vision model can also parse invoice pages, so the chapter starts with that half.

Two models do the work, in two jobs. Used as a parser, a vision model turns a page into a structured description of its elements. Used as an extractor, it takes a receipt's image and writes the receipt's fields. Both are recorded here rather than run, so the examples read the replies that each model gave under the settings in its manifest, and no example loads a model.

## Parse invoice pages with a vision model {#a-vision-model-as-parser}

granite-docling reads a page image and writes what it finds in a format called DocTags, so [chapter 4's unit tests](../04-read-born-digital-pdf.md#unit-tests-for-parsed-pages) can run on what it saw. DocTags is a markup format that records the elements of a page, such as paragraphs and tables, each with its content and its location. It was introduced in the [SmolDocling paper](https://arxiv.org/abs/2503.11576) as what a vision-language model writes when it converts a page image. The parser is granite-docling-258M, at revision `cfc93c2fafd4b19bc7ea2f4206d4579d0ab9de6a` under the Apache-2.0 license. It builds on the Idefics3 architecture, with a SigLIP2 vision encoder and a 165-million-parameter Granite language model. The [model card](https://huggingface.co/ibm-granite/granite-docling-258M) gives the architecture. The recording holds DocTags for {{out:granite-docling-one-page:granite-docling pages parsed}} dev invoice pages, one page for each of {{out:granite-docling-one-page:documents with a recorded page}} invoices.

Each page's DocTags become a [DoclingDocument](../06-recover-layout-and-tables.md#the-docling-document) without a page image, and the Markdown exported from it goes through chapter 4's four tests. The recording holds {{out:granite-docling-one-page:recorded pages, born-digital}} born-digital, {{out:granite-docling-one-page:recorded pages, scanned}} scanned and {{out:granite-docling-one-page:recorded pages, photo}} photographed pages.

The tests run only on the invoices that are one page long, {{out:granite-docling-one-page:one-page documents tested}} of them, because for those the recorded page is the whole invoice. They are {{out:granite-docling-one-page:one-page documents tested, born-digital}} born-digital, {{out:granite-docling-one-page:one-page documents tested, scanned}} scanned and {{out:granite-docling-one-page:one-page documents tested, photo}} photographed.

The other {{out:granite-docling-one-page:documents with more than one page, not tested}} invoices have pages that the recording doesn't hold, so they count only in the marker lines. Chapters 4 and 6 tested born-digital invoices only, so their figures don't compare directly with these. For scans, the comparison to make is with [chapter 5's OCR route](../05-read-scans-with-ocr.md#character-error-rate).

[Example: granite-docling-one-page](../examples/granite-docling-one-page.py)

The parser's text misses the invoice number on {{out:granite-docling-one-page:invoice numbers missing, scanned}} scanned and {{out:granite-docling-one-page:invoice numbers missing, photo}} photographed pages, and on {{out:granite-docling-one-page:invoice numbers missing, born-digital}} born-digital pages.

Presence needs the invoice number among its three names, so it fails only on those pages, and it passes on {{out:granite-docling-one-page:presence}}. The parser drops more than the number. On the same pages the invoice date is missing too, at {{out:granite-docling-one-page:invoice dates missing from the text}}, so the metadata block goes as a whole.

What a reader does with this: on a scanned or photographed page, read the invoice number from the page, not from the parser's output. [Chapter 8's check](../08-check-values-against-the-page.md#find-each-value-on-the-page) finds each value on the page before you trust it. Born-digital pages carry a text layer, which chapter 4's route reads. This is a result for the documents tested, not for the parser in general.

The sample holds one planted page. The planted marker kinds come from [chapter 4's hidden text](../04-read-born-digital-pdf.md#hidden-text), and the test counts each kind on its own over the pages whose text layer holds it, as [chapter 6](../06-recover-layout-and-tables.md#where-layout-helps) does. Only {{out:granite-docling-one-page:text layer holds marker kind 1}} holds planted text, so each kind is one observation. The parser keeps {{out:granite-docling-one-page:planted marker kinds the parser keeps}} kinds on that page.

A parser that starts from the picture has no way to keep text the picture doesn't draw. Kinds 1, 3 and 4 are white, clipped off the page or under an image, so the picture never shows them. Kind 2 is 1-point black text. The page draws it, but at this resolution it is [faint, not invisible](../04-read-born-digital-pdf.md#hidden-text).

The table test finds table rows for {{out:granite-docling-one-page:table rows}}, and {{out:granite-docling-one-page:documents with no table row}} of the {{out:granite-docling-one-page:one-page documents tested}} invoices tested have no table row at all.

## Set up a vision extractor {#a-vision-model-as-extractor}

The extractor is Qwen3.5-2B, quantized to Q4_K_M with an F16 vision projector, from `unsloth/Qwen3.5-2B-GGUF` at revision `f6d5376b`. Its license is Apache-2.0. Each call sends the receipt image and the receipt schema together. The schema is the one [chapter 3](../03-force-a-valid-schema.md#constrain-decoding-with-a-grammar) turned into a grammar, and the grammar applies in the same call as the image. An image larger than 960 pixels on its longer side is shrunk to 960 before it goes in, and the context is set to 4,096 tokens. The stored receipts are already at most 960 pixels, and the OCR route reads the same images.

The extractor gets the OCR route's receipt prompt and grammar, and the receipt's image instead of its text. Two other things differ. The model is a 2B Qwen3.5 where the OCR route uses a 4B Qwen3, and the vision prompt has a `/no_think` line put before it. The model card says Qwen3.5 doesn't officially support that soft switch, so the line is probably inert.

The recording carries no token probabilities. Its manifest has logprobs off, so no reply in it has them, and [chapter 8's field confidence](../08-check-values-against-the-page.md#a-confidence-for-each-field) can't be built for this route from this recording.

The recording holds one reply for each of {{out:vlm-direct-receipts:vision replies}} dev receipts, which is every dev receipt. The examples use the same receipts on both routes, so the two are compared on the same documents.

## Count a vision model's failures {#count-a-vision-models-failures}

Chapter 3 sorted a free reply's failures into three kinds: [cut off at the token limit](../03-force-a-valid-schema.md#count-free-output-failures), not valid JSON, and broken on a rule for one field. A grammar removes the second kind but not the first, because [a grammar does not stop a reply at the token limit](../03-force-a-valid-schema.md#what-a-constraint-cannot-fix). This section adds a fourth failure: an amount that the reply writes where the receipt prints none.

Counting the three kinds in the vision route's replies comes first, with the pydantic message for each reply that breaks a rule.

[Example: vlm-direct-receipts](../examples/vlm-direct-receipts.py)

Almost every reply is valid: {{out:vlm-direct-receipts:valid replies}} of the replies are. All {{out:vlm-direct-receipts:replies that stopped}} stopped before the token limit, so none was cut off, and none failed to parse.

The other replies break a rule. {{out:vlm-direct-receipts:failed on a rule}} do: {{out:vlm-direct-receipts:rule broken on cash_paid, receipts}} on `cash_paid` and {{out:vlm-direct-receipts:rule broken on discount, receipts}} on `discount`. The messages, in the order printed, are a discount of `-40.00%`, an empty `cash_paid`, and a `cash_paid` that is a sentence saying the receipt doesn't state the amount.

A valid reply can hide a failure. The next check reads every reply that parses as JSON, including one that breaks a rule. It counts only strings that the money validator reads, so a rule-broken string such as `-40.00%` is left out. It counts each money field that the truth leaves empty and each line amount that no printed line of the truth has.

[Example: invented-amounts](../examples/invented-amounts.py)

Each such amount is split by CORD's word annotations into three groups. The first is a total copied into an empty field, which is [chapter 2's extra subtotal](../02-score-extraction-by-field.md#missing-wrong-and-extra). The second is an amount printed elsewhere on the receipt, such as a unit price. The third is an amount printed nowhere, and "invented" means that third group. Together the three are chapter 2's "extra" values. On the vision route, {{out:invented-amounts:vision, amounts the truth lacks}} amounts are extra, and {{out:invented-amounts:vision, copied total}} of them are totals copied into an empty field. The printed-nowhere group holds {{out:invented-amounts:vision, printed nowhere}} amounts, on {{out:invented-amounts:vision, receipts with an amount printed nowhere}} receipts, and each is a zero: a value written into a field the receipt leaves blank, the `change` field on three receipts, the `service_charge` field on one, and one zero line amount.

The check is a numeric match against CORD's words, and CORD doesn't annotate every word. So an amount in the printed-nowhere group may be printed on a part of the receipt the annotation left out, and a small number can match a word by chance. The OCR route's extra amounts are {{out:invented-amounts:OCR route, amounts the truth lacks}}, of which {{out:invented-amounts:OCR route, copied total}} are copied totals. Its printed-nowhere amount is a `6500` line amount on {{out:invented-amounts:OCR route, receipts printed nowhere}}.

## Compare it with the OCR route field by field {#against-the-ocr-route}

The OCR route is the one that [chapter 1](../01-receipt-to-checked-fields.md#read-a-receipt-with-ocr) built and [chapter 5](../05-read-scans-with-ocr.md#character-error-rate) measured. RapidOCR, pinned in [chapter 1](../01-receipt-to-checked-fields.md#the-rough-pipeline), reads the receipt's text. The [4B model](../01-receipt-to-checked-fields.md#ask-a-model-for-fields) writes the fields under the same grammar. Chapter 5's character error rate is the OCR route's error, and this section doesn't restate it.

The comparison runs in two levels, as [chapter 2](../02-score-extraction-by-field.md#attribute-errors-to-a-stage) does: the replies' validity first, then each field on the receipts that both routes get valid. An invalid reply counts as [wrong on every field](../02-score-extraction-by-field.md#what-scoring-decided), which is why the fields are compared only on the receipts both routes get valid. Each difference is paired by receipt and given an [interval over documents](../02-score-extraction-by-field.md#intervals-over-documents).

[Example: vision-against-ocr-fields](../examples/vision-against-ocr-fields.py)

The vision route gives more valid replies, and no field difference is established on the replies both routes get valid. The vision route has {{out:vision-against-ocr-fields:vision valid replies}} valid replies and the OCR route {{out:vision-against-ocr-fields:OCR route valid replies}}.

Paired by receipt, the difference in validity is {{out:vision-against-ocr-fields:valid replies, vision minus OCR route, mean}}, with a 95% interval from {{out:vision-against-ocr-fields:valid replies, vision minus OCR route, 95% interval low}} to {{out:vision-against-ocr-fields:valid replies, vision minus OCR route, 95% interval high}}. The interval excludes zero, so that difference is established.

The OCR route's {{out:vision-against-ocr-fields:OCR route invalid replies}} invalid replies all break a rule, and {{out:vision-against-ocr-fields:OCR route invalid, rule broken on discount}} of them break `discount`.

The rest break `total` on {{out:vision-against-ocr-fields:OCR route invalid, rule broken on total}}, `tax` on {{out:vision-against-ocr-fields:OCR route invalid, rule broken on tax}} and `cash_paid` on {{out:vision-against-ocr-fields:OCR route invalid, rule broken on cash_paid}}. The discount breaks are a percentage or a rate where the schema requires an amount, such as `-40.000%` or `PB1 10% 1,500`. The total breaks are stray characters or a space inside the number, such as `000'8` and `20 000`. These are the characters that [chapter 5 shows money breaks](../05-read-scans-with-ocr.md#the-characters-money-breaks). The picture route never reads them as text, and that accounts for most of its lead in valid replies.

On the {{out:vision-against-ocr-fields:receipts valid on both routes}} receipts that both routes get valid, no field's interval excludes zero. The total has the largest mean, {{out:vision-against-ocr-fields:total, vision minus OCR route, mean}}, with an interval from {{out:vision-against-ocr-fields:total, 95% interval low}} to {{out:vision-against-ocr-fields:total, 95% interval high}}, so its difference is not established.

The line items are where the merged-items problem of [chapter 1](../01-receipt-to-checked-fields.md#what-the-rough-pipeline-gets-wrong) shows, so the example prints two receipts. On `rcp-dev-0007` the OCR route makes the club-card line a second item, and its line item F1 is {{out:vision-against-ocr-fields:rcp-dev-0007, OCR route, line item F1}}. The vision route folds that line into the item's description, as "Choco Devil CP 360 Club Card". The line is CORD's `menu.discountprice`, so the description isn't copied as printed. The matcher's 0.5 similarity threshold accepts it, and the F1 is {{out:vision-against-ocr-fields:rcp-dev-0007, vision, line item F1}}. The F1 hides the merge, so read the item list. On `rcp-dev-0017` neither route lists an extra item, both give one item, and the F1 is {{out:vision-against-ocr-fields:rcp-dev-0017, vision, line item F1}} on the vision route and {{out:vision-against-ocr-fields:rcp-dev-0017, OCR route, line item F1}} on the OCR route.

We recommend the picture route for receipts like these when the OCR route's replies break amount rules, as they do here. On the replies both routes get valid, neither is better on this sample, so the choice turns on what else you need. Choose the OCR route when you need a field confidence, because this recording has none for the picture route. The price per page is [chapter 9's](../09-choose-a-route.md#cost-per-page), not this chapter's. The comparison is route plus model, a 2B Qwen3.5 against a 4B Qwen3, so a difference here can't be put down to the picture alone.

## Tokens the recordings count {#seconds-and-tokens-per-page}

The recordings store tokens and no timing pass. Their stored seconds were taken while other jobs ran on the same machine, so the cost per page is left to [chapter 9's cost per page](../09-choose-a-route.md#cost-per-page).

The counts below are text tokens only. Image tokens are the units that a vision-language model turns a picture into, so that it can process the picture alongside text. Like text tokens, they count toward the length of the prompt. Here the model's processor makes them from the receipt's picture before the text is read, and the recordings don't count them, so the vision prompt's count leaves the image out.

[Example: tokens-per-receipt-page](../examples/tokens-per-receipt-page.py)

On the vision route, the prompt is {{out:tokens-per-receipt-page:vision, prompt text tokens, mean}} text tokens a receipt on average, and the replies average {{out:tokens-per-receipt-page:vision, completion tokens, mean}} tokens, with the longest at {{out:tokens-per-receipt-page:vision, completion tokens, highest}}.

The OCR route's prompt averages {{out:tokens-per-receipt-page:OCR route, prompt text tokens, mean}} text tokens, because the recognized text goes into it, and its replies average {{out:tokens-per-receipt-page:OCR route, completion tokens, mean}} tokens. The completion counts show replies of about the same length on both routes, and they hold no image, so they are the one figure here that compares directly.

## What the picture route decided {#what-the-picture-route-decided}

- **The parser's output** goes through chapter 4's tests as Markdown, and those tests cover only the one-page invoices tested, of all three page classes.
- **The marker result rests on one planted page**, so each kind is one observation, not a rate.
- **The routes are compared in two levels**: validity first, then each field on the receipts both routes get valid. No field difference is established on those receipts.
- **"Invented" means printed nowhere** among the receipt's annotated words. A printed amount in the wrong field is counted apart, and most of the vision route's extra amounts are totals copied into an empty field.
- **The recorded prompt counts are text tokens only.** The image's tokens are not in them, and the cost per page is [chapter 9's](../09-choose-a-route.md#cost-per-page).
- **This recording gives no field confidence** for the picture route, so [chapter 8's checks](../08-check-values-against-the-page.md) are needed for its output.
- **Working rule:** Before you choose the picture route for a kind of document, run it and the OCR route on the same documents. Compare validity first, then each field with its interval on the documents both routes get valid, and read the line items as printed, because an F1 can accept a merged item. A valid reply is not a checked one: [chapter 8](../08-check-values-against-the-page.md) builds the checks that each route's output needs.

On this sample the picture route gave more valid replies, mostly because the OCR route broke on characters its text read wrongly. On the fields it was a tie. A choice between the routes therefore waits on the checks in chapter 8 and the cost in chapter 9.

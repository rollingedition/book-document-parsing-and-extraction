---
chapter_id: receipt-to-checked-fields
---

# Turn a receipt into checked fields

By the end of this chapter you can run a rough pipeline that has a model fill in every field in its schema, and counts, field by field, how often five of them are right. We build it rough on purpose. The count is the result: it shows which errors the rest of this book has to explain, and which it has to fix.

The problem comes first. Each field office of a public-health nonprofit sends its receipts and supplier invoices to a finance desk. The desk keys each total, tax and date into the ledger by hand. A misread total books the wrong expense, and the ledger gives no hint that it happened. Guessing the fields and booking them unseen is not enough. The desk needs fields it can check against the document, so that a person looks at what the check flags and does not retype everything.

This book follows one fictional nonprofit throughout: **Lentera Kesehatan Komunitas** ("community health lantern"), a public-health nonprofit with field offices in Indonesia. Its finance desk books the expenses those offices incur, from receipts and supplier invoices, and every booking needs a few fields read off the document and checked. Its research desk writes from public documents. Receipts here are real photographs from CORD v2, a public dataset released under CC BY 4.0, and they stand in for field-office expenses. Invoices are generated, and every name on them is made up.

The five fields are `currency`, `subtotal`, `tax`, `total` and `line_items`. An invoice carries more than these, and chapter 2 scores them all, but chapter 1 scores these five. For each document, the values that a person reads off it are the labeled fields, which we call the truth. Every score in this chapter compares a model's fields with the truth.

We run the rough pipeline on {{out:score-rough-set:documents scored}} dev documents: {{out:score-rough-set:receipts}} receipts and {{out:score-rough-set:invoices}} invoices. Dev is the set this book tunes on. The [held-out set](#report-held-out-once) stays unread until the book's one final check.

These are {{out:score-rough-set:documents scored}} replies from one model, at one quantization, with one free prompt, recorded on one CPU type. The scores describe these {{out:score-rough-set:documents scored}} documents. They do not describe the pipeline in general, or the model in general.

## The rough pipeline {#the-rough-pipeline}

For each document, the pipeline answers one question: what do its fields hold? It answers in three steps. An extractor or an [OCR](#detect-rotate-recognize) engine turns the document into text. A model turns that text into a reply. A parser checks the reply against the schema and keeps it only if it fits. Then we compare the fields with the truth.

How the text is read depends on the document. A receipt is a photograph, so the pipeline runs an optical character recognition (OCR) engine on the image. Its OCR engine is RapidOCR {{version:rapidocr}}, under Apache-2.0, which returns text boxes: each one a region it detected, with the text it read in it and a confidence. The pipeline joins the boxes on one row into a line, and the line keeps the lowest confidence of its boxes. The engine runs the PP-OCRv6 small detection and recognition models that ship with the package, so nothing is downloaded.

A [born-digital](#triage-the-inbox) invoice is a PDF with a text layer. A text layer is the text stored in a PDF as characters with positions on the page, and not as part of a picture. A program can read it directly, while a scan without one needs text recognition first. The pipeline reads that text layer with pypdf {{version:pypdf}}, under BSD-3-Clause, and no OCR.

In this book, a route is one way to get fields out of a document, made of three choices: how the page is read, which model answers, and which decoding method controls how the model writes its reply. The rough pipeline has one way of reading per class of document, and both routes end in the same model, with the same free prompt for each document type. A scanned invoice has no text layer, so it goes through the OCR engine, as a receipt does.

The rough pipeline takes each document's class as given, and it trusts a born-digital PDF's text layer without looking at it. Both choices are part of the rough design, and both are what later chapters test.

## Read text from each document {#read-text-from-each-document}

Both readers end with plain text; the next step turns it into fields.

### Read a receipt with OCR {#read-a-receipt-with-ocr}

The first dev receipt, `rcp-dev-0000`, shows what the OCR engine hands the model. Run it and you see the receipt as the model gets it: how many lines the pipeline built from RapidOCR's boxes, how confident the engine was, and the line that carries the truth's total.

[Example: ocr-one-receipt](../examples/ocr-one-receipt.py)

RapidOCR found {{out:ocr-one-receipt:text boxes found}} text boxes, which the pipeline joined into {{out:ocr-one-receipt:lines read}} lines. CORD blurs the store's header and footer to hide personal details, and the engine finds no text there. The model is given these lines, in this order, with no confidences:

```
1 REAL GANACHE 16,500
1 EGG TART 13,000
1 PIZZA TOAST 16,000
TOTAL 45,500
CASH 50,000
CHANGE 4,500
```

RapidOCR read the total exactly as printed, `{{out:ocr-one-receipt:total's line text}}`, on line {{out:ocr-one-receipt:total's line}} of {{out:ocr-one-receipt:lines read}}, and gave that line a confidence of {{out:ocr-one-receipt:total's line confidence}}, the top score on the scale.

Lines below a confidence of 0.8 are the ones this chapter counts as doubtful. We chose 0.8 as an illustration. It is not a standard, and nothing in this chapter tunes it. On this receipt, {{out:ocr-one-receipt:lines below the cut-off of 0.8}} of its {{out:ocr-one-receipt:lines read}} lines fell below it.

Only the lines that the engine returns reach the model. A line it misreads is a wrong total the model cannot correct. Chapter 5, `read-scans-with-ocr`, measures OCR errors on their own.

### Read an invoice's text layer {#read-an-invoice-text-layer}

The first born-digital dev invoice, `inv-dev-0003`, has a text layer, so the pipeline reads it without OCR. pypdf reads page 1, and the example looks for the invoice number in what comes back.

[Example: text-layer-one-invoice](../examples/text-layer-one-invoice.py)

Page 1 yields {{out:text-layer-one-invoice:characters on page 1}} characters across {{out:text-layer-one-invoice:lines on page 1}} lines. The invoice number, `INV-2026-12395-98`, sits on line {{out:text-layer-one-invoice:invoice number's line}}, and the text there reads `Invoice no. INV-2026-12395-98`.

This is the kind of result a text layer gives. The characters in the file are the characters on the page, so the number comes back exactly, with no recognition step that could misread a digit. Some PDFs carry a text layer that differs from what the page shows, and chapter 4, `read-born-digital-pdf`, is about telling those apart. The rough pipeline does not tell them apart. It trusts the layer, and that is one of the weaknesses this chapter lists at the end.

## Ask a model for fields {#ask-a-model-for-fields}

The model reads whatever text the reader produced, and both routes end in it. The model is Qwen3-4B-Instruct-2507, which this chapter calls the 4B model. Its model card gives the license as Apache-2.0, and states that the model supports only non-thinking mode and emits no think block. We run it quantized to `Q4_K_M`, from the GGUF file in `unsloth/Qwen3-4B-Instruct-2507-GGUF` at revision `a06e946b` (a conversion by a third party, not Qwen's own release). The runtime is llama-cpp-python under the [MIT license](https://raw.githubusercontent.com/abetlen/llama-cpp-python/v0.3.38/LICENSE.md), the recording's runtime, at temperature 0 and seed 42; the model has no thinking mode.

The prompt is the book's free prompt, one for receipts and one for invoices. It describes the whole schema in words and asks for a JSON reply, and nothing constrains the output. Free decoding, or unconstrained decoding, is generating text from a language model with no limit on which token it may pick next. A prompt can describe a format, such as JSON, but nothing forces the output to follow it.

Constrained decoding is generating text from a language model while blocking every token that would break a required format, such as a JSON schema. A reply that isn't cut off then has the right form, but its values can still be wrong. The rules of the format are written as a [grammar](#constrain-decoding-with-a-grammar). Chapter 3, `force-a-valid-schema`, adds that constraint. This chapter does not have it.

The schema is one Pydantic model per document type, a `Receipt` and an `Invoice`, sharing the amount and currency types. Pydantic is MIT-licensed. Two rules matter here, one for required fields and one for optional ones.

A required field is one that must hold a value for a record to be valid, such as an invoice's total. In JSON Schema, required means less: the field has to be present, and whether it may be null is a separate rule. This book uses the word in the first sense: a required field must hold a value.

An optional field may hold null instead. Null is the marker for a field that holds no value, written `null` in JSON. Zero and an empty string are values, so null isn't the same as either. In this schema, null means one thing only: the value is not on the document.

Amounts are strings. A validator checks that each one has the shape of a printed amount, and a normalizer later turns it into one form: an integer of rupiah for IDR, rounded half up to whole rupiah, or a two-decimal string for USD and EUR. No amount is ever a float.

The reply is parsed into the Pydantic model for its document type. An invalid reply is output from a language model that fails the required format: it can't be parsed, as JSON for example, or it breaks a rule of the schema it had to follow. A valid reply can still hold wrong values. We count an invalid reply as wrong on every field, and that rule matters for the scores below.

Replaying the first receipt's recorded reply shows the parse and the score on a document the model got right.

[Example: replay-extraction](../examples/replay-extraction.py)

It replays the reply instead of asking the model again, so a reader of this book gets the same reply every time, with no model needed. The recording was made on a machine with four vCPUs, an Intel Xeon at 2.10 GHz, four threads and that same runtime.

The model's {{out:replay-extraction:reply tokens}}-token reply parses, passes the schema and gets all {{out:replay-extraction:fields right}} scored fields right. The printed mismatch count, {{out:replay-extraction:input hash mismatches}}, says the input the model saw is the same input that the recording holds.

One receipt that comes out right says almost nothing about the rest.

### Replay a reply that fails {#replay-the-cut-off-reply}

The chapter's worked failure is an invoice, and a reader should see one. `inv-dev-0003` is the invoice the text-layer section reads, and its reply is one of the {{out:score-rough-set:invoice replies cut off at the token limit}} invoice replies that ran out of tokens. The example replays that reply against its truth.

[Example: replay-a-failure](../examples/replay-a-failure.py)

The reply's `finish_reason` is `{{out:replay-a-failure:finish_reason}}`. The model stopped because it reached the limit, not because it finished. The reply is {{out:replay-a-failure:reply tokens}} tokens, the limit of {{out:replay-a-failure:token limit}}, and the last 60 characters fall inside an item of `line_items`: the item's description is closed, and its quantity has begun. The reply is not valid, so none of the five fields counts as right, and the scorer reports {{out:replay-a-failure:fields right}} of the five fields right.

Why did the reply stop there? The invoice has {{out:replay-a-failure:truth line items}} line items, and the model writes each one in full, with its description, quantity and amounts, before the array can close. An invoice that long needs more JSON than the {{out:replay-a-failure:token limit}}-token limit allows, and the limit is the same for every route this book runs. The reply runs out of room inside the list, so the closing brackets never arrive, and no field can be read from it. The model may have read `currency` and `total` correctly. The scorer cannot tell, because the reply is not JSON. Replaying the recording gives the same result on every run, so a reader can check this paragraph against the output rather than against our word.

This is one concrete cause of the invoice gap, and it is not a wrong answer. A grammar cannot fix it. A grammar only permits tokens that keep a reply valid, and a reply that runs out of tokens stays invalid whatever the grammar says. Chapter 3 keeps the same limit, checks `finish_reason`, and counts the cut-off replies apart from the rest.

## Score the rough set {#score-the-rough-set}

Once the model's replies are in, we score them field by field against the truth. A field is right when its value matches the truth after normalizing both. An amount is compared as a number in the truth's currency, so `Rp 45.500` and `IDR 45,500` agree. If the truth has no value and the reply gives none, the field is right. If the truth has no value and the reply gives one, the field is wrong. An invalid reply is wrong on all five fields. `line_items` counts as right when the number of line items matches, and it says nothing about what the items contain. Chapter 2, `score-extraction-by-field`, scores the items properly.

Scoring all {{out:score-rough-set:documents scored}} documents counts the right answers on each field.

[Example: score-rough-set](../examples/score-rough-set.py)

It finds {{out:score-rough-set:invalid replies}} invalid replies, nearly half. They fail in two ways. {{out:score-rough-set:replies cut off at the token limit}} were cut off at the token limit before the JSON closed, so they are not JSON at all. The other {{out:score-rough-set:complete invalid replies}} ran to the end, and {{out:score-rough-set:complete invalid replies that broke only an unscored field}} of those broke a rule only on a field this chapter does not score. An invalid reply counts as wrong on every field even then, so the per-field counts below mix two kinds of failure: the model gave a wrong answer, or its reply was not in the shape the schema specifies. Chapter 3 counts those two kinds apart.

The chapter does not take the invalid replies out of the field counts. An invalid reply is still a reply the pipeline produced, and in a finance desk's ledger it would still be a booking. Leaving it in the count shows what the desk would have faced.

Each invalid reply is sorted by its cause: the cut-off at the token limit, or the first rule it broke. The table gives the counts by class.

| Cause | Receipts | Invoices |
| --- | --- | --- |
| Cut off at the token limit | {{out:score-rough-set:cut off at the token limit, receipts}} | {{out:score-rough-set:cut off at the token limit, invoices}} |
| Rule broken on `discount` | {{out:score-rough-set:rule broken on discount, receipts}} | {{out:score-rough-set:rule broken on discount, invoices}} |
| Rule broken on `cash_paid` | {{out:score-rough-set:rule broken on cash_paid, receipts}} | {{out:score-rough-set:rule broken on cash_paid, invoices}} |
| Rule broken on `total` | {{out:score-rough-set:rule broken on total, receipts}} | {{out:score-rough-set:rule broken on total, invoices}} |
| Rule broken on `line_items` | {{out:score-rough-set:rule broken on line_items, receipts}} | {{out:score-rough-set:rule broken on line_items, invoices}} |

The cut-off is the cause that matters most for invoices. Every one of the {{out:score-rough-set:invoice replies cut off at the token limit}} cut-off replies is an invoice. The median reply is {{out:score-rough-set:median completion tokens, receipts}} tokens for a receipt and {{out:score-rough-set:median completion tokens, invoices}} for an invoice, against a limit of {{out:replay-a-failure:token limit}}. An invoice's reply is long because it lists every [line item](#match-line-items-one-to-one).

Split by class, the counts show where the rough pipeline fails: invoices.

[Example: rough-field-accuracy](../examples/rough-field-accuracy.py)

| Field | Receipts | Invoices | All {{out:score-rough-set:documents scored}} |
| --- | --- | --- | --- |
| `currency` | {{out:rough-field-accuracy:currency, receipts}} | {{out:rough-field-accuracy:currency, invoices}} | {{out:score-rough-set:currency}} |
| `subtotal` | {{out:rough-field-accuracy:subtotal, receipts}} | {{out:rough-field-accuracy:subtotal, invoices}} | {{out:score-rough-set:subtotal}} |
| `tax` | {{out:rough-field-accuracy:tax, receipts}} | {{out:rough-field-accuracy:tax, invoices}} | {{out:score-rough-set:tax}} |
| `total` | {{out:rough-field-accuracy:total, receipts}} | {{out:rough-field-accuracy:total, invoices}} | {{out:score-rough-set:total}} |
| `line_items` | {{out:rough-field-accuracy:line_items, receipts}} | {{out:rough-field-accuracy:line_items, invoices}} | {{out:score-rough-set:line_items}} |

A reader who wants to check any claim in this chapter can start from the counts in the tables and work back to the example that prints them.

Read the table as counts, not rates with an [interval](#intervals-over-documents). With 20 receipts, one document moves a rate by 5 points. With 10 invoices, one document moves it by 10. Chapter 2's section [intervals over documents](../02-score-extraction-by-field.md#intervals-over-documents) says how wide an interval is on 30 documents, and it is wide.

![Invoice bars are lower than receipt bars on every field](../examples/figures/rough-field-accuracy.svg "Right answers per field, receipts and invoices, with each count on its bar")

{{fig:rough-field-accuracy}} draws each class's share of right answers as a bar, with its count on the bar, so the two classes compare on one scale. Receipts score {{out:rough-field-accuracy:subtotal, receipts}} to {{out:rough-field-accuracy:currency, receipts}} of 20 on every field, and invoices {{out:rough-field-accuracy:currency, invoices}} to {{out:rough-field-accuracy:subtotal, invoices}} of 10. The widest gap is `currency`.

Cut-off replies are one cause of the invoice gap. {{out:score-rough-set:invoice replies cut off at the token limit}} of the {{out:score-rough-set:invoices}} invoice replies ran out at the {{out:replay-a-failure:token limit}}-token limit before their JSON closed, and an invoice with dozens of line items needs more than that. Each one counts as wrong on every field, which accounts for much of the gap. The examples here do not separate the reader, the documents and the layout any further, so we claim no other cause. Later chapters test the readers one at a time.

## What the rough pipeline gets wrong {#what-the-rough-pipeline-gets-wrong}

The rough pipeline has seven weaknesses. Each line gives the evidence this chapter has, or says the point is not measured here, and names the section that addresses it.

- **The intervals are too wide to choose on.** On {{out:score-rough-set:documents scored}} documents, a difference of one or two documents is noise, so no comparison this small can be trusted. Chapter 2's section [intervals over documents](../02-score-extraction-by-field.md#intervals-over-documents) sets out the intervals, and shows which comparisons are paired and so tighter.
- **Some replies are not valid.** {{out:score-rough-set:invalid replies}} of {{out:score-rough-set:documents scored}} replies failed the schema. {{out:score-rough-set:invoice replies cut off at the token limit}} invoice replies ran out at the {{out:replay-a-failure:token limit}}-token limit before the JSON closed. The rest broke a field's rule, most often with a percentage in `discount`. Chapter 3, `force-a-valid-schema`, counts those failures by kind, adds a grammar that stops replies that do not parse at decoding and leaves rule breaks to the validators, and shows that a grammar cannot stop the cut-off replies, which need a token budget and a check on `finish_reason`. See [count free output failures](../03-force-a-valid-schema.md#count-free-output-failures) and [constrain decoding with a grammar](../03-force-a-valid-schema.md#constrain-decoding-with-a-grammar).
- **The text layer is trusted unseen.** `inv-dev-0003`'s layer matched its page, but the pipeline never checked. The pipeline reads a born-digital PDF's layer without checking that it matches the page. Chapter 4's section [what a PDF holds](../04-read-born-digital-pdf.md#what-a-pdf-holds) looks at what a PDF holds, and sorts the inbox into classes before a reader is picked.
- **OCR keeps rows, not columns, so line items can be wrong.** The pipeline joins the engine's boxes into rows by their height on the page and gives the model plain text, so the model has to read a table without its columns. Valid replies for `rcp-dev-0007` and `rcp-dev-0017` list more line items than the receipt has. Chapter 5's section [boxes into lines](../05-read-scans-with-ocr.md#boxes-into-lines) measures how boxes become lines, and chapter 6's section [where layout helps](../06-recover-layout-and-tables.md#where-layout-helps) asks where layout helps.
- **Nothing checks that the lines add up.** The rough pipeline never tests whether the items sum to the subtotal, or the subtotal and tax to the total. That is not measured here. Chapter 8's section [check the arithmetic](../08-check-values-against-the-page.md#check-the-arithmetic) adds those checks.
- **Only one route was tried.** The rough pipeline runs one reader and one model, and this chapter runs the only route it has. Chapter 9's section [routes side by side](../09-choose-a-route.md#routes-side-by-side) sets the routes side by side on dev.
- **The research desk is not served.** Nothing here measures it, because its questions come from public documents, not receipts or invoices. Chapter 10's section [units from parsing](../10-chunk-parsed-documents.md#units-from-parsing) and chapter 11, `retrieve-page-images`, serve them.

Each line above is a claim that the following chapters test. Chapter 2 starts with the first: the intervals, and what they say about the counts in this chapter.

What you can do now is run the rough pipeline, find the line a total came from, and count the fields against the truth. What you cannot yet do is say which stage lost a value. The table does not say whether the OCR engine, the model or the scorer caused a [wrong field](#a-match-rule-for-each-field), and the rest of the book separates those causes.

## What this chapter decided {#what-this-chapter-decided}

The chapter made a few choices that the rest of the book inherits. They are listed here so that a reader can carry them away.

- An invalid reply counts wrong on every field, so a reply the schema rejects is never half right.
- `line_items` is right on count alone, for now. Chapter 2 scores the items themselves.
- Replies are recorded and replayed, at temperature 0, so a reader gets the same reply without running a model.
- Replies are capped at {{out:replay-a-failure:token limit}} tokens, the same for every route, and a reply that hits the cap is invalid.
- Dev is tuned on. The held-out set stays unread until the book's one final check.

Each choice costs something. Counting an invalid reply as wrong on every field makes the rough score harsher than a field-by-field reading would be, and it is meant to be: a reply that broke the schema should not earn credit for the fields it happened to get right. Recording replies makes the book reproducible on any machine, but it fixes the model's behavior at one quantization and one prompt, so the scores say nothing about a different setup.

Most of the invalid replies failed outside the five fields this chapter scores. That is why the count alone cannot say which stage is at fault, and why the next chapters have to take the stages apart one at a time.

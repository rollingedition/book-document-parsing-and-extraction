---
chapter_id: score-extraction-by-field
---

# Score extraction field by field

[Chapter 1](../01-receipt-to-checked-fields.md#what-this-chapter-decided) counted how often five fields came out right, and the count was a useful start. It did not say which fields were wrong, whether a wrong field was left out or invented, or whether the [reading step](../01-receipt-to-checked-fields.md#read-text-from-each-document), which turns a page into text, or the model caused it. This chapter turns that count into a score the finance desk can act on: every field of a reply checked against the truth, each wrong field traced to reading or to the model, and each figure given the interval its sample allows.

The nonprofit's finance desk keys each expense into the ledger by hand, and a wrong field books a wrong expense. A count of right fields shows the desk how often that happens, but not what to do about it. If a total is wrong because the text was misread, the fix is in the reading step. If the total is wrong although the reading step gave the model the right words, the fix is in the model. A score that cannot tell these apart sends the desk and the people who maintain the pipeline to the wrong place.

## What a truth holds {#the-truths-shape}

Every score in this chapter compares a reply with a truth, which is the set of values that a person reads off the document. Each document has its own truth. A receipt and an invoice carry different fields: a receipt has the money fields and its line items, and an invoice has the supplier, the buyer, the dates, the invoice and order numbers, and no cash fields. Chapter 1 scored five fields, and this chapter scores every field in each document's schema.

The numbers here come from the dev split, the set this book tunes on. The dev split holds {{out:field-scores-with-intervals:receipts}} receipts from CORD and {{out:field-scores-with-intervals:invoices}} invoices that the book generated. The recording `text-4b-free` holds a reply for each of the {{out:field-scores-with-intervals:documents scored}} documents: the 4B model's free reply to the text that the reading step gives it, as [chapter 1's model step](../01-receipt-to-checked-fields.md#ask-a-model-for-fields) describes. Chapter 1's {{out:score-rough-set:documents scored}} documents are part of these {{out:field-scores-with-intervals:documents scored}}. The held-out split stays unread until the book's one final check, so none of these numbers is a result on unseen documents.

Two facts about the truth shape what the scorer can do. The first is that the money in a truth is text, as printed. A total can read `Rp 45.500` on one receipt and `45,500` on another, and the scorer needs the currency to call them the same. The second is that the labels come from people and from a generator. CORD's [README](https://github.com/clovaai/cord) says its labels were corrected after release, and it does not say which errors remain, so a truth is a best reading and not a certainty. Every score below is only as good as its truth, and the attribution section returns to that point.

## Normalize before comparing {#normalize-before-comparing}

Two strings can name the same money. In rupiah the dot groups thousands, so `Rp 45.500` is 45,500 rupiah, and the same figure can be written `45,500`. In euros the separators run the other way: `1.250,00` is a euro figure with a decimal part. A string comparison calls each of these pairs different, and a reply that writes the figure in the document's own style is then marked wrong. So the scorer reads every amount as a number in its document's currency before it compares two amounts.

Before any reply is scored, the first question is whether the money validator, the function that reads an amount string as a number in its currency, can read the truth at all. A truth amount that the validator rejects can never be matched, so the example reads every amount string in the truth of the dev documents and prints each one it cannot read.

[Example: normalize-amounts](../examples/normalize-amounts.py)

The truth holds {{out:normalize-amounts:amount strings in the truth}} amount strings across the money fields, the line-item amounts and the unit prices on invoices. The validator reads {{out:normalize-amounts:amount strings the validator reads}} of them. The two it does not read are printed by ID: `:9,000` on `rcp-dev-0004` and `Discount(0%)` on `rcp-dev-0029`. We have not checked the two receipts' images, so the label and the money validator both remain possible causes. The count covers the schema's money fields, the amounts of line items and the unit prices on invoices. CORD's unit prices, written with an `@`, are not mapped to the schema, so they are not counted at all.

The same money in two styles reads to one value. `Rp 45.500` reads to {{out:normalize-amounts:Rp 45.500 as IDR}} rupiah, the value that the example checks against `45,500`. In IDR a decimal part rounds half up, so {{out:normalize-amounts:45500.5 as IDR, rounded half up}} is the whole rupiah. In EUR, `1.250,00` reads to {{out:normalize-amounts:1.250,00 as EUR}}, and in USD, `1,250.50` reads to {{out:normalize-amounts:1,250.50 as USD}}.

Working rule: read every amount as a number in its document's currency before you compare it. An amount in the truth that does not read can never be matched. A reply that gives a value for it is wrong, and a reply that leaves it out is missing. Print its document's ID, so that someone can check the string against the image. A reply's own amount that does not read breaks the schema, and the whole reply is then invalid.

## A match rule for each field {#a-match-rule-for-each-field}

Normalizing gives each amount a value, but the schema has more than amounts, and each kind of field needs its own rule. The scorer, in the function `field_status` in `examples/lib/metrics.py`, compares two kinds of value. An amount is right when its number equals the truth's number in the document's currency. Every other field is compared as text: it is right when it equals the truth after the spaces at both ends are trimmed, with its case kept, so `LEMONADE` and `Lemonade` are different strings. Dates are in that second group, and the schema has already checked them: it accepts only the ISO form, so comparing them as text is safe. Line items have their own rule, which the next section covers.

For a valid reply, each field gets one of four statuses. When the truth and the reply are both blank, or their values match, the field is right. The other three statuses are errors, and they differ in which side has a value.

A missing value, in document extraction, is an error in which the correct answer has a value for a field and the system returned none. In data work generally, it means any empty entry in a dataset. Here the correct answer is the truth and the system's output is the reply, and the scorer marks the field missing. A wrong value, in document extraction, is an error in which the system returned a value for a field and the correct answer has a different one. Both sides have a value and the two differ, so the field is wrong. In the last case the reply has a value and the truth has none, and the field is [extra](#missing-wrong-and-extra). Chapter 1 counted a value with no truth as wrong, and this chapter keeps it apart as extra.

The rule for a blank is the one that most often surprises you. A reply that writes a value into a blank field scores lower than a reply that leaves the field blank, even when the value is plausible. That is intended. The truth has no value for that field, so whatever the reply writes there is extra.

## Match line items one to one {#match-line-items-one-to-one}

A line item is one entry in the list of goods or services on an invoice, receipt or order, with details such as its description, quantity and amount. Of these details, the scorer compares two, the description and the amount. A reply can get a list of line items wrong in several ways. It can write the truth's items in another order, split one item over two lines, or add a line that is not an item at all. A score that compares the list position by position would punish every one of these, so the scorer pairs each reply item with at most one truth item, and finds the pairs that cost least overall.

The book's code calls SciPy's `linear_sum_assignment` for that choice. The SciPy reference says its implementation is "a modified Jonker-Volgenant algorithm with no initialization" ([SciPy's linear_sum_assignment](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html)). The Hungarian method and the Jonker-Volgenant algorithm both find a minimum-cost assignment, so the name changes no result. The cost of a pair is one minus the similarity of the two descriptions, plus one when their amounts differ. A pair counts as a match only when its amounts are equal and its descriptions are at least half alike. The half is our judgment, and nothing in the chapter tunes it. Descriptions are compared ignoring case, unlike the text fields, where `LEMONADE` and `Lemonade` differ. From the matches, precision and recall give an F1, which is the line-item score for the receipt. In the field counts, `line_items` is right only when its F1 is 1. It is scored on invoices too, and it is never missing or extra.

[Example: match-line-items](../examples/match-line-items.py)

The matcher runs on the receipts whose reply parses and passes the schema. {{out:match-line-items:valid receipt replies with line-item F1 of 1}} of the {{out:match-line-items:valid receipt replies}} valid replies match exactly. The other {{out:match-line-items:valid receipt replies with line-item F1 below 1}} are the ones the example prints, and the causes come in two kinds.

Extra lines lower precision, as on `rcp-dev-0007` and `rcp-dev-0040`. On `rcp-dev-0007`, the reply adds a second line, a card discount written as a negative amount, which the truth keeps in its discount field. The reply has two items against the truth's one, so the matched pair gives precision of one half and full recall, and the F1 is {{out:match-line-items:rcp-dev-0007 line-item F1}}. On `rcp-dev-0040`, the reply splits the names and prices of three items across six lines. Three of its lines carry an amount and match the truth. The other three give a name with no amount, match nothing, and count against precision. The reply has {{out:match-line-items:rcp-dev-0040 reply line items}} lines against {{out:match-line-items:rcp-dev-0040 truth line items}} truth lines, and the F1 is {{out:match-line-items:rcp-dev-0040 line-item F1}}.

Lines without an amount match nothing, as on `rcp-dev-0017` and `rcp-dev-0037`. On `rcp-dev-0017`, the reply gives the right name, `LEMONADE 16OZ`, with no amount, and then reads the quantity line `1 × 20,000` as an item with the amount `20.000`. The amount matches the truth, but the description is not similar enough to the truth's name, so no pair qualifies, and the F1 is {{out:match-line-items:rcp-dev-0017 line-item F1}}. On `rcp-dev-0037`, the reply names both items and gives neither an amount. No pair has equal amounts, so nothing matches, and the F1 is {{out:match-line-items:rcp-dev-0037 line-item F1}}, even though both counts agree. [Chapter 1's count rule](../01-receipt-to-checked-fields.md#what-this-chapter-decided) would have scored this receipt's line items right.

Working rule: score line items as one-to-one matches, and count a line only when it carries both its amount and a similar description. Report the F1 together with the receipts that fall below one.

## Count missing, wrong and extra apart {#missing-wrong-and-extra}

The [match rule](#a-match-rule-for-each-field) gives each field of a valid reply one of four statuses, and this section counts them apart, because each one points to a different fix. A wrong value is a question of reading or of the model's choice. A missing value is a question of whether the model was asked for it at all. The third error is a value that should not be there. In this book, an extra value is an extraction error in which the system returned a value for a field where the correct answer has none. It is the opposite of a missing value. For such a field, the right reply is null.

A reply that fails the schema is not read field by field, because the scorer cannot read its fields. [Chapter 1](../01-receipt-to-checked-fields.md#what-this-chapter-decided) counts such a reply as wrong on every field, and this chapter keeps that rule. So an invalid reply is wrong on every field, and its wrong fields are counted apart from the wrong values in valid replies. That is why the next example reports the invalid replies before the field counts.

[Example: field-scores-with-intervals](../examples/field-scores-with-intervals.py)

Scoring covers every scored field of the recorded replies against the truth. Its totals cover all {{out:field-scores-with-intervals:documents scored}} documents, of which {{out:field-scores-with-intervals:invalid replies}} replies are invalid. Across the {{out:field-scores-with-intervals:scored fields}} scored fields, {{out:field-scores-with-intervals:right fields}} are right.

Most of the fields that are not right belong to invalid replies: {{out:field-scores-with-intervals:wrong fields on invalid replies}} of the {{out:field-scores-with-intervals:wrong fields}} wrong fields are in those replies.

Among the valid replies, wrong values still outnumber the rest, at {{out:field-scores-with-intervals:wrong fields on valid replies}} wrong against {{out:field-scores-with-intervals:missing fields}} missing and {{out:field-scores-with-intervals:extra fields}} extra.

The three missing fields are all `tax`. The seven extra fields are all `subtotal`, and each one repeats the total that the truth gives its receipt. Printed beside that total, each reply's subtotal is the same amount in every case, so the reply has copied the total into a subtotal that the truth leaves empty. A count of right fields alone would hide that split.

In production, the three kinds of error reach a reviewer in three shapes, and among valid replies the split shows the reviewer what to look for. A wrong value needs the figure found on the page. A missing value needs someone to read the figure off the page and type it in. An extra value needs the reviewer to confirm that the page shows nothing there, and it is the one to fear most, since it can book an amount the document does not show. A team that collapses the three into one error rate sends every reviewer to the same search.

Working rule: report right, wrong, missing and extra as four separate counts, and treat an invalid reply as wrong on every field. A score that adds them into one number shows the desk how often a reply fails, but not what kind of failure to fix.

## Put an interval on every score {#intervals-over-documents}

A score on {{out:field-scores-with-intervals:documents scored}} documents comes from a sample, and another set of documents of the same kind would give a somewhat different score. An interval, short for confidence interval, is a range of plausible values for the true figure behind a measurement, such as a system's pass rate. It allows for chance in which cases were sampled, and a wider range means less certainty. Here the measurement is the score, and the cases are the documents that happened to be in the sample.

To find that range, we resample the documents we have. The bootstrap is a way to measure the uncertainty of an estimate: draw many samples of the same size from the data, with replacement, and recompute the estimate each time. The spread of the results gives a confidence interval. The interval here is a 95% percentile bootstrap over documents, which follows the companion book *Evaluating LLM Applications*, chapter 8: we draw the documents with replacement, 2,000 times, take the mean of each draw, and report the 2.5th and 97.5th percentiles of those means. The generator is seeded with the book's seed, so the interval is the same on every run and on every machine.

The table gives each score beside its interval. In this book, document accuracy is the share of each document's fields that a system got right, averaged over all the documents. The share of documents with every field right is a stricter measure. The table calls that one the all-fields-right rate. The receipts row repeats document accuracy for the receipts alone, and the last row gives chapter 1's 30 documents on chapter 1's five fields.

| Measure | Score | 95% interval, low | 95% interval, high |
| --- | --- | --- | --- |
| Document accuracy | {{out:field-scores-with-intervals:document accuracy}} | {{out:field-scores-with-intervals:document accuracy, 95% interval low}} | {{out:field-scores-with-intervals:document accuracy, 95% interval high}} |
| All-fields-right rate | {{out:field-scores-with-intervals:all-fields-right rate}} | {{out:field-scores-with-intervals:all-fields-right rate, 95% interval low}} | {{out:field-scores-with-intervals:all-fields-right rate, 95% interval high}} |
| Receipts, document accuracy | {{out:field-scores-with-intervals:receipts, document accuracy}} | {{out:field-scores-with-intervals:receipts, document accuracy, 95% interval low}} | {{out:field-scores-with-intervals:receipts, document accuracy, 95% interval high}} |
| Chapter 1's {{out:score-rough-set:documents scored}} documents, document accuracy on five fields | {{out:field-scores-with-intervals:chapter 1 document accuracy}} | {{out:field-scores-with-intervals:chapter 1 document accuracy, 95% interval low}} | {{out:field-scores-with-intervals:chapter 1 document accuracy, 95% interval high}} |

Fewer documents make a wider interval. The receipts are {{out:field-scores-with-intervals:receipts}} of the {{out:field-scores-with-intervals:documents scored}} documents, and their row is wider than the document accuracy row, so the receipts alone leave a range from {{out:field-scores-with-intervals:receipts, document accuracy, 95% interval low}} to {{out:field-scores-with-intervals:receipts, document accuracy, 95% interval high}} that a score could sit anywhere in.

The same holds for chapter 1's {{out:score-rough-set:documents scored}} documents. Their interval runs from {{out:field-scores-with-intervals:chapter 1 document accuracy, 95% interval low}} to {{out:field-scores-with-intervals:chapter 1 document accuracy, 95% interval high}}, against {{out:field-scores-with-intervals:document accuracy, 95% interval low}} to {{out:field-scores-with-intervals:document accuracy, 95% interval high}} over all the documents here. The chapter 1 score counts five fields and this one counts every field, so the two are different measures, and only the width of their intervals is compared here.

An interval over documents covers one thing: the documents in the sample could have been other documents of the same kind. It does not cover a different prompt, a different model or a different engine for reading. It also assumes the documents are a fair sample of the case, and a sample of dev documents is only that. The fields of one document are scored together, so an interval over fields would look narrower than the evidence allows. [Chapter 5's resolution sweep](../05-read-scans-with-ocr.md#resolution-and-rotation-measured) reads {{out:resolution-sweep:scans in the sweep}} scans, and [chapter 6's table comparison](../06-recover-layout-and-tables.md#table-structure) is smaller still, so their intervals are wider still.

The interval also shows whether a difference is real. When two systems are scored on the same documents, the honest comparison is the difference for each document, paired, rather than the difference of two averages. [Chapter 3](../03-force-a-valid-schema.md) applies that rule, and a difference is established only when its interval excludes zero. Two separate intervals that overlap say nothing about a [paired difference](#constrain-decoding-with-a-grammar); only the interval of the paired difference does.

In production the same trap appears after launch. A team that reports one dev score will see it move from one month's documents to the next, and the move can be inside the interval it never printed. Report each number with its interval, and say which documents it covers.

## Attribute errors to a stage {#attribute-errors-to-a-stage}

A wrong field has two possible causes. The reading step may have given the model the wrong text, for instance by misreading a digit or losing a line. Or the model may get a field wrong although the reading step gave it the right words. The two look the same in the score. They can be separated by giving the model the true words, so that only the model's own work is left, and seeing which wrong fields come right.

The recording `text-4b-perfect` does this for the receipts. It runs the same model and prompt as `text-4b-free`, the recording the scores read, but its input is the true words of each receipt: CORD's word annotations, grouped into lines by row and read from top to bottom. We call that input the perfect reading. The true words and the truth both come from CORD's labels, so the perfect reading is an upper bound for reading and not an independent check: it is only as true as those labels. There is no perfect reading for invoices, so this section covers the {{out:attribute-errors:receipts paired}} receipts only.

The attribution has two levels, and they answer different questions. The first is per receipt, by validity, since a reply that breaks the schema has no fields to attribute. Each receipt falls into one of four groups: valid on both inputs; invalid on the [OCR](#detect-rotate-recognize) text only, which means the misread broke the reply; invalid on the true words only; or invalid on both. The second is per field, on the receipts valid on both inputs only. A field wrong on the OCR text and right on the true words is a reading error. A field wrong on both is a model error, which we define as a field still wrong when the model is given the true words. A field right on the OCR text and wrong on the true words is one that the true words break. Some fields that stay wrong are not model errors at all. On `rcp-dev-0029`, the discount label `Discount(0%)` is not an amount the money validator reads, so a reply that copies it breaks the schema and is counted in the first level.

[Example: attribute-errors](../examples/attribute-errors.py)

Most of the wrong receipt fields come from whole replies that broke the schema, not from fields that were misread: {{out:attribute-errors:receipt fields wrong with OCR, on invalid replies}} of the {{out:attribute-errors:receipt fields wrong with OCR, all receipts}} wrong fields sit in the {{out:attribute-errors:invalid replies, OCR}} replies the OCR text broke. A misread character that breaks an amount rule voids the whole reply, and a field count alone would turn that one break into a row of attributions. That is why the invalid replies have their own level.

The paired difference in valid replies, per receipt, is {{out:attribute-errors:valid replies, paired difference (true words minus OCR)}}, with an interval from {{out:attribute-errors:valid replies, paired difference, 95% interval low}} to {{out:attribute-errors:valid replies, paired difference, 95% interval high}}. That interval excludes zero, so this difference is established.

The true words repair {{out:attribute-errors:invalid on OCR only}} replies that the OCR text broke, and they break {{out:attribute-errors:invalid on the true words only}} that it left valid.

On the {{out:attribute-errors:valid both ways}} receipts valid on both inputs, {{out:attribute-errors:fields wrong with OCR, valid both ways}} fields are wrong on the OCR text.

Most of them stay wrong with the true words: {{out:attribute-errors:model error (wrong on both)}} are model errors, and only {{out:attribute-errors:reading error (wrong on OCR, right on the true words)}} are reading errors. The true words also break {{out:attribute-errors:wrong only on the true words (right on OCR)}} fields that the OCR text had right.

The paired difference in field accuracy on those receipts is {{out:attribute-errors:field accuracy, valid both ways, paired difference (true words minus OCR)}}, with an interval from {{out:attribute-errors:field accuracy, valid both ways, paired difference, 95% interval low}} to {{out:attribute-errors:field accuracy, valid both ways, paired difference, 95% interval high}}. The interval holds zero, so this field-level difference is not established. The reading gain is established as validity, and not yet as field accuracy. What the true words do establish is that misread characters, such as `000'8` and `20 000`, break the amount rule and void the whole reply. [Chapter 3](../03-force-a-valid-schema.md) counts validity on its own.

The perfect reading also removes the line breaks that an OCR engine introduces, so it tests the model on clean lines. A field that the true words fix may therefore still go wrong in production, where the lines come from an engine and not from a label. The attribution says where an error starts, and it does not say how much text the engine gets wrong. How large the OCR error is, and which engine makes less of it, is the subject of chapter 5's [character error rate](#character-error-rate). This section does not need that number, because attribution uses only which wrong fields the true words fix.

Working rule: attribute a wrong field to reading only when the true words make it right, and treat a reading gain as established only when its paired interval excludes zero.

## What scoring decided {#what-scoring-decided}

- Amounts are compared by value in their currency, and other text after trimming, with case kept. Dates are text too, since the schema has already checked their form.
- A valid reply's field has one of four statuses: right, wrong, missing or extra. An invalid reply is wrong on every field, and its wrong fields are counted apart from the wrong values in valid replies.
- Line items are matched one to one, and a receipt's line items are right only at an F1 of 1. This replaces the [count rule of chapter 1](../01-receipt-to-checked-fields.md#what-this-chapter-decided), which counted lines alone.
- Every score over documents comes with a 95% percentile bootstrap interval over documents, with 2,000 resamples and the book's seed.
- Two systems scored on the same documents are compared by their paired difference per document, and a difference is established only when its interval excludes zero.
- Attribution works in two levels: validity per receipt, and fields per receipt valid on both inputs. The validity difference is established, and the field difference is not.
- All of it is on the dev split, and the held-out split stays unread.

The scores show one thing that the field counts alone would hide: most of a receipt's wrong fields come from a broken reply, not from a field misread on its own. The per-field view still tells the desk which fields to check, but a change between two runs needs its paired interval before anyone reads it as real.

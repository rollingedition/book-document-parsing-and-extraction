---
chapter_id: keep-the-pipeline-right
---

# Keep the pipeline right as documents and libraries change

A pipeline that is right on the day it ships can go wrong without anyone touching it. Suppliers change their invoice templates. A model gets a new release, or the desk swaps in a smaller one to save time. [Docling](../06-recover-layout-and-tables.md#doclings-standard-pipeline), which finds the blocks on each page, ships new versions. Each change can move a field from right to wrong, and the ledger takes the wrong value before the desk hears about it. The ledger should not be the first place a failure shows.

This chapter builds the checks that run before a change reaches the ledger. You'll gate a model's release on field accuracy, diff one parser's versions on the same pages, read a new invoice layout as a failed check, cap what Docling reads from an untrusted file, and keep personal data out of the logs the pipeline writes.

## Gate on field accuracy and recall {#gate-on-field-accuracy-and-recall}

A gate is an automated check that a change must pass before it can merge or be released. If the check fails, the change is blocked until someone fixes it or approves an exception. The change that this section gates is a model. The current route reads each field with the 4B model under a grammar, which [chapter 3](../03-force-a-valid-schema.md#constrain-decoding-with-a-grammar) built. A smaller model, [Qwen3-0.6B](../03-force-a-valid-schema.md#count-free-output-failures), is the kind of swap a team proposes to save time, and its cost in accuracy is the first number that swap needs. The gate measures that cost before the swap, and it reads the dev documents only. [Chapter 9](../09-choose-a-route.md#report-held-out-once) reads the held-out documents once, in its report. A gate that read them too would spend the one look that the held-out set gets.

A field is right when its value matches the truth after the normalizers in [chapter 2](../02-score-extraction-by-field.md#normalize-before-comparing). A reply that breaks the schema is wrong on every field, as [chapter 1](../01-receipt-to-checked-fields.md#score-the-rough-set) counts it. A document's field accuracy is the share of its fields that are right. The gate compares the two models one document at a time, because each document is a pair: the same text read by two models. The interval over those pairs follows [chapter 2's rule](../02-score-extraction-by-field.md#intervals-over-documents); [Evaluating LLM Applications](https://rollingedition.com/concepts/artificial-intelligence/paired-comparison) sets out the paired comparison.

[Example: gate-field-accuracy](../examples/gate-field-accuracy.py)

The gate reads both models' recorded replies for the {{out:gate-field-accuracy:dev documents}} dev documents: {{out:gate-field-accuracy:receipts}} receipts and {{out:gate-field-accuracy:invoices}} invoices.

The 0.6B model's replies stand in for the degraded release, and the gate blocks it. The paired difference, release minus current, is {{out:gate-field-accuracy:paired difference, release minus current}}, and its 95% interval runs from {{out:gate-field-accuracy:95% interval low}} to {{out:gate-field-accuracy:95% interval high}}. The interval lies wholly below zero, so the drop is established at this size.

The drop is not spread evenly across fields.

| Measure | Current | Release |
| --- | --- | --- |
| Field accuracy (mean over documents) | {{out:gate-field-accuracy:field accuracy, current (mean over documents)}} | {{out:gate-field-accuracy:field accuracy, release (mean over documents)}} |
| Valid replies | {{out:gate-field-accuracy:valid replies, current}} | {{out:gate-field-accuracy:valid replies, release}} |
| `line_items` right (of the dev documents) | {{out:gate-field-accuracy:line_items right, current}} | {{out:gate-field-accuracy:line_items right, release}} |
| `total` right (of the dev documents) | {{out:gate-field-accuracy:total right, current}} | {{out:gate-field-accuracy:total right, release}} |

The per-field counts carry no interval, so they show where to look. They do not name a winner for any field, because the example puts an interval on the overall difference only.

The gate reads recorded replies, so a new recording needs its own run ([chapter 1](../01-receipt-to-checked-fields.md#ask-a-model-for-fields)). The rule is [chapter 3's](../03-force-a-valid-schema.md#constrain-decoding-with-a-grammar): block an established drop and nothing less.

The same rule can guard the page-image index. The candidate is the page-image index pooled to a pool factor of 4, the setting [chapter 11](../11-retrieve-page-images.md#the-index-size) recommends, and the current index is the same vectors as recorded, at pool factor 1. The gate scores both indexes on the {{out:gate-page-recall:judged queries}} judged queries, and pairs them query by query: each query's difference is its recall at five under the release minus its recall under the current index. The gate reads all of them, and nothing else.

[Example: gate-page-recall](../examples/gate-page-recall.py)

Pooling cuts the vectors per page about fourfold, and the paired difference says what that costs in recall.

| Measure | Current | Release |
| --- | --- | --- |
| Vectors per page | {{out:gate-page-recall:vectors per page, current}} | {{out:gate-page-recall:vectors per page, release}} |
| Mean recall@5 (over queries) | {{out:gate-page-recall:recall@5, current (mean over queries)}} | {{out:gate-page-recall:recall@5, release (mean over queries)}} |

The paired difference is {{out:gate-page-recall:paired difference, release minus current}}, and its 95% interval runs from {{out:gate-page-recall:95% interval low}} to {{out:gate-page-recall:95% interval high}}.

The upper end is above zero, and the verdict is {{out:gate-page-recall:gate verdict}}. The verdict is asserted in code, so the example fails if a later run changes it.

These are the queries on which [chapter 11](../11-retrieve-page-images.md#the-index-size) set pool factor 4, so this run cannot fail by design. It checks that the pooling code and the recording still reproduce chapter 11's result, and it shows how the gate works; it is not new evidence.

**Working rule:** Run the field-accuracy gate on dev before a model change, and block the change when the interval's upper end lies below zero. Rerun the page-recall gate after any change to the pooling code or the recording.

## Diff a parser's versions {#diff-a-parsers-versions}

A parser's new release can change what it returns for a page the desk already reads. A changed page changes what the ledger reads from it, so the difference is measured before the pin moves.

[Example: diff-parser-versions](../examples/diff-parser-versions.py)

The diff reads the current pin's conversions of {{out:diff-parser-versions:pages in the sample}} pages, and each document is compared with the output the previous pin wrote. That output was recorded with Docling {{out:diff-parser-versions:previous docling}} in its own environment, and the current pin is {{out:diff-parser-versions:live docling-slim}}. The two environments differ in `docling-slim` alone, so this diff cannot see a change in docling-core, docling-parse or docling-ibm-models. The current pin's conversions are recorded too, because the same pins give different output on different CPUs: on the release's AMD machine, Docling's layout and table models found 7 elements on a page where this book's Intel machine found 9. A version diff run on two machines would count that as a change in the parser. So both sides of a diff are converted on one machine, and the machine is written down with them. To convert the current pin live on your own machine, run `python recordings/group_a_docling_current.py`, which writes the recording the example reads; then diff against a previous pin converted on that same machine. A check first confirms that the two recordings hold the same documents, so both sides read the same pages. Each document is compared in two parts: its clean JSON export, key by key, and its Markdown. An export key is one part of the DoclingDocument, such as its texts or its tables, so a difference names the part that changed. Docling loads its models from the pinned snapshots on disk, as [chapter 6](../06-recover-layout-and-tables.md#pin-and-run-offline) set it up.

No document differs from its recorded output. All {{out:diff-parser-versions:documents in the sample}} documents match in both parts, across {{out:diff-parser-versions:elements in the sample, live}} elements of text, tables and pictures. The count of documents with a difference is {{out:diff-parser-versions:documents with a difference}}. The example plants one changed character in a live export and one in its Markdown, and the decision that fills the count counts both ({{out:diff-parser-versions:sensitivity, JSON change counted}}, {{out:diff-parser-versions:sensitivity, Markdown change counted}}).

A clean result says that these pages did not change under the new pin. It does not say that the changes in the release notes never reach the desk's invoices. The sample is chosen by seed from the born-digital invoices, and the example does not pick pages by the kind of change that a release describes. So no sampled page stands for a change that the notes list.

**Working rule:** Before a pin moves, diff the old and new pins on one machine, count the documents that differ, and confirm that the comparison counts a planted change in the export and in the Markdown.

## A new layout shows as failed checks {#a-new-layout-shows-as-failed-checks}

A supplier that changes its invoice template sends the pipeline a document it has not read before. The checks in [chapter 8](../08-check-values-against-the-page.md#check-the-arithmetic) read values, not layouts: they run the sum rules on a valid reply, and they search the page for each amount. A new layout shows in those checks only when the model's reply changes with it. So the question is whether the failed-check rate moves when a layout does.

The drift question gets one case. Its drift set is {{out:new-layout-drift:drift invoices}} invoices in a layout that no dev invoice uses, which the example asserts. The 4B model reads them under the grammar, on the pypdf route. The comparison is the born-digital dev invoices, which the same route reads, and the example runs the same checks on both sets.

[Example: new-layout-drift](../examples/new-layout-drift.py)

The checks flag no drift invoice, and the table sets each set's counts side by side.

| Measure | Drift | Dev, born-digital |
| --- | --- | --- |
| Invoices | {{out:new-layout-drift:drift invoices}} | {{out:new-layout-drift:dev, born-digital invoices}} |
| Valid replies | {{out:new-layout-drift:drift valid replies}} | {{out:new-layout-drift:dev, born-digital valid replies}} |
| Invalid replies | {{out:new-layout-drift:drift invalid replies}} | {{out:new-layout-drift:dev, born-digital invalid replies}} |
| Valid replies flagged by a failed check | {{out:new-layout-drift:drift invoices with at least one failed check}} | {{out:new-layout-drift:dev, born-digital invoices with at least one failed check}} |
| Failed-check rate, over valid replies | {{out:new-layout-drift:drift failed-check rate, over valid replies}} | {{out:new-layout-drift:dev, born-digital failed-check rate, over valid replies}} |
| Field accuracy (mean over documents) | {{out:new-layout-drift:drift field accuracy (mean over documents)}} | {{out:new-layout-drift:dev, born-digital field accuracy (mean over documents)}} |
| Field accuracy, 95% interval | {{out:new-layout-drift:drift field accuracy, 95% interval low}} to {{out:new-layout-drift:drift field accuracy, 95% interval high}} | {{out:new-layout-drift:dev, born-digital field accuracy, 95% interval low}} to {{out:new-layout-drift:dev, born-digital field accuracy, 95% interval high}} |
| Wrong fields on valid replies | {{out:new-layout-drift:drift wrong fields on valid replies}} | {{out:new-layout-drift:dev, born-digital wrong fields on valid replies}} |

The sets are different documents, so the book gives no interval for their difference and no unpaired comparison of rates.

So the rate did not move, and that says less than it seems. The checks flag no drift invoice, yet valid drift replies carry wrong fields ({{out:new-layout-drift:drift wrong fields on valid replies}}), and so do dev's ({{out:new-layout-drift:dev, born-digital wrong fields on valid replies}}). The checks test amounts only, so a wrong name or currency passes them on any layout.

**Working rule:** Do not read the failed-check rate as a drift alarm, because the checks test amounts only. Report invalid replies as their own count, and each set's rate with its counts.

## Limit untrusted files {#limit-untrusted-files}

An untrusted file is one from a source that a system doesn't control, such as an invoice sent by a supplier. It may be far larger or slower to read than expected, or made to cause harm, so a program should limit what it spends on reading it. This pipeline cannot vouch for the page count, size or reading time of a supplier's file. It can run to more pages than the pipeline should read, or to more bytes, or it can be slow to read, and the pipeline should reject such a file or stop reading it rather than spend its time on it. Docling takes three limits: a page count and a file size as arguments to `convert()`, and a document time limit as a pipeline option. This book sets all three in code, so a reader sees each limit in the example rather than having to know a library's default. [Chapter 6](../06-recover-layout-and-tables.md#pin-and-run-offline) already turned off Docling's remote services and its plugins, and these three limit what a file can cost.

[Example: limits-refuse-oversize](../examples/limits-refuse-oversize.py)

Planted test files, with no personal data in them, go through Docling with the limits set. These values are set so that each case fires; a pipeline sets its own from its documents. The output prints the three settings first, and then one outcome for each file. The file of {{out:limits-refuse-oversize:pages in file, pages-over-limit}} pages is rejected: {{out:limits-refuse-oversize:outcome, pages-over-limit}}. A one-page file that is over the size limit is rejected as well: {{out:limits-refuse-oversize:outcome, size-over-limit}}. Both rejections raise `ConversionError`, which the pipeline has to catch, and each outcome line names the limit that fired.

A time limit does not reject a file, and that is the case a pipeline most often misreads. The {{out:limits-refuse-oversize:pages in file, timeout}}-page file reaches the time limit of {{out:limits-refuse-oversize:document_timeout}}, and its status is {{out:limits-refuse-oversize:status, timeout}}. The result still lists {{out:limits-refuse-oversize:pages in document, timeout}} pages, with a timeout error recorded. The output does not show how many of those pages carry content, so the status is the check to rely on, not the page count. Two converters are built for this reason: the time limit is a pipeline option, so each converter has one budget. The timeout case gets the short budget, and the files that must finish get one far above it.

The last case shows what the limits leave open. A one-page file that declares a 3000 by 3000 pt page passes under the generous budget. Its status is {{out:limits-refuse-oversize:status, declared-large-page}}, with {{out:limits-refuse-oversize:elements, declared-large-page}} element. No limit fired on it, so the declared size of a page is not a limit this pipeline has.

The three limits do not cover every harm a file can do, and this book does not claim to cover the rest.

**Working rule:** Set all three limits in code, and check the status of every result before the pipeline uses its document. A partial result is neither a refusal nor a full read.

## Keep personal data out of logs {#keep-personal-data-out-of-logs}

A log line is a copy of what it records. A pipeline that writes an invoice's bank account into its log has made a second store of that value, with the log's own retention and its own readers. The fix is to mask the value before the line is written. Cleaning the logs afterwards leaves the copies that were already written.

This chapter masks every email address and every bank account in a log, because a sole trader's address and account identify a person, and an invoice does not say whether its supplier is one. The generated invoices hold fictional values of both kinds, so the example can use them without any real record. [Data Governance as Code](https://rollingedition.com/concepts/data-governance/personal-data) covers finding personal data in general.

[Example: redact-before-logging](../examples/redact-before-logging.py)

The example masks the email and the bank account by field name, and the same two kinds of value are masked wherever they repeat in the message's text, with one pattern for each. The record has {{out:redact-before-logging:record fields}} fields. Two are masked by field name. The message's text holds an address and a bank string, and the example masks {{out:redact-before-logging:emails masked in text}} of the first and {{out:redact-before-logging:bank strings masked in text}} of the second. The supplier's name stays in the line, because the generated suppliers are all companies. A sole trader's name is personal data. A check fails if either raw value, or four digits of the account, reaches the line.

The patterns fit the generator's formats and no others. The generated bank strings use several separators, so the bank pattern allows the seven separators the generator uses between its letters and digits. A compact or space-grouped IBAN passes it unmasked. A real bank format needs its own pattern and its own test on realistic values before anyone relies on it. The generator holds no person's name at all, so the example masks no name. A record that carries a person's name needs a field rule for that name, and this book does not have one to demonstrate.

**Working rule:** Mask a personal value before the log line is written: by field name where the field is known, and by pattern where the value appears in text. Let a test fail when any part of a raw value reaches the line.

## What keeps the pipeline right {#what-keeps-the-pipeline-right}

Each change that can move a field gets a check before the ledger reads the result: a model, an index, a parser pin, a new invoice layout, and an untrusted file. A check counts only once it has been shown to fail on a planted change, so a clean result means the check looked. The failed-check rate watches amounts, not layouts, and the sections above say what that leaves open. Each weakness in [chapter 1's list](../01-receipt-to-checked-fields.md#what-the-rough-pipeline-gets-wrong) now has a chapter that answers it, and the ones that can drift have a check that targets them. The next step is to label a dev set from the documents you hold and run the field gate on it. For the gate's own rules, see [Evaluating LLM Applications](https://rollingedition.com/concepts/artificial-intelligence/paired-comparison); for personal data, see [Data Governance as Code](https://rollingedition.com/concepts/data-governance/personal-data).

---
chapter_id: read-born-digital-pdf
---

# Read what a born-digital PDF holds

Reading a born-digital PDF takes three steps: sort an inbox into the files whose text you can trust, read a page's text with an extractor, and test the parsed page with checks that fail when the text is wrong. [Chapter 1](../01-receipt-to-checked-fields.md#the-rough-pipeline) says that the rough pipeline "trusts a born-digital PDF's text layer without looking at it." This chapter looks.

The problem is the finance desk's inbox. Suppliers send invoices as PDFs, and some of those files were made by a word processor, while others were printed, scanned and saved again. A pipeline that reads them all the same way returns text for the first kind and nothing for the second. For the first kind it can also return text that the page never showed. Two questions follow: which files have a text layer worth reading, and whether that text layer says what the page says.

A scanned invoice sent through a text extractor comes back empty, and an empty reply can pass as a blank document if nothing checks it.

Every number here is printed by an example in this chapter, and the examples run on the [dev](../01-receipt-to-checked-fields.md#what-this-chapter-decided) invoices. The rules are tuned on them, so read each count as [chapter 2](../02-score-extraction-by-field.md#intervals-over-documents) reads a small sample.

## What a PDF holds {#what-a-pdf-holds}

A PDF file is a set of pages, and each page has a content stream. A content stream is the list of instructions in a PDF file that draws a page, placing text, shapes and images at set positions. It records where text goes, not which words or paragraphs it forms, so a program reading it has to work those out. The instructions are called operators. Text is stored as runs of glyphs, each drawn at a position with a font, and an extractor rebuilds the words by reading those positions and the font's map from glyphs back to characters. That map comes from the font: from its ToUnicode entry when the font has one, and otherwise from its encoding, such as the standard WinAnsi encoding the dev invoices' Helvetica uses. When the map is missing or wrong, the same glyphs come out as different characters, or as nothing at all.

The format is specified in ISO 32000-2 (PDF 2.0). This chapter does not cite its clauses. The structure described here comes from the documentation of the libraries the examples use, and from what the examples print.

Four extractors appear in this chapter, and each reads the same page in its own way. pypdf is the first. Its documentation's example comment says that layout mode is meant to "extract text in a fixed width format that closely adheres to the rendered layout in the source pdf" ([pypdf documentation, "Extract text"](https://pypdf.readthedocs.io/en/stable/user/extract-text.html)). pdfplumber is built on pdfminer.six ([pdfplumber README](https://github.com/jsvine/pdfplumber)), and it keeps each character with its position, font size and fill color. The [hidden-text census](#hidden-text) depends on those attributes. The other two are pypdfium2 and playa-pdf. The pins are {{version:pypdf}}, {{version:pdfplumber}}, {{version:pypdfium2}} and {{version:playa-pdf}}, and the licenses are these: pypdf is BSD-3-Clause. pdfplumber is MIT, and so is pdfminer.six, which it builds on. pypdfium2 is BSD-3-Clause and Apache-2.0, and its wheel bundles a PDFium binary that carries its own licenses. playa-pdf is MIT.

PyMuPDF, another common extractor, is offered under AGPL or a commercial license, and this chapter does not use it ([PyMuPDF features comparison](https://pymupdf.readthedocs.io/en/latest/about.html)).

## Triage the inbox {#triage-the-inbox}

Before a PDF is read, it is sorted. A born-digital document is one that was created on a computer, such as a PDF exported from a word processor, and not scanned or photographed from paper. It usually holds its text as characters, which a program can read directly without [optical character recognition (OCR)](#detect-rotate-recognize). In a PDF, the signs are a text layer and no large image over it.

A scanned document is a file of page pictures made by a scanner, so its words are shapes in an image and not characters that a program can read. Unless the file also has a text layer, text recognition has to turn them into characters first. In a PDF, the sign is a page image with no text layer. A photographed document is also a page image, made from a photograph of paper. A fourth case is a scan that someone has run through OCR and given a text layer. We call that a scan with an OCR layer. Its text layer is real text, but an OCR engine wrote it, so it carries the engine's errors.

Triage, in document processing, is a first check that sorts incoming files by how each should be handled, such as separating PDFs that already hold text from scans that need text recognition. Each file then goes to a method that suits it. Here it sorts each document as born-digital or scanned, from two things it reads on each page with pdfplumber: the number of text characters on the page, and the share of the page the largest image covers. It also looks for text drawn in render mode 3, the mode for invisible text, by reading the content stream's operators with pypdf.

The rule is then short, and the code applies it in this order. Invisible text on a page that also has text makes a scan with an OCR layer, so that clause wins when two clauses apply. A document is born-digital when every page has text and no image covers half of any page. A document is an image only when none of its pages has text. Any other document is unclear and goes to a person. Scanned and photographed pages share one verdict, because neither has a text layer, so both go to the same reader. In a scan, invisible text is an OCR layer, but in a born-digital file it is hidden text, which the [hidden text](#hidden-text) section covers.

[Example: triage-inbox](../examples/triage-inbox.py)

Triage runs on the dev invoices: {{out:triage-inbox:dev invoices}} documents on {{out:triage-inbox:pages}} pages. Each was generated with its class recorded, so we can check the sorting against it:

- born-digital documents triaged born-digital: {{out:triage-inbox:born-digital documents triaged born-digital}}
- photo documents triaged image only: {{out:triage-inbox:photo documents triaged image only}}
- scanned documents triaged image only: {{out:triage-inbox:scanned documents triaged image only}}

Triage puts every dev invoice in the verdict its class predicts. Every born-digital page carries text: {{out:triage-inbox:born-digital pages with text}}. No scanned page does ({{out:triage-inbox:scanned pages with text}}), and no photographed page does ({{out:triage-inbox:photo pages with text}}).

{{fig:triage}} draws the measurements behind those verdicts, one mark per page. The dashed line is the half-page threshold of the rule. Every scanned and photographed page covers at least {{out:triage-inbox:lowest image share on scanned or photographed pages}} of its page with an image, and every born-digital page covers no more than {{out:triage-inbox:highest image share on born-digital pages}}, so the threshold falls in a wide gap. The born-digital marks sit away from zero on the text axis, and the scanned and photographed marks sit on zero, because those pages have no text.

![One mark per dev invoice page: text characters on the page against the share of the page the largest image covers, with a dashed line at half the page](../examples/figures/triage.svg "Triage measurements for each dev invoice page")

**Working rule:** Triage comes before any trust in a text layer. A born-digital document is read through its text layer, because that is what the document holds. Any other document has no text layer we trust as the page's text. An image-only document goes to an OCR engine, as [chapter 1](../01-receipt-to-checked-fields.md#the-rough-pipeline) does for receipts, and an unclear one goes to a person. [Chapter 9](../09-choose-a-route.md#route-with-triage) uses this sort to choose a route. The half-page threshold depends on the pages, so a project with pages that carry large logos should check its own pages before it takes the threshold over. No dev invoice is a scan with an OCR layer, so these examples do not test that branch.

## Reading order and ligatures {#reading-order-and-ligatures}

Once a document is born-digital, its text is read, and the extractors' outputs have to be compared before we can say which one to use. The first comparison reads the same page with all four extractors.

[Example: four-extractors-one-page](../examples/four-extractors-one-page.py)

On page 1 of `inv-dev-0003`, the invoice that [chapter 1](../01-receipt-to-checked-fields.md#read-an-invoice-text-layer) reads correctly, every extractor finds the invoice number on a line of its own. The texts still differ in length, from {{out:four-extractors-one-page:playa characters}} characters for playa-pdf to {{out:four-extractors-one-page:pdfplumber characters}} for pdfplumber and pypdfium2. Character counts alone do not compare the texts.

The comparison uses words instead, and each text is folded with NFKC first. NFKC is a Unicode normalization form that replaces variant forms of characters, such as a ligature stored as one symbol, with the plain characters they stand for. Two texts that differ only in such forms then compare as equal. Unicode calls those variants compatibility characters. The words that each extractor shares with pypdf are then counted. pypdf reads {{out:four-extractors-one-page:pypdf words}} words on the page, and the others share most of them:

- pdfplumber shares {{out:four-extractors-one-page:pdfplumber words shared with pypdf after NFKC}} words with pypdf
- pypdfium2 shares {{out:four-extractors-one-page:pypdfium2 words shared with pypdf after NFKC}} words with pypdf
- playa-pdf shares {{out:four-extractors-one-page:playa words shared with pypdf after NFKC}} words with pypdf

The words that do not match are not missing text. pdfplumber and pypdfium2 each have {{out:four-extractors-one-page:pdfplumber words}} words, against pypdf's {{out:four-extractors-one-page:pypdf words}}, and the three words they miss are runs that pypdf keeps as one word: `2Continued`, `INVOICEDermaga`, and a run of two hidden-text markers, printed with the markers masked. The difference is in the spaces between words, which folding does not touch. playa-pdf's misses are printed the same way.

The ligature question has a point that the extractors settle differently. The pypdf documentation poses it for a ligature: "Should that be parsed as the Unicode symbol 'ﬀ' or as two ASCII symbols 'ff'?" ([pypdf documentation, "Extract text"](https://pypdf.readthedocs.io/en/stable/user/extract-text.html)). On our probe, pypdf keeps the ligature character U+FB03, while pdfplumber and pypdfium2 give `ffi`. playa-pdf was not probed. The dev invoices have no ligature to test this on, because the generator draws in Helvetica with the standard WinAnsi encoding, which has no ligature characters. NFKC folding maps U+FB03 to `ffi`, so the word comparison does not depend on which form an extractor returns.

Reading order is a separate question. An invoice's line items must stay in the order the page shows them. A line item that appears before the one above it can still carry the right amount, and a reader who checks the total by eye will not see the swap. The [unit tests](#unit-tests-for-parsed-pages) check the order on every born-digital dev invoice, and the reading-order test passes on {{out:born-digital-unit-tests:reading order}}.

For the rest of the chapter, the default extractor is pypdf, and the unit tests read its text. Its trade-off is the one above: it keeps a ligature as a single character, so its text needs folding before it is compared, and its words sometimes run together where the others put a space.

## Tables from positioned words {#tables-from-positioned-words}

A line-item table is the hardest part of an invoice for an extractor that reads positioned words. Text on a page is placed by coordinates, while a table is a grid of cells that a reader works out from drawn lines, or from how the words line up. pdfplumber offers two strategies for each direction, and they assume different things. The `lines` strategy takes drawn lines as cell borders. The `text` strategy infers lines from how words align ([pdfplumber README](https://github.com/jsvine/pdfplumber)). Both strategies run on the line items of every born-digital dev invoice.

What the desk needs from a table is one row per line item, with its description and its amount together, so that the amount can be checked against the description. A strategy that splits the amount from its description, or merges two items into one row, breaks that link.

[Example: invoice-table-cells](../examples/invoice-table-cells.py)

The lines strategy finds no ruled table on {{out:invoice-table-cells:documents with no ruled table}} documents. Of the {{out:invoice-table-cells:born-digital dev documents}} born-digital dev invoices, {{out:invoice-table-cells:documents with drawn horizontal edges}} draw horizontal rules or shaded rows, but none draws a vertical line between columns, so no drawn lines close an item's cells. The lines strategy therefore holds an item's cells exactly for {{out:invoice-table-cells:ruled rows holding the item's cells exactly}} items.

The text strategy finds rows, because the words in a row line up, and it does return cells. The text strategy infers columns from how words line up, and on these invoices it places column boundaries inside words, so a description comes back cut across two or three cells. Joined without spaces, its cells hold the description for {{out:invoice-table-cells:text strategy rows holding the description when cells are joined without spaces}} items, so the words are there and the cuts between cells are the failure. Joined with spaces, the description and amount share a row for {{out:invoice-table-cells:text strategy rows holding the description and amount}} items.

**Working rule:** On invoices whose tables draw no column lines, we recommend reading line items from pypdf's text lines rather than from pdfplumber's table strategies. Choose a table strategy when the page draws its column lines, and a parser that recovers structure ([chapter 6](../06-recover-layout-and-tables.md#table-structure)) when items span lines or columns. On these invoices pypdf's lines hold each item's description and amount together for {{out:born-digital-unit-tests:table rows}}, and pdfplumber's text strategy does so for {{out:invoice-table-cells:text strategy rows holding the description and amount}}.

## Hidden text {#hidden-text}

Hidden text, in a PDF, is text stored in the file that a person looking at the page doesn't see, such as white text on white or text under an image. A program that extracts text can return it with no sign that it was hidden. This section looks for it in the text layer of born-digital PDFs, because it matters to the desk. A supplier, or anyone who handles the file, can put a bank account in the text layer that differs from the one printed on the page, and the pipeline books whichever one it reads. The field most exposed is `supplier_bank_account`. Hidden text also gets into files in ordinary ways: a template leaves a white line in place, a caption is set at 1 point, too small to read, and a layout pushes a box past the page edge. Four kinds of hidden text are planted in the dev invoices, and they are the kinds this section checks:

- white text, drawn in white
- text under an image, with an opaque image drawn over it
- text set at 1 point, too small to read
- off-page text, placed beyond the page's edge

At 1 point the text is faint, not invisible; the other three do not show at all. Each planted marker is a short code string, placed where its kind says, so the census can find it.

[Example: hidden-text-census](../examples/hidden-text-census.py)

The census plants the strings in {{out:hidden-text-census:planted documents}} dev invoices and runs the four extractors on them. Every extractor emits every planted marker in every planted document. Nothing in an extractor marks a string as hidden: it returns the string, because the string is in the text layer.

The census then checks each planted string with one pdfplumber attribute test per kind of plant:

- size check, for text at two points or smaller: flags {{out:hidden-text-census:pdfplumber size check flags}} of {{out:hidden-text-census:planted strings}} planted strings
- white fill check, for a fill color of white: flags {{out:hidden-text-census:pdfplumber white fill check flags}} of {{out:hidden-text-census:planted strings}} planted strings
- off-page check, for text that starts left of the page or ends right of its width: flags {{out:hidden-text-census:pdfplumber off the page check flags}} of {{out:hidden-text-census:planted strings}} planted strings
- under-image check, for text inside the box of an image on the same page: flags {{out:hidden-text-census:pdfplumber under an image check flags}} of {{out:hidden-text-census:planted strings}} planted strings

No single check flags all of the planted strings. Each check flags one string in each of the {{out:hidden-text-census:planted documents}} planted documents, and no string is flagged by two checks. Together they flag all {{out:hidden-text-census:planted strings flagged by any check}} planted strings, so a pipeline that uses one check misses the rest. The census counts only the planted strings, so it does not measure a check's false flags. On these invoices the white-fill check also flags visible white text on a colored band, so a flag is a reason to look, not a verdict.

The four checks do not cover every way text can be hidden. The off-page check looks only at the left and right edges, which is where the plant sits, and it does not look above or below the page, so text pushed past the top or bottom passes it. The checks also miss text clipped away by a clip path, text drawn in the background's own non-white color, text under a vector shape rather than an image, and text in an optional-content layer.

The census also runs the render-mode check, which reads the content stream's operators and looks for text drawn in render mode 3. It finds {{out:hidden-text-census:documents with render-mode-3 text on page 1}} planted documents with such text on page 1, so none of the planted strings is drawn in that mode. That zero is narrow. The check does not look for the four planted kinds, which the four pdfplumber checks above cover. It also reads only page 1's own content stream.

What a model does with hidden text once it reaches a prompt is the subject of [*Securing LLM Applications and Agents*](https://rollingedition.com/concepts/large-language-models/indirect-prompt-injection), and this chapter does not cover it. Our job is narrower. A pipeline that reads a born-digital document flags text that the page may not show, and sends those documents to a person. The [unit tests](#unit-tests-for-parsed-pages) turn these findings into a yes or no for each document.

## Unit tests for parsed pages {#unit-tests-for-parsed-pages}

This section turns the checks into tests. olmOCR-bench is a public benchmark for parsed pages. Its README names, among its kinds of test, text presence, text absence, natural reading order and table accuracy; it also tests math formulas, which invoices do not need ([olmOCR-bench README](https://github.com/allenai/olmocr/blob/main/olmocr/bench/README.md)). Presence checks that a short passage is in the parsed text. Absence checks that a passage is not there, which is how headers, footers and page numbers that a parser should have dropped are confirmed to be gone. Reading order checks that blocks of text appear in a defined order. Table accuracy checks that a cell holds the expected text and that its neighbors have the properties the table should give it. The bench's dataset is under ODC-BY ([Hugging Face dataset card](https://huggingface.co/datasets/allenai/olmOCR-bench)), and its code is under Apache 2.0. We write our own tests of the same kinds, for our own pages, and ship none of the bench's data.

[Example: born-digital-unit-tests](../examples/born-digital-unit-tests.py)

The tests run on the {{out:born-digital-unit-tests:born-digital dev documents}} born-digital dev invoices, using pypdf's text. Each test gives a yes or no for each document. Presence checks that the invoice number, the supplier's name and the buyer's name appear in the text. Reading order checks that each line-item description appears after the one before it. Absence checks that no planted marker appears in the text. Table rows check that each line item's description and amount appear together on one line of the text. That last test is a line-level check, not the [cell check](#tables-from-positioned-words) of the earlier section. On these invoices it passes for {{out:born-digital-unit-tests:table rows}}, where the text strategy keeps the description and amount together for {{out:invoice-table-cells:text strategy rows holding the description and amount}}, which is why the working rule in that section recommends pypdf's lines.

The results are:

- presence: {{out:born-digital-unit-tests:presence}}
- reading order: {{out:born-digital-unit-tests:reading order}}
- absence: {{out:born-digital-unit-tests:absence}}
- table rows: {{out:born-digital-unit-tests:table rows}}

Presence and reading order hold on every born-digital dev invoice. Absence holds on {{out:born-digital-unit-tests:absence}}: the {{out:hidden-text-census:planted documents}} planted documents are all born-digital, pypdf emits their markers, and the test fails on each of them. So it passes only on the invoices with no plant. The test finds only the strings it is given, so it confirms the census; it does not find hidden text it was not told to look for.

Each test names the error it catches, so when one fails you know what broke. Each count is printed, so a change in an extractor shows up as a changed line that can be compared with the last run. Presence and reading order run on any born-digital invoice. Absence needs the list of markers that the project plants or expects, and table rows need the truth's line items.

These tests are this chapter's measures for the pages it reads. They are not a score of any model's fields, which [chapter 1](../01-receipt-to-checked-fields.md) and [chapter 2](../02-score-extraction-by-field.md) cover. Each test is a rule about the text, written for one way the text can be wrong. A pipeline that adds an extractor, or upgrades one, can run the same tests on the same pages, and a change in the counts is the signal that a parser's output has moved.

Taken together, the sections give one order of decisions. Triage settles which documents are read through a text layer at all. The extractors' texts differ, so they are compared after folding, with pypdf as the default. A table without drawn column lines gives no clean cells: the lines strategy finds no columns to close them, and the text strategy cuts descriptions across cells, so tables get their own working rule. The census shows that a text layer can hold text the page does not show, and the unit tests turn each finding into a yes or no per document. [Chapter 6](../06-recover-layout-and-tables.md#where-layout-helps) reuses these tests. [Chapter 7](../07-read-pages-with-a-vision-model.md#a-vision-model-as-parser) does too. [Chapter 12](../12-keep-the-pipeline-right.md#diff-a-parsers-versions) reruns checks like these when a library or a model changes. [Chapter 5](../05-read-scans-with-ocr.md) starts from the other end, with a document that has no text layer and must be read by an OCR engine.

---
chapter_id: read-scans-with-ocr
---

# Read scans and photos with OCR

A scan or a photograph has no text layer, so an [OCR](../01-receipt-to-checked-fields.md#read-a-receipt-with-ocr) engine has to supply its text, and how much of that text is right depends on the size the page is read at. We score the engine's text against the printed rows it came from, and decide how far a word's confidence score is worth trusting. Every example reads the [dev](../01-receipt-to-checked-fields.md#what-this-chapter-decided) receipts, which are CORD's photographs of printed receipts, and we use them as stand-ins for the field offices' expenses. Every number here says how the engines do on that set; [chapter 2](../02-score-extraction-by-field.md#intervals-over-documents) says how far a sample this size goes.

[Chapter 4](../04-read-born-digital-pdf.md#triage-the-inbox) sorted the finance desk's inbox and found the scanned invoices. Chapter 1's rough pipeline reads its receipt photographs with RapidOCR and passes the text on to the model. This chapter measures how much of that text is right, which rows it misses, and how far the engine's own scores can be relied on for the words it gets wrong. It measures the receipt photographs because a photograph is the harder page image: light, angle and paper all vary. The scanned invoices go through the same engine. Their fields are scored with the other routes in chapter 9's [routes side by side](../09-choose-a-route.md#routes-side-by-side).

## Detect, rotate, recognize {#detect-rotate-recognize}

Optical character recognition (OCR) is turning the text in a picture, such as a scan or a photo of a page, into characters that a program can read. It works from pixels, so it can misread characters or miss them. An OCR engine does this in three stages: it finds the regions that hold text, turns any that are upside down, and reads each one. RapidOCR is our default engine, pinned and licensed as [chapter 1](../01-receipt-to-checked-fields.md#the-rough-pipeline) describes. This chapter runs it on onnxruntime at {{version:onnxruntime}}, which is published under MIT. The models ship inside the RapidOCR wheel.

The models belong to the PP-OCR family. The first PP-OCR paper gives the overall model size of that system, which is small enough to matter here: 3.5M for recognizing 6,622 Chinese characters and 2.8M for recognizing 63 alphanumeric symbols ([Du and colleagues, PP-OCR, arXiv preprint](https://arxiv.org/abs/2009.09941)). PP-OCRv3 later upgraded both the detection and the recognition model of PP-OCRv2 in nine aspects ([Li and colleagues, PP-OCRv3, arXiv preprint](https://arxiv.org/abs/2206.03001)). The pinned release's configuration loads the PP-OCRv6 small detector and recognizer, with the mobile v2.0 direction classifier, and its wheel bundles only those three models.

The engine runs one model for each stage, and the first is the detector. A detector, in text recognition, is the model that finds where text sits in an image and draws a box around each piece. It doesn't read the text: another model, the recognizer, does that. Between the two, a direction classifier tests whether each region's text is upside down, and turns it if so. The recognizer then reads the text in each box. The engine returns, for every box, its text, a score and its position. The rough pipeline joins those boxes into lines, as the boxes-into-lines section describes. This chapter's measurements use the boxes directly, because the measurement needs each box's position.

The pipeline does not turn the page for the engine. The classifier only tells upright text from upside-down text. It does nothing for a page turned a quarter. A photograph taken sideways reads badly, and the section on rotation measures how badly and how far a simple rule can recover it.

Tesseract is here as a second, older engine to measure against. We run it at page segmentation mode 6, which the Tesseract documentation describes as "Assume a single uniform block of text" ([Tesseract command-line usage](https://tesseract-ocr.github.io/tessdoc/Command-Line-Usage.html)). It reads with the tessdata_fast files for English and Indonesian, pinned to a commit that we record beside the files, and those files are Apache-2.0 licensed ([tessdata_fast repository](https://github.com/tesseract-ocr/tessdata_fast)). We ship both files in our examples data folder, so the Tesseract route runs offline. It is called through tesserocr at {{version:tesserocr}}, which is published under the MIT license.

## Character error rate {#character-error-rate}

To say how wrong a reading is, compare what the engine read with what the page printed, and count the edits that turn one into the other. An edit is one character inserted, deleted or replaced. The character error rate (CER) measures the mistakes in text recognized from an image or from speech. It is the smallest number of characters to insert, delete or replace to turn the output into the correct text, divided by the number of characters in the correct text. Here the output is what the engine read, and the correct text is what the page printed. A CER of 6.2% means about six edits for every hundred printed characters. Because inserted characters count too, the rate can go above 1 (100%).

This chapter defines CER in our own metrics code. Spaces are removed from both sides before counting, so a line break or a column gap does not count as an error. The same score also measures a scan with an OCR layer, a page whose text an engine wrote earlier, against the page, so the desk has the choice of trusting that text or reading the page again.

The rate can be measured in two ways, and they answer different questions. A whole-page CER puts the whole page into one string and compares it with the whole printed page, so it counts the order the boxes are put in. A line-matched CER compares each printed row with the boxes that sit on it, so it measures whether each row was read correctly, and the order of rows does not enter. The headline number in this chapter is line-matched.

The pairing rule is short. Each OCR box is assigned to the one printed row it overlaps most. A box that overlaps no row is assigned to none. A printed row takes every box assigned to it, and its characters are compared with those boxes' text, read left to right. A row that gets no box counts all its characters as deletions. A box with no row counts all its characters as insertions.

Each box goes to one row only, so every character is counted once. A box that counted against two rows would have its characters counted twice, and the rate would rise for reasons that have nothing to do with the engine.

The printed rows come from CORD's annotations, and those split a printed row into segments: one for the item count, one for the name and one for the price. An OCR engine often reads the whole row as one box. The pairing therefore merges segments that share more than half the height of the shorter one into one printed row, so the row is the unit on both sides of the comparison. CORD's boxes are in the pixels of the source image, which is larger than the copy we ship, so our `lib` scales them to the copy before it pairs anything.

[Example: cer-two-engines](../examples/cer-two-engines.py)

That pairing runs on {{out:cer-two-engines:receipts}} dev receipts. They have {{out:cer-two-engines:reference lines (printed rows)}} printed rows and {{out:cer-two-engines:reference characters}} characters between them.

RapidOCR gets most characters right when each box is compared with its own row: its line-matched CER is {{out:cer-two-engines:RapidOCR line-matched CER}}. No printed row went unread ({{out:cer-two-engines:reference lines with no OCR box}} rows without a box), but {{out:cer-two-engines:OCR boxes with no reference line}} boxes fell on no printed row, and their characters count as insertions. Line-matched CER measures what the engine read, and the [boxes into lines](#boxes-into-lines) section measures what the order adds.

Tesseract's line-matched CER is {{out:cer-two-engines:Tesseract line-matched CER}}, far higher. This is Tesseract at one setting, with no preprocessing, on color photographs: its documentation advises binarizing and deskewing first, and this chapter tried neither, nor any other page segmentation mode. The number says how far apart the two engines are as run here, not how good Tesseract can be made.

Two engines are shown because they are far apart, and a weaker one shows what a poor fit looks like in the numbers: a high rate at every size, and rows that get no box at all. A desk that picks an engine from a published benchmark should see the gap on its own documents. We use RapidOCR as the default because, run as here, it makes under a tenth of Tesseract's errors on these receipts. Measure both on your own documents before you switch, in the same way.

## Boxes into lines {#boxes-into-lines}

The engine returns boxes with no order, so the pipeline has to impose one. The obvious order is a sort by box center, top to bottom and then left to right. On a receipt it fails: boxes on one printed row come out in the order of their small height differences, so the row is scrambled. On these receipts the whole page in center order scores {{out:boxes-in-row-order:whole-page CER, boxes sorted by center}}, against a line-matched rate of {{out:boxes-in-row-order:RapidOCR line-matched CER}}.

The row join from [chapter 1](../01-receipt-to-checked-fields.md#read-a-receipt-with-ocr) restores the order. It groups the boxes whose tops fall within half a line height of each other into one row, and it reads each row left to right. In that row order the whole page scores {{out:boxes-in-row-order:whole-page CER, boxes in row order}}, a little below the line-matched rate. This chapter gives no reason for that difference. So on a one-column receipt the join solves reading order, and the error that is left is recognition: which characters the engine read wrong.

[Example: boxes-in-row-order](../examples/boxes-in-row-order.py)

The join keeps rows and loses columns. The run makes {{out:boxes-in-row-order:joined lines}} joined lines from the {{out:boxes-in-row-order:receipts}} receipts, and {{out:boxes-in-row-order:joined lines spanning more than one printed row}} of them carry more than one printed row. The line that the rcp-dev-0007 receipt sends the model is one of those: it carries {{out:boxes-in-row-order:printed rows on that joined line}} printed rows, and the model reads it as one row.

The model gets lines, and the measurement uses boxes, so the measurement pairs the engine's boxes with the printed rows, not the joined lines, as the CER section describes. The join is right for the model's input, because a line is the unit a person and a model both read, and joining keeps that input short on long receipts. Where a page has columns and tables, its rows and columns carry the meaning, and that is where order costs most. [Chapter 6](../06-recover-layout-and-tables.md#where-layout-helps) takes up that layout question.

## Render a page at a chosen resolution {#render-a-page-at-a-chosen-resolution}

An OCR engine reads pixels. A letter drawn in few pixels has fewer edges for the engine to tell apart from its neighbors, and the same letter drawn larger has more. Resizing a scan therefore changes what the engine has to work with. Shrinking a scan loses detail the engine cannot get back, even though RapidOCR scales every page to a working size of its own before it detects text. How small a file can go before characters are lost depends on the engine and the scans, so it has to be measured.

[Example: resolution-sweep](../examples/resolution-sweep.py)

The sweep reads ten scans, the first ten dev receipts in sorted order, at four sizes. Each scan is resized so that its longer side is 320, 480 or 640 pixels, with a fixed LANCZOS filter. The fourth size keeps the file's own size. That resize is the only change to the image. RapidOCR then scales each one up to 736 pixels on its shorter side, as it does every page, so the sizes differ only in the detail they keep. Both engines read every size, and each read is scored against the printed rows as [character error rate](#character-error-rate) describes. The reference stays fixed across sizes: the same {{out:resolution-sweep:RapidOCR, reference characters (the same at every size)}} reference characters are scored at every size, so the numbers differ only because the engine read differently.

Read the RapidOCR line first. Its line-matched CER falls from {{out:resolution-sweep:RapidOCR, 320 px, line-matched CER}} at 320 pixels to {{out:resolution-sweep:RapidOCR, 480 px, line-matched CER}} at 480 pixels, and after that it changes far less: {{out:resolution-sweep:RapidOCR, 640 px, line-matched CER}} at 640 pixels and {{out:resolution-sweep:RapidOCR, own size, line-matched CER}} at the file's own size.

Unread rows follow the same shape. There were {{out:resolution-sweep:RapidOCR, 320 px, reference lines with no OCR box}} of them at 320 pixels, {{out:resolution-sweep:RapidOCR, 480 px, reference lines with no OCR box}} at 480, and {{out:resolution-sweep:RapidOCR, 640 px, reference lines with no OCR box}} at 640.

![Line-matched character error rate at four sizes, one line for RapidOCR and one for Tesseract: the RapidOCR line levels off from 480 pixels, and the Tesseract line stays high at every size](../examples/figures/cer-by-resolution.svg "Line-matched CER by image size for each engine")

{{fig:cer-by-resolution}} draws those four sizes for each engine. The RapidOCR line drops steeply from the smallest size and is close to flat from 480 pixels on, with a shallow dip at 640. The Tesseract line stays high at every size.

Tesseract does not recover at any size here. Its line-matched CER is {{out:resolution-sweep:Tesseract, 320 px, line-matched CER}} at 320 pixels and {{out:resolution-sweep:Tesseract, 640 px, line-matched CER}} at 640, and its rates at 480 pixels and at the file's own size sit in the same range. Its unread rows fall with size too, from {{out:resolution-sweep:Tesseract, 320 px, reference lines with no OCR box}} at 320 pixels to {{out:resolution-sweep:Tesseract, 640 px, reference lines with no OCR box}} at 640, which still leaves it far behind RapidOCR at every size.

The decision this gives is about what to keep. Store or send scans no smaller than the start of the flat part of the curve, which is 480 pixels for RapidOCR on these scans, and measure again when the scans or the engine change. The sweep covers ten scans and gives no interval, so it cannot say whether 640 pixels beats 480. The gap between the two is a small part of the drop from 320 pixels, and this sweep cannot separate them.

The own-size column is the baseline a desk gets from files like these by doing nothing. It is our shipped copy, already reduced from CORD's photographs, not a camera's capture. For RapidOCR it lands on the flat part of the curve, beside the 480-pixel and 640-pixel rates, which shows that these scans do not starve the engine at the size of the shipped copy. That holds for these ten scans and nothing wider: the sweep does not test scans from other sources, and a desk with a different camera should run it again on its own images.

## Turn a sideways photograph before reading it {#resolution-and-rotation-measured}

The direction classifier in [detect, rotate, recognize](#detect-rotate-recognize) turns lines upside down and never turns a page a quarter, so this section measures the quarter turn.

Photographs do not always come in upright. A receipt photographed with the camera turned sideways gives the engine text that runs up the page instead of across it.

[Example: rotate-before-reading](../examples/rotate-before-reading.py)

Each of {{out:rotate-before-reading:receipts}} dev receipts is turned a quarter turn clockwise, as a sideways photograph would be, and the sideways image is read in all four quarter turns. A rule then picks one of the four reads: the turn whose read keeps the most characters at confidence 0.8 or more. The rule belongs to this example. No standard supplies it, and the chapter does not present it as the right way to do this.

Whole pages are scored here, not rows, because the rule judges a whole read. Each page is put in the row order of [boxes into lines](#boxes-into-lines) before it is scored.

The result is weak. Against the unrotated photograph's {{out:rotate-before-reading:whole-page CER, unrotated photo}}, the sideways photograph scores {{out:rotate-before-reading:whole-page CER, photo as taken sideways}}. The rule brings that to {{out:rotate-before-reading:whole-page CER, after the picked turn}}. That is better, but it is still well short of the unrotated photograph.

The rule undid the sideways turn on {{out:rotate-before-reading:picks that undo the sideways turn}} of the {{out:rotate-before-reading:receipts}} receipts. On the others it picked a turn that left the text wrong.

So the rule lowers the total error only part of the way back, and it does not recover the page. A rule that picks the right turn on four receipts in ten is not a fix. A method that detects orientation separately, such as Tesseract's orientation and script detection, is the next thing to test. **Working rule:** Ask for upright capture where you control it, and where you don't, test an orientation detector before trusting this rule.

## Trust OCR confidence {#trust-ocr-confidence}

Every box comes with a score from the engine. It is tempting to read the score as the chance that the box is right. A score is not that chance. Guo and colleagues showed that neural networks often state confidences that do not match how often they are right, and they used expected calibration error (ECE), from earlier work, as the summary of the gap ([Guo and colleagues, ICML 2017](https://arxiv.org/abs/1706.04599)). This chapter does not compute ECE. Its question is simpler: how many wrong boxes sit in each band of score?

[Example: confidence-against-errors](../examples/confidence-against-errors.py)

The run reads {{out:confidence-against-errors:receipts}} dev receipts with RapidOCR and counts the {{out:confidence-against-errors:boxes in all}} boxes in three bands. A box counts as right when its text, with spaces removed, appears in the text of the printed row it overlaps most. A box that overlaps no row is wrong. The bands are below 0.80, from 0.80 to below 0.95, and 0.95 or more. Their edges are the chapter's own choice and not a standard. RapidOCR drops any box it scores below 0.5 before returning, so the lowest band runs from 0.50, and the engine's least sure reads appear in this chapter as missing characters, not as wrong boxes.

The check is loose both ways: a box of one or two characters can match its row by chance and count as right, and a right box that spans two rows matches neither and counts as wrong.

The higher the band, the smaller the share of wrong boxes: all {{out:confidence-against-errors:wrong boxes with confidence below 0.80}} of {{out:confidence-against-errors:boxes with confidence below 0.80}} boxes below 0.80 are wrong, {{out:confidence-against-errors:wrong boxes with confidence from 0.80 to below 0.95}} of {{out:confidence-against-errors:boxes with confidence from 0.80 to below 0.95}} in the middle band, and {{out:confidence-against-errors:wrong boxes with confidence 0.95 or more}} of {{out:confidence-against-errors:boxes with confidence 0.95 or more}} at 0.95 or more. Even among the boxes the engine is surest of, some are wrong.

In this run, boxes with higher scores were wrong less often, though only {{out:confidence-against-errors:boxes below 0.95 sent to a person}} of the {{out:confidence-against-errors:boxes in all}} boxes fall below 0.95, so the order is a reading of these counts, not a measured property. The counts do not support reading a score as a probability. A box at 0.97 can still be wrong, and a field read from one box needs a check against the page before anyone relies on it. [Chapter 8](../08-check-values-against-the-page.md#a-confidence-for-each-field) turns OCR confidence into a [confidence for each field](#a-confidence-for-each-field), and that is where this matters most.

A threshold is the point where the system stops trusting a box. Chapter 8 uses one to send doubtful documents to a person. A cut at 0.95 would send {{out:confidence-against-errors:boxes below 0.95 sent to a person}} boxes to a person, {{out:confidence-against-errors:of those, wrong}} of them wrong and {{out:confidence-against-errors:of those, right}} right, and it would let {{out:confidence-against-errors:wrong boxes at 0.95 or more that pass}} wrong boxes through.

**Working rule:** A box score can order the review queue, but no cut on it catches every wrong box, so amounts still go through the arithmetic in [chapter 8](../08-check-values-against-the-page.md#check-the-arithmetic).

## The characters money breaks {#the-characters-money-breaks}

A character error rate counts every character the same. A wrong letter in a supplier's name and a wrong digit in a total each count as one edit. Only one of them changes what the desk pays.

In an amount, the characters carry the value. Our amount rules read a dot or a comma as either a thousands separator or a decimal mark, and the normalizer's rule for each currency settles which. An engine that loses one digit after a separator can turn `45.500` into `45.50`. The IDR rule reads that as a decimal part, so the amount goes from IDR {{out:amounts-misread:mechanism, 45.500 reads as}} to IDR {{out:amounts-misread:mechanism, 45.50 reads as}}. A single wrong digit can change an amount by any amount at all. Dropping or swapping a thousands separator changes nothing in IDR, since `45.500`, `45,500` and `45500` are all the same amount. Either error is one edit in the count, and the count gives no sign that it cost money.

[Example: amounts-misread](../examples/amounts-misread.py)

This check takes the price segments on the {{out:amounts-misread:receipts}} dev receipts that the IDR rules accept and that carry a thousands or decimal mark. CORD splits a price from its name, so a price is its own segment, where a printed row can hold a name and a count as well. Of the {{out:amounts-misread:amount segments on the page}} amount segments, {{out:amounts-misread:amount segments read to the right value}} were read to the right value, so {{out:amounts-misread:share of amount segments read wrong}} were read wrong.

Their line-matched CER was {{out:amounts-misread:line-matched CER, amount segments}}, against {{out:amounts-misread:line-matched CER, other segments}} on the other segments. A low rate on amounts does not make them safe: the rate says how many characters are wrong, not which amounts are, and a single wrong digit is enough to change an amount.

**Working rule:** Use OCR text for a receipt's amounts only after the arithmetic checks them: the line amounts have to add up to the subtotal, and the total has to be found on the page. Send any amount that fails either check to a person. [Chapter 8](../08-check-values-against-the-page.md#check-the-arithmetic) builds the arithmetic check, and its [find-each-value check](../08-check-values-against-the-page.md#find-each-value-on-the-page) finds the total on the page. Those are the points where the amounts that OCR gets wrong are caught.

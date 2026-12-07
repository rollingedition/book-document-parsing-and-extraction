"""The text layer of a PDF, the page render, and the chapter 1 invoice input. Introduced in chapter 1 (text layer)
and used by chapter 4 onward.

Born-digital invoices read through pypdf's text layer. Scanned invoices are rendered at 200 DPI (the scan simulation),
RGB, and read with RapidOCR, one page after another. The recordings and the examples call `invoice_text`, so a
recorded reply's input is the text an example computes.
"""
from lib.ocr import ocr_lines

SCAN_DPI = 200


def text_layer(path):
    from pypdf import PdfReader

    return "\n".join((page.extract_text() or "") for page in PdfReader(path).pages)


def render_pages(path, dpi=SCAN_DPI):
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(path)
    scale = dpi / 72
    for i in range(len(pdf)):
        yield pdf[i].render(scale=scale, may_draw_forms=False).to_pil().convert("RGB")


def invoice_text(doc):
    """doc: one entry from cases.load_invoices(). Born-digital: text layer. Scanned or photographed: OCR of the render."""
    if doc["class"] == "born-digital":
        return text_layer(doc["pdf_path"])
    pages = []
    for page in render_pages(doc["pdf_path"]):
        pages.append("\n".join(text for text, *_ in ocr_lines(page)))
    return "\n".join(pages)


def page_text_layer(path, number=0):
    """The text layer of one page (0-based), as pypdf extracts it. Chapter 1's example reads page 1 of an invoice."""
    from pypdf import PdfReader

    return PdfReader(path).pages[number].extract_text() or ""


# Chapter 4: the four extractors, one page at a time, and the render-mode check.
EXTRACTORS = ("pypdf", "pdfplumber", "pypdfium2", "playa")


def extract_page(name, path, number=0):
    """The text of one page (0-based) as the named extractor reads it. Each extractor is imported when it's asked for."""
    if name == "pypdf":
        from pypdf import PdfReader

        return PdfReader(path).pages[number].extract_text() or ""
    if name == "pdfplumber":
        import pdfplumber

        with pdfplumber.open(path) as pdf:
            return pdf.pages[number].extract_text() or ""
    if name == "pypdfium2":
        import pypdfium2 as pdfium

        return pdfium.PdfDocument(path)[number].get_textpage().get_text_range()
    if name == "playa":
        import playa

        with playa.open(path) as pdf:
            return pdf.pages[number].extract_text() or ""
    raise ValueError(f"no extractor named {name}")


def render_mode_three(path, number=0):
    """Text-showing operators drawn in render mode 3 (invisible) on one page, read from the content stream.
    pdfplumber's chars carry no render mode, so the count comes from the operators."""
    from pypdf import PdfReader

    mode, count = 0, 0
    for operands, op in PdfReader(path).pages[number].get_contents().operations:
        if op == b"Tr":
            mode = int(operands[0])
        elif op in (b"Tj", b"TJ", b"'", b'"') and mode == 3:
            count += 1
    return count


def triage_page(doc):
    """Per page of one dev invoice: (class, text characters, the largest image's share of the page, render-mode-3
    operators). Triage reads these measurements before it chooses a reader."""
    import pdfplumber

    out = []
    with pdfplumber.open(doc["pdf_path"]) as pdf:
        for i, page in enumerate(pdf.pages[: doc["pages"]]):
            chars = sum(c["text"].strip() != "" for c in page.chars)
            area = page.width * page.height
            cover = max([(im["x1"] - im["x0"]) * (im["bottom"] - im["top"]) / area for im in page.images] or [0])
            out.append((doc["class"], chars, min(cover, 1.0), render_mode_three(doc["pdf_path"], i)))
    return out


def triage_verdict(rows):
    """The triage rule over one document's pages: invisible (render mode 3) text on a page with text is an OCR layer;
    text on every page with no large image over it is born-digital; no text at all is an image only; anything else is
    unclear."""
    if any(chars and mode3 for _, chars, _, mode3 in rows):
        return "scan with an OCR layer"
    if all(chars and cover < 0.5 for _, chars, cover, _ in rows):
        return "born-digital"
    return "image only" if not any(chars for _, chars, _, _ in rows) else "unclear"

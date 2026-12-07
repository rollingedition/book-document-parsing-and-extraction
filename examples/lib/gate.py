"""The limits and planted files for limits-refuse-oversize.

Introduced in chapter 12. This module holds the limits: the page count, the file size and the document timeout that
the book sets on Docling itself, with one converter per timeout, and the small test files that each limit is checked on.
"""
import functools
import os

from docling.datamodel.base_models import InputFormat
from docling.document_converter import DocumentConverter, PdfFormatOption
from reportlab.pdfgen import canvas

from lib import layout

MAX_NUM_PAGES = 5  # a file with more pages is refused before parsing; Docling's own default is no limit
MAX_FILE_SIZE = 5000  # bytes; a larger file is refused before parsing, and the planted files sit on either side of it
TIMEOUT_SECONDS = 0.5  # short on purpose: any page takes longer, so the timeout example always hits it
GENEROUS_TIMEOUT_SECONDS = 120  # the budget for a file that must finish, far above the time the planted files take


@functools.lru_cache(maxsize=None)
def converter(document_timeout):
    """The book's pipeline options with one document timeout, in seconds. Built once per timeout: loading the models
    takes seconds, so each example converts through the same converter every time."""
    opts = layout.options()
    opts.document_timeout = document_timeout  # Docling's default is None: a document may run for as long as it likes
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})


def planted(folder, name, pages, size=(612, 792), lines=1, compressed=True):
    """A small harmless PDF of test text, no personal data, written into folder. Uncompressed text makes it larger."""
    path = os.path.join(folder, name)
    c = canvas.Canvas(path, pagesize=size, pageCompression=compressed)
    for _ in range(pages):
        for k in range(lines):
            c.drawString(72, 700 - 12 * k, "Planted test text, no personal data.")
        c.showPage()
    c.save()
    return path


def planted_files(folder):
    """The limits example's planted files, keyed by case ID: six pages (over MAX_NUM_PAGES), a text-heavy page over
    MAX_FILE_SIZE, five pages for the timeout, and one page declaring a 3000 pt square."""
    return {
        "pages-over-limit": planted(folder, "six.pdf", 6),
        "size-over-limit": planted(folder, "large.pdf", 1, lines=150, compressed=False),
        "timeout": planted(folder, "five.pdf", 5),
        "declared-large-page": planted(folder, "declared.pdf", 1, size=(3000, 3000)),
    }

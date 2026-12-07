"""Docling's standard pipeline with the book's options in one place (table structure on, TableFormer accurate, remote
services off, threads, artifacts path), and the JSON export with names and hashes stripped.

Introduced in chapter 6. Models load from the pinned revisions in models.toml, read from the offline cache: no call
reaches the Hub. Docling's own default for the table model is the tag `v2.3.0`, which the cache does not hold by name,
so the book passes the snapshot folder itself.
"""
import functools
import gzip
import json
import os
import re
import tempfile
from collections import Counter
from pathlib import Path

import huggingface_hub  # lib first: threads are fixed before this import
import numpy
from huggingface_hub import snapshot_download

from lib import SEED, cases, metrics

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
from docling.document_converter import DocumentConverter, ImageFormatOption, PdfFormatOption
from docling_core.types.doc import DoclingDocument
from lib.figures import ACCENT, INK, MUTED, new_figure
import pdfplumber
from matplotlib.patches import Patch, Rectangle

MODELS_REPO, MODELS_REV = "docling-project/docling-models", "fc0f2d45e2218ea24bce5045f58a389aed16dc23"
LAYOUT_REPO, LAYOUT_REV = "docling-project/docling-layout-heron", "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8"
RECORDED = Path(__file__).resolve().parent.parent / "data" / "recorded" / "docling-current"  # the current pin's output


def artifacts_path():
    """A folder that holds the two pinned repositories under Docling's own names, each a link to its snapshot in the
    offline cache. Docling looks for `docling-project--<name>` under the path it is given. The folder is made in the
    temporary folder, so the cache itself can be read-only."""
    folder = Path(tempfile.gettempdir()) / "docling-artifacts"  # the links are written here; the cache is only read
    folder.mkdir(parents=True, exist_ok=True)
    for repo, rev in ((MODELS_REPO, MODELS_REV), (LAYOUT_REPO, LAYOUT_REV)):
        target = snapshot_download(repo, revision=rev, local_files_only=True)
        link = folder / repo.replace("/", "--")
        if link.is_symlink() and (not link.exists() or os.readlink(link) != str(target)):
            link.unlink()  # a moved pin or an evicted snapshot: point the link at the pinned snapshot again
        if not link.exists():
            link.symlink_to(target, target_is_directory=True)
    return str(folder)


def options(image=False):
    """The pipeline options. A page image has no text layer and OCR is off, so every text cluster would be empty and
    dropped; for an image the book keeps the empty clusters, so the boxes with their labels are still there."""
    opts = PdfPipelineOptions()
    opts.do_table_structure = True
    opts.table_structure_options.mode = TableFormerMode.ACCURATE
    opts.enable_remote_services = False
    opts.allow_external_plugins = False
    opts.do_ocr = False  # the text layer is read; no OCR engine is loaded
    opts.artifacts_path = artifacts_path()
    spec = opts.layout_options.model_spec  # Heron by default, on the moving revision `main`
    assert spec.repo_id == LAYOUT_REPO
    # The pin is the snapshot the link in artifacts_path points at; with that path set, this revision is not read.
    opts.layout_options.model_spec = spec.model_copy(update={"revision": LAYOUT_REV})
    opts.layout_options.keep_empty_clusters = image
    return opts


@functools.lru_cache(maxsize=1)
def converter():
    """One converter with the book's options, for PDFs and for page images. Built once: loading the models takes
    seconds, so every document in an example goes through this same converter."""
    return DocumentConverter(format_options={
        InputFormat.PDF: PdfFormatOption(pipeline_options=options()),
        InputFormat.IMAGE: ImageFormatOption(pipeline_options=options(image=True)),
    })


def convert(path, max_pages):
    """Converts one file, refusing more than max_pages pages (Docling raises ConversionError above it)."""
    return converter().convert(str(path), max_num_pages=max_pages).document


def label_counts(doc):
    """Elements by label, sorted: the layout's labels, with tables and pictures counted in their own kind."""
    counts = Counter(str(item.label.value if hasattr(item.label, "value") else item.label)
                     for item, _ in doc.iterate_items())
    return sorted(counts.items())


def export_clean(doc):
    """The JSON export with the file's name and binary hash removed, so the output holds no name or hash."""
    data = doc.export_to_dict()
    data.pop("origin", None)
    return data


MARKERS = ("HIDDEN-01", "HIDDEN-02", "HIDDEN-03", "HIDDEN-04")  # the probe fixtures' planted strings


def sample(page_budget):
    """Born-digital dev invoices drawn by the book's seed, taken in that order while their pages fit the budget.
    Returns (documents, pages, documents in the split), the documents sorted by ID."""
    docs = cases.load_invoices("dev", cls="born-digital")
    order = numpy.random.default_rng(SEED).permutation(len(docs))  # the seed sets the order, the budget sets the size
    chosen, pages = [], 0
    for i in order:
        if pages + docs[i]["pages"] <= page_budget:
            chosen.append(docs[i])
            pages += docs[i]["pages"]
    return sorted(chosen, key=lambda d: d["id"]), pages, len(docs)


def unit_tests(text, truth):
    """Chapter 4's four tests on one document's text (the same rules as born-digital-unit-tests): presence, reading
    order, absence, and table rows counted. A row holds the description and the amount, in one line of the text."""
    flat = " ".join(text.split())  # one run of words, so a line break can't split a match
    names = (truth["invoice_number"], truth["supplier_name"], truth["buyer_name"])
    pos, ordered = 0, True  # each description must be found after the one before it
    for item in truth["line_items"]:
        found = flat.find(" ".join(item["description"].split()), pos)
        ordered = ordered and found >= 0
        pos = found + len(item["description"]) if found >= 0 else pos
    rows = 0
    for item in truth["line_items"]:
        want = re.sub(r"\D", "", item["amount"])  # digits only: 1,234.56 and 123456 match
        rows += any(item["description"] in line and any(re.sub(r"\D", "", t) == want for t in line.split())
                    for line in text.split("\n"))
    return {"presence": all(" ".join(v.split()) in flat for v in names), "reading order": ordered,
            "absence": not any(m in text for m in MARKERS), "rows": rows, "items": len(truth["line_items"])}


STYLE = {"section_header": (ACCENT, "-"), "text": (INK, "--")}  # one line style per label, as well as a colour


def truth_region(pdf_path, values):
    """Page 1's words that match the truth's values: the box that spans them as (left, top, right, bottom) in points,
    top-left origin, the count of matched words, and the page's width and height."""
    with pdfplumber.open(pdf_path) as pdf:
        page = pdf.pages[0]
        hits = [w for w in page.extract_words() if w["text"] in values]
    box = (min(w["x0"] for w in hits), min(w["top"] for w in hits), max(w["x1"] for w in hits),
           max(w["bottom"] for w in hits))
    return box, len(hits), page.width, page.height


def page_figure(doc, region, size):
    """One converted page drawn with paths only: its outline, each layout box in its label's style, and the truth
    table's region dotted. The legend sits under the page, clear of the boxes. Returns the figure and the boxes drawn."""
    width, height = size
    page = doc.pages[1]
    boxes = [item for item, _ in doc.iterate_items() if item.prov and item.prov[0].page_no == 1]
    fig, ax = new_figure()
    ax.add_patch(Rectangle((0, 0), width, height, fill=False, edgecolor=MUTED, linewidth=0.8))
    for item in boxes:
        box = item.prov[0].bbox.to_top_left_origin(page.size.height)
        colour, style = STYLE.get(item.label.value, (MUTED, "-."))
        ax.add_patch(Rectangle((box.l, box.t), box.r - box.l, box.b - box.t, fill=False, edgecolor=colour,
                               linestyle=style))
    x0, top, x1, bottom = region
    ax.add_patch(Rectangle((x0, top), x1 - x0, bottom - top, fill=False, edgecolor=MUTED, hatch="////", linewidth=0.8))
    ax.set_xlim(0, width)
    ax.set_ylim(height * 1.35, 0)  # room under the page for the legend
    ax.set_aspect("equal")
    ax.set_axis_off()
    handles = [Patch(fill=False, edgecolor=c, linestyle=s, label=f"layout box: {k}") for k, (c, s) in STYLE.items()]
    handles.append(Patch(fill=False, edgecolor=MUTED, hatch="////", label="line items in the truth (no table found)"))
    ax.legend(handles=handles, loc="lower center", ncol=1, fontsize=7, frameon=False)
    return fig, boxes


def missed_table_figure(doc, converted):
    """The figure for one invoice: the truth's line-item words located on page 1, then the page drawn with its layout
    boxes over them. Returns the figure, the matched word count and the boxes drawn."""
    values = {w for it in cases.truth_fields(doc)["line_items"] for f in FIELDS for w in it[f].split() if len(w) >= 4}
    region, hits, width, height = truth_region(doc["pdf_path"], values)
    fig, boxes = page_figure(converted[doc["id"]], region, (width, height))
    return fig, hits, boxes


TEXT = {"vertical_strategy": "text", "horizontal_strategy": "text"}  # chapter 4's method: no rules, columns inferred
FIELDS = ("description", "quantity", "unit_price", "amount")


def score_tables(sample, source=None):
    """Cell F1 per document for Docling's TableFormer and for pdfplumber's text strategy, on each document's line items.
    Returns the per-document tallies, the paired F1 differences, the tables Docling found, the documents where it found
    none, the documents where its F1 is higher, and the converted documents by ID."""
    tally = {"truth": [], "docling": [], "plumber": []}  # per document: (matched, output cells, truth cells)
    diffs, tables, no_table, higher, converted = [], 0, 0, 0, {}
    for d in sample:
        truth = [it[f] for it in cases.truth_fields(d)["line_items"] for f in FIELDS]
        doc = converted[d["id"]] = source(d) if source else convert(d["pdf_path"], d["pages"])
        tables += len(doc.tables)
        no_table += not doc.tables
        docling = [c.text for t in doc.tables for c in t.data.table_cells]
        with pdfplumber.open(d["pdf_path"]) as pdf:
            plumber = [cell or "" for p in pdf.pages[: d["pages"]] for t in p.extract_tables(TEXT) for row in t for cell in row]
        a, b = metrics.cell_counts(docling, truth), metrics.cell_counts(plumber, truth)
        tally["docling"].append(a)
        tally["plumber"].append(b)
        tally["truth"].append(metrics.truth_cell_count(truth))
        diffs.append(metrics.cell_f1(*a) - metrics.cell_f1(*b))  # paired: the same document under both methods
        higher += diffs[-1] > 0
    return tally, diffs, tables, no_table, higher, converted


def doctags_markdown(text, name):
    """One page's DocTags, as granite-docling-258M writes them, read back offline into Markdown with no page image: the
    layout the DocTags carry, exported as the Markdown chapter 4's tests read. Introduced in chapter 7."""
    from docling_core.types.doc.document import DocTagsDocument, DoclingDocument
    doc = DoclingDocument.load_from_doctags(DocTagsDocument.from_doctags_and_image_pairs([text], None),
                                            document_name=name)
    return doc.export_to_markdown()


def recorded(doc_id):
    """One document as the current pin recorded it, read back as a DoclingDocument. The export has no origin: it was
    stripped when the recording was made, so the document is built without one."""
    row = json.load(gzip.open(RECORDED / f"{doc_id}.json.gz", "rt", encoding="utf-8"))
    return DoclingDocument.model_validate(row["document"])


def score_tables_recorded(sample):
    """score_tables on the current pin's recorded documents, not on a live conversion: the same scores, read from the
    recording the table and unit-test examples share."""
    return score_tables(sample, source=lambda d: recorded(d["id"]))

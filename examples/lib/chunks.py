"""The chunkers: the retrievable units a parsed document yields, each with its provenance.

Introduced in chapter 10. A research page's recorded DoclingDocument yields five kinds of unit: a page, an element (one
text item), a section (a heading and what follows it), a table (its Markdown, header row first) and the chunks of
Docling's HybridChunker, run with the pinned tokenizer and an explicit token limit. Every unit keeps the document ID,
the page it came from and its box, the union of its items' boxes in the page's own coordinates.

Each recording is a one-page DoclingDocument that numbers its page 1, so the source page is read from the page ID:
`...-p022` is page 22.
"""
import functools
import gzip
import json
import tomllib
from collections import namedtuple
from dataclasses import dataclass
from pathlib import Path

from lib import layout  # the book's Docling module: the pinned model revisions and the offline artifacts path

from huggingface_hub import snapshot_download
from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
from docling.document_converter import DocumentConverter, ImageFormatOption
from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from docling_core.types.doc import DoclingDocument, SectionHeaderItem, TableItem, TextItem

EXAMPLES = Path(__file__).resolve().parent.parent
RECORDED = EXAMPLES / "data" / "recorded" / "docling-research"
RESEARCH_IMAGES = EXAMPLES / "data" / "research" / "images"
TOKENIZER_REPO = "sentence-transformers/all-MiniLM-L6-v2"
# A stated limit for this chapter, not tuned on the research queries. The pinned model's own max_seq_length is not in
# models.toml, so the book does not claim it equals this number.
MAX_TOKENS = 256
KINDS = ("page", "element", "section", "table", "hybrid")

Page = namedtuple("Page", "page_id doc_id page document")


@dataclass(frozen=True)
class Unit:
    """One retrievable unit. `box` is (left, top, right, bottom) in the page's coordinates, or None when no item has one."""
    kind: str
    unit_id: str
    doc_id: str
    page: int
    box: tuple | None
    text: str
    tokens: int


def _pinned_revision(repo):
    for model in tomllib.loads((EXAMPLES / "models.toml").read_text(encoding="utf-8"))["model"]:
        if model["repo"] == repo:
            return model["revision"]
    raise KeyError(repo)


@functools.lru_cache(maxsize=1)
def tokenizer():
    """The pinned MiniLM tokenizer, read from the offline cache by its pinned revision, with the token limit set."""
    folder = snapshot_download(TOKENIZER_REPO, revision=_pinned_revision(TOKENIZER_REPO), local_files_only=True)
    return HuggingFaceTokenizer.from_pretrained(model_name=folder, max_tokens=MAX_TOKENS)


def count_tokens(text):
    """Tokens the pinned tokenizer counts in `text`, without its special tokens."""
    return tokenizer().count_tokens(text)


def make_chunker():
    """Docling's HybridChunker with the pinned tokenizer; its limit is the tokenizer's `max_tokens`."""
    return HybridChunker(tokenizer=tokenizer())


def pages():
    """Every recorded research page, sorted by page ID. Each DoclingDocument is loaded from its recording."""
    out = []
    for path in sorted(RECORDED.glob("*.json.gz")):
        row = json.load(gzip.open(path, "rt", encoding="utf-8"))
        doc_id, _, number = row["page_id"].rpartition("-p")
        document = DoclingDocument.model_validate(row["document"])
        assert list(document.pages) == [1], row["page_id"]  # a one-page recording: its page is page 1
        out.append(Page(row["page_id"], doc_id, int(number), document))
    return out


def _box(items):
    boxes = [prov.bbox for item in items for prov in (item.prov or [])]
    if not boxes:
        return None
    return (round(min(b.l for b in boxes), 1), round(min(min(b.t, b.b) for b in boxes), 1),
            round(max(b.r for b in boxes), 1), round(max(max(b.t, b.b) for b in boxes), 1))


def _text(item, document):
    return item.export_to_markdown(document) if isinstance(item, TableItem) else item.text


def _unit(kind, index, page, items, text):
    return Unit(kind, f"{page.page_id}#{kind}-{index:03d}", page.doc_id, page.page, _box(items), text,
                count_tokens(text))


def _body(page):
    return [item for item, _ in page.document.iterate_items()]


def page_units(page):
    """One unit: the whole page as Markdown, with its box the union of every item on the page."""
    return [_unit("page", 0, page, _body(page), page.document.export_to_markdown())]


def element_units(page):
    """One unit per text item, headings and list items included; tables and pictures are other kinds."""
    items = [i for i in _body(page) if isinstance(i, TextItem) and i.text.strip()]
    return [_unit("element", n, page, [item], item.text) for n, item in enumerate(items)]


def section_units(page):
    """One unit per section: a heading and the text and tables after it, up to the next heading. Text before the first
    heading is a section of its own. A section never crosses a page, since each recording is one page."""
    groups, current = [], []
    for item in _body(page):
        if isinstance(item, SectionHeaderItem) and current:
            groups.append(current)
            current = []
        if isinstance(item, (TextItem, TableItem)):
            current.append(item)
    if current:
        groups.append(current)
    units = []
    for items in groups:
        text = "\n\n".join(t for t in (_text(i, page.document) for i in items) if t.strip())
        if text:
            units.append(_unit("section", len(units), page, items, text))
    return units


def table_units(page):
    """One unit per table: its Markdown with the header row first. A table split across HybridChunker's chunks repeats
    this header in every piece (`repeat_table_header`), which the hybrid units show."""
    tables = [i for i in _body(page) if isinstance(i, TableItem)]
    return [_unit("table", n, page, [t], t.export_to_markdown(page.document)) for n, t in enumerate(tables)]


def hybrid_units(page, chunker=None):
    """HybridChunker's chunks for the page, each as it is embedded: its headings first. Every chunk's page is the
    page the recording came from, and its box is the union of the boxes of the items it holds."""
    chunker = chunker or make_chunker()
    units = []
    for n, chunk in enumerate(chunker.chunk(dl_doc=page.document)):
        text = chunker.contextualize(chunk=chunk)
        units.append(Unit("hybrid", f"{page.page_id}#hybrid-{n:03d}", page.doc_id, page.page,
                          _box(chunk.meta.doc_items), text, count_tokens(text)))
    return units


def all_units(page, chunker=None):
    """Every kind of unit for one page, as a dict keyed by KINDS."""
    chunker = chunker or make_chunker()
    return {"page": page_units(page), "element": element_units(page), "section": section_units(page),
            "table": table_units(page), "hybrid": hybrid_units(page, chunker)}


@functools.lru_cache(maxsize=1)
def _converter():
    """The converter the recordings used for their page images: RapidOCR on, since these pages have no text layer.
    layout.options turns OCR off for images, so this converter sets its own options, with the recording's."""
    opts = PdfPipelineOptions()
    opts.do_table_structure = True
    opts.table_structure_options.mode = TableFormerMode.ACCURATE
    opts.enable_remote_services = False
    opts.allow_external_plugins = False
    opts.do_ocr = True
    opts.artifacts_path = layout.artifacts_path()
    spec = opts.layout_options.model_spec
    opts.layout_options.model_spec = spec.model_copy(update={"revision": layout.LAYOUT_REV})
    opts.accelerator_options = AcceleratorOptions(num_threads=2, device="cpu")
    return DocumentConverter(format_options={InputFormat.IMAGE: ImageFormatOption(pipeline_options=opts)})


def convert_live(page_id):
    """Converts one research page image now and returns its clean export, the same as the recording's: the file's name
    stays, and the origin is removed."""
    document = _converter().convert(str(RESEARCH_IMAGES / f"{page_id}.jpg")).document
    data = document.export_to_dict()
    data.pop("origin", None)
    return json.loads(json.dumps(data))


def recorded_export(page_id):
    """The recorded clean export of one page, as the recording stored it."""
    row = json.load(gzip.open(RECORDED / f"{page_id}.json.gz", "rt", encoding="utf-8"))
    return row["document"]


def matches_recording(page_id):
    """True when the live conversion of the page equals its recording, export for export."""
    return convert_live(page_id) == recorded_export(page_id)


PPLX_CHUNKS = EXAMPLES / "data" / "recorded" / "pplx-chunks"


def recorded_units():
    """The encoded units of the pplx-chunks recording, {unit ID: row}. A row holds the page ID, the kind and the SHA-256
    of the unit's text, which the recording keeps in place of the text."""
    rows = (json.loads(line) for line in (PPLX_CHUNKS / "units.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip())
    return {row["unit_id"]: row for row in rows}


def text_sha256(text):
    """The SHA-256 of a unit's text, UTF-8 encoded, as the recording's units.jsonl writes it."""
    import hashlib
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def page_best_scores(unit_scores, unit_ids, unit_page, page_ids):
    """Each page's score for each query: the best MaxSim of the page's units. `unit_scores` is {query ID: array over
    unit_ids, in that order}, as `pages.scores` returns it. A page with no unit of the kind scores minus infinity, so it
    ranks last. Returns {query ID: array over page_ids}."""
    import numpy
    index = {page_id: n for n, page_id in enumerate(page_ids)}
    owner = numpy.array([index[unit_page[unit_id]] for unit_id in unit_ids])  # the page each unit belongs to
    out = {}
    for query_id, row in unit_scores.items():
        best = numpy.full(len(page_ids), -numpy.inf)
        numpy.maximum.at(best, owner, row)  # the best unit per page, unit by unit
        out[query_id] = best
    return out


def recall_at(score_row, page_ids, grades, k):
    """Recall at k for one query: the share of the query's relevant pages in the top k. Ties go to page-ID order, as
    `pages.ranking_metrics` breaks them."""
    import numpy
    order = [page_ids[i] for i in numpy.argsort(-score_row, kind="stable")]
    relevant = {page_id for page_id, grade in grades.items() if grade > 0}
    return len(relevant.intersection(order[:k])) / len(relevant)


def kind_page_scores(query_vectors, kind):
    """MaxSim of each query against each research page, through one kind of unit, {query ID: array over the pages' ID
    order}. The page's score is its best unit's. The page Markdown kind reads the pplx-text recording, the rest read the
    pplx-chunks units; a page with no unit of the kind scores minus infinity."""
    from lib import pages as sample  # the research sample; this module's own pages() is the Docling loader
    page_ids = list(sample.pages())
    if kind == "markdown":
        return sample.scores(query_vectors, sample.vectors("pplx-text", "markdown"))
    units = sample.vectors("pplx-chunks", "chunks")
    rows = recorded_units()
    ids = [unit_id for unit_id in units if rows[unit_id]["kind"] == kind]
    unit_page = {unit_id: rows[unit_id]["page_id"] for unit_id in units}
    scores = sample.scores(query_vectors, {unit_id: units[unit_id] for unit_id in ids})
    return page_best_scores(scores, ids, unit_page, page_ids)

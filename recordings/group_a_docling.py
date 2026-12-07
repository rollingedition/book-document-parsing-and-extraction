"""Group A, steps 1 and 2: Docling conversions with the book's pinned models, run as `python group_a_docling.py research`,
`... scans` or `... invoices`.

Settings in both: Docling 2.155.0 (docling-slim), table structure on with TableFormer accurate and the pinned Heron
layout model, 2 threads, remote services off, OCR with Docling's default engine. Each item writes one gzipped JSON
holding its Markdown, its clean DoclingDocument export, and its conversion time.

research: the research sample's page images in examples/data/research/images, one page each. Only 60 of the sample's
386 pages have an image in the book; the rest are listed in the manifest, not converted.
scans: the 20 scanned dev invoices, each converted whole (their PDFs).
invoices: the 20 born-digital and 20 photographed dev invoices, each converted whole the same way as scans (their PDFs);
recorded as docling-invoices, so the two together cover the 40 dev invoices that have no text layer or a photo.
"""
import gzip
import importlib.metadata
import json
import sys
import time
from pathlib import Path

import group_a_common as common  # first: threads and offline settings before the numerical libraries load

from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
from docling.document_converter import DocumentConverter, ImageFormatOption, PdfFormatOption
from recorded import Recording

RESEARCH = common.DATA / "research"
MODEL_LICENCES = {"tableformer": "cdla-permissive-2.0", "heron": "apache-2.0"}


def options():
    opts = PdfPipelineOptions()
    opts.do_table_structure = True
    opts.table_structure_options.mode = TableFormerMode.ACCURATE
    opts.enable_remote_services = False
    opts.allow_external_plugins = False
    opts.do_ocr = True  # Docling's default OCR engine: the scans have no text layer, the research images none either
    opts.artifacts_path = common.artifacts_path()
    spec = opts.layout_options.model_spec
    assert spec.repo_id == common.LAYOUT_REPO
    opts.layout_options.model_spec = spec.model_copy(update={"revision": common.LAYOUT_REV})
    opts.accelerator_options = AcceleratorOptions(num_threads=common.THREADS, device="cpu")
    return opts


def converter():
    opts = options()
    return DocumentConverter(format_options={
        InputFormat.PDF: PdfFormatOption(pipeline_options=opts),
        InputFormat.IMAGE: ImageFormatOption(pipeline_options=opts),
    })


def convert_to(conv, path, out, key, extra):
    t0 = time.perf_counter()
    doc = conv.convert(str(path)).document
    seconds = round(time.perf_counter() - t0, 2)
    row = {key: extra, "markdown": doc.export_to_markdown(), "document": common.clean_docling(doc),
           "seconds": seconds}
    with gzip.open(out / f"{extra}.json.gz", "wt", encoding="utf-8") as fh:
        json.dump(row, fh, ensure_ascii=False, sort_keys=True)
    return seconds


def manifest_common():
    """The manifest fields every Docling recording shares (model, revision, licence, engine, settings, machine)."""
    engine = PdfPipelineOptions().ocr_options.kind  # Docling's default OCR engine, read without loading models
    return {"model": "docling-project/docling-layout-heron + docling-project/docling-models (TableFormer accurate)",
            "model_version": f"layout {common.LAYOUT_REV}; models {common.MODELS_REV}",
            "licence": "apache-2.0 (Heron); cdla-permissive-2.0 (TableFormer); OCR engine per its package",
            "docling": importlib.metadata.version("docling-slim"), "ocr_engine": engine,
            "ocr_resolved": "rapidocr, onnxruntime backend (the log names it; the rapidocr models ship in its package)",
            "settings": {"do_table_structure": True, "table_mode": "accurate", "do_ocr": True,
                         "enable_remote_services": False},
            "threads": common.THREADS, "machine": common.machine(), "prompt_sha256": "none",
            "seed": common.SEED}


def research():
    rows = [json.loads(line) for line in (RESEARCH / "pages.jsonl").read_text(encoding="utf-8").splitlines()]
    present = [r for r in rows if (RESEARCH / "images" / f"{r['page_id']}.jpg").exists()]
    if common.SMOKE:
        present = present[:1]
    missing = {"no image in the book": sum(1 for r in rows if r["image"] is None and not r["image_excluded"]),
               "image excluded (third-party credit)": sum(1 for r in rows if r["image_excluded"])}
    conv = converter()
    with Recording(common.name("docling-research"), items=len(present), pages_in_sample=len(rows),
                   pages_not_converted=missing, **manifest_common()) as out:
        seconds = [convert_to(conv, RESEARCH / "images" / f"{r['page_id']}.jpg", out, "page_id", r["page_id"])
                   for r in present]
        print(f"research: {len(seconds)} pages, {sum(seconds):.0f} s", flush=True)


def scans():
    docs = common.dev_invoices("scanned")
    if common.SMOKE:
        docs = docs[:1]
    conv = converter()
    with Recording(common.name("docling-scans"), items=len(docs), pages=sum(d["pages"] for d in docs),
                   **manifest_common()) as out:
        for d in docs:
            convert_to(conv, d["pdf_path"], out, "doc_id", d["id"])
        print(f"scans: {len(docs)} documents", flush=True)


def invoices():
    docs = sorted(common.dev_invoices("born-digital") + common.dev_invoices("photo"), key=lambda d: d["id"])
    if common.SMOKE:
        docs = docs[:1]
    conv = converter()
    with Recording(common.name("docling-invoices"), items=len(docs), pages=sum(d["pages"] for d in docs),
                   **manifest_common()) as out:
        for d in docs:
            convert_to(conv, d["pdf_path"], out, "doc_id", d["id"])
        print(f"invoices: {len(docs)} documents", flush=True)


if __name__ == "__main__":
    {"research": research, "scans": scans, "invoices": invoices}[sys.argv[1]]()

"""Group A, step 6: Docling 2.145.0 (the previous pin) on the dev invoices chapter 12's diff uses, run in its own venv with
torch 2.14.1 and torchvision 0.29.1 (requirements-group-a.txt). Run it with that venv's Python:
    <previous venv>/bin/python recordings/group_a_docling_previous.py

The invoices are the born-digital dev invoices, drawn the way examples/lib/layout.py's sample() draws them: the book's
seed orders them, and documents are taken in that order while their pages fit a 10-page budget. Each document is
converted whole with the book's born-digital settings (table structure on, TableFormer accurate, the pinned Heron
layout, no OCR, remote services off, 2 threads). Output: one gzipped JSON per document, as the current pin writes.
"""
import gzip
import importlib.metadata
import json
import time

import group_a_common as common  # first: threads and offline settings

import numpy

from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
from docling.document_converter import DocumentConverter, PdfFormatOption
from recorded import Recording

PAGE_BUDGET = 10


def options():
    opts = PdfPipelineOptions()
    opts.do_table_structure = True
    opts.table_structure_options.mode = TableFormerMode.ACCURATE
    opts.enable_remote_services = False
    opts.allow_external_plugins = False
    opts.do_ocr = False  # born-digital: the text layer is read
    opts.artifacts_path = common.artifacts_path()
    spec = opts.layout_options.model_spec
    assert spec.repo_id == common.LAYOUT_REPO
    opts.layout_options.model_spec = spec.model_copy(update={"revision": common.LAYOUT_REV})
    opts.accelerator_options = AcceleratorOptions(num_threads=common.THREADS, device="cpu")
    return opts


def chosen():
    docs = common.dev_invoices("born-digital")
    order = numpy.random.default_rng(common.SEED).permutation(len(docs))
    picked, pages = [], 0
    for i in order:
        if pages + docs[i]["pages"] <= PAGE_BUDGET:
            picked.append(docs[i])
            pages += docs[i]["pages"]
    return sorted(picked, key=lambda d: d["id"]), pages


def main():
    docs, pages = chosen()
    if common.SMOKE:
        docs, pages = docs[:1], docs[0]["pages"]
    conv = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options())})
    meta = {"model": "docling-project/docling-layout-heron + docling-project/docling-models (TableFormer accurate)",
            "model_version": f"layout {common.LAYOUT_REV}; models {common.MODELS_REV}",
            "licence": "apache-2.0 (Heron); cdla-permissive-2.0 (TableFormer)",
            "prompt_sha256": "none", "items": len(docs), "pages": pages,
            "pages_chosen_with": f"layout.sample logic: numpy default_rng(seed={common.SEED}) permutation, "
                                 f"10-page budget, born-digital dev invoices",
            "docling": importlib.metadata.version("docling-slim"),
            "torch": importlib.metadata.version("torch"), "torchvision": importlib.metadata.version("torchvision"),
            "settings": {"do_table_structure": True, "table_mode": "accurate", "do_ocr": False,
                         "enable_remote_services": False},
            "threads": common.THREADS, "machine": common.machine(), "seed": common.SEED}
    with Recording(common.name("docling-previous"), **meta) as out:
        for doc in docs:
            t0 = time.perf_counter()
            result = conv.convert(doc["pdf_path"])
            seconds = round(time.perf_counter() - t0, 2)
            row = {"doc_id": doc["id"], "markdown": result.document.export_to_markdown(),
                   "document": common.clean_docling(result.document), "seconds": seconds}
            with gzip.open(out / f"{doc['id']}.json.gz", "wt", encoding="utf-8") as fh:
                json.dump(row, fh, ensure_ascii=False, sort_keys=True)
        print(f"docling-previous: {len(docs)} documents, {pages} pages", flush=True)


if __name__ == "__main__":
    main()

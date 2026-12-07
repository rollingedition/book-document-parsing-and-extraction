"""Group A, current pin: Docling as the book pins it (docling-slim 2.155.0, examples/lib/layout.py), on the eight
born-digital dev invoices that layout.sample(11) draws. Those are the invoices the table, unit-test and diff examples
read, and they include the seven that layout.sample(10) draws. Run it with the examples venv's Python from the book root:
    <examples venv>/bin/python recordings/group_a_docling_current.py

The converter and convert come from the examples' own lib.layout, so the options match the live examples exactly. Each
document is converted whole. Output: one gzipped JSON per document, its clean export and its Markdown, as
group_a_docling_previous.py writes them.
"""
import gzip
import importlib.metadata
import json
import sys
import time

import group_a_common as common  # first: threads and offline settings

sys.path.insert(0, str(common.BOOK / "examples"))
from lib import THREADS, layout  # the examples' own options: the book's pin, not a copy of it
from recorded import Recording

PAGE_BUDGET = 11  # the sample the table and unit-test examples draw
WHY = ("the layout and table models' output differs between CPUs at the same pins (a figure drawn from it had 7 "
       "elements on an AMD c3d against 9 here), so these examples read this recording")


def main():
    docs, pages, _ = layout.sample(PAGE_BUDGET)
    if common.SMOKE:
        docs, pages = docs[:1], docs[0]["pages"]
    opts = layout.options()  # the same options the converter is built from, read for the manifest
    meta = {"model": "docling-project/docling-layout-heron + docling-project/docling-models (TableFormer accurate)",
            "model_version": f"layout {layout.LAYOUT_REV}; models {layout.MODELS_REV}",
            "licence": "apache-2.0 (Heron); cdla-permissive-2.0 (TableFormer)",
            "prompt_sha256": "none", "items": len(docs), "pages": pages,
            "pages_chosen_with": f"layout.sample logic: numpy default_rng(seed={common.SEED}) permutation, "
                                 f"{PAGE_BUDGET}-page budget, born-digital dev invoices",
            "docling": importlib.metadata.version("docling-slim"),
            "torch": importlib.metadata.version("torch"), "torchvision": importlib.metadata.version("torchvision"),
            "settings": {"do_table_structure": opts.do_table_structure,
                         "table_mode": opts.table_structure_options.mode.value, "do_ocr": opts.do_ocr,
                         "enable_remote_services": opts.enable_remote_services},
            "threads": {"docling": opts.accelerator_options.num_threads, "env": THREADS},
            "machine": common.machine(), "seed": common.SEED, "why": WHY}
    with Recording(common.name("docling-current"), **meta) as out:
        for doc in docs:
            t0 = time.perf_counter()
            converted = layout.convert(doc["pdf_path"], doc["pages"])
            seconds = round(time.perf_counter() - t0, 2)
            row = {"doc_id": doc["id"], "markdown": converted.export_to_markdown(),
                   "document": layout.export_clean(converted), "seconds": seconds}
            with gzip.open(out / f"{doc['id']}.json.gz", "wt", encoding="utf-8") as fh:
                json.dump(row, fh, ensure_ascii=False, sort_keys=True)
        print(f"docling-current: {len(docs)} documents, {pages} pages", flush=True)


if __name__ == "__main__":
    main()

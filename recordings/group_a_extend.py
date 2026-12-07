"""Group A extensions: the research pages without a shipped image (326 of 386), recorded from the full-resolution sources
in ~/scratch/data-research/pages, under the same settings and into the same recording folders.

Usage: `python group_a_extend.py docling-research | pplx-pages | pplx-text | colsmol-pages`, in that order (pplx-text
reads the Markdown that docling-research holds for all 386 pages, so docling-research must be extended first).

Each run copies what the book's folder already holds into the new recording, then records only the missing items, so
nothing is duplicated. Images: each source PNG is reduced the way the 60 shipped images were (at most 1,000 px on the
long side, JPEG quality 85), in scratch only. No image enters the book; only DocTags, JSON, and vectors ship.
"""
import json
import os
import shutil
import sys
from pathlib import Path

import group_a_common as common  # first: threads and offline settings

import numpy as np
import torch
from PIL import Image
from recorded import Recording

SOURCE = Path.home() / "scratch" / "data-research" / "pages"
DERIVED = Path(os.environ["RE_SCRATCH"]) / "research-1000"
RECORDED = common.BOOK / "examples" / "data" / "recorded"
RESEARCH = common.DATA / "research"
COLSMOL_REPO, COLSMOL_REV = "vidore/colSmol-256M", "c79b633e17e060cc109b11aa2bf92a1517d3bd6f"


def all_pages():
    return [json.loads(line) for line in (RESEARCH / "pages.jsonl").read_text(encoding="utf-8").splitlines()]


def derived(page_id):
    """The page as the shipped images are: at most 1,000 px on the long side, JPEG quality 85. Scratch only."""
    DERIVED.mkdir(parents=True, exist_ok=True)
    target = DERIVED / f"{page_id}.jpg"
    if not target.exists():
        source = SOURCE / f"{page_id}.png"
        if not source.exists():
            raise FileNotFoundError(f"no source image for {page_id}")
        img = Image.open(source).convert("RGB")
        img.thumbnail((1000, 1000))
        img.save(target, quality=85)
    return target


def carry_over(name, out):
    """Copies the book's existing files for this recording into the new scratch folder; returns their relative paths."""
    book = RECORDED / name
    have = set()
    if book.is_dir():
        for path in book.rglob("*"):
            if path.is_file() and path.name != "manifest.json":
                rel = path.relative_to(book).as_posix()
                (out / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, out / rel)
                have.add(rel)
    return have


def docling_research():
    from group_a_docling import convert_to, converter, manifest_common

    rows = all_pages()
    name = common.name("docling-research")
    if common.SMOKE:
        rows = rows[:1]
    with Recording(name, items=len(rows), **manifest_common()) as out:
        have = carry_over(name, out)
        todo = [r for r in rows if f"{r['page_id']}.json.gz" not in have]
        conv = converter()
        for row in todo:
            convert_to(conv, derived(row["page_id"]), out, "page_id", row["page_id"])
        print(f"docling-research: {len(todo)} pages added, {len(rows)} in all", flush=True)


def pplx_model():
    import group_a_pplx as pplx
    from huggingface_hub import snapshot_download
    from sentence_transformers import MultiVectorEncoder

    snapshot = snapshot_download(pplx.REPO, revision=pplx.REV, cache_dir=str(common.PROBE_HUB))
    torch.set_num_threads(common.THREADS)

    return pplx, MultiVectorEncoder(snapshot, device="cpu"), snapshot


def pplx_pages():
    pplx, model, snapshot = pplx_model()
    rows = all_pages()
    name = common.name("pplx-pages")
    if common.SMOKE:
        rows = rows[:1]
    with Recording(name, **pplx.meta("pplx-pages", len(rows), snapshot)) as out:
        have = carry_over(name, out)
        (out / "images").mkdir(exist_ok=True)
        todo = [r for r in rows if f"images/{r['page_id']}.npy" not in have]
        for row in todo:
            image = Image.open(derived(row["page_id"])).convert("RGB")
            np.save(out / "images" / f"{row['page_id']}.npy", pplx.as_array(model.encode_document([image])))
        print(f"pplx-pages: {len(todo)} pages added, {len(rows)} in all", flush=True)


def pplx_text():
    import group_a_pplx as pplx

    _, model, snapshot = pplx_model()
    source = RECORDED / common.name("docling-research")
    md = pplx.markdown_pages(source)
    qs = pplx.queries()
    if common.SMOKE:
        md, qs = md[:1], qs[:1]
    elif len(md) != 386:
        raise RuntimeError(f"docling-research holds {len(md)} pages; extend it to 386 before pplx-text")
    name = common.name("pplx-text")
    with Recording(name, markdown_pages=len(md), queries=len(qs),
                   source="docling-research (step 1 and its extension)",
                   **pplx.meta("pplx-text", len(md) + len(qs), snapshot)) as out:
        have = carry_over(name, out)
        (out / "markdown").mkdir(exist_ok=True)
        (out / "queries").mkdir(exist_ok=True)
        added = 0
        for page_id, text in md:
            if f"markdown/{page_id}.npy" not in have:
                np.save(out / "markdown" / f"{page_id}.npy", pplx.as_array(model.encode_document([text])))
                added += 1
        for query_id, text in qs:
            if f"queries/{query_id}.npy" not in have:
                np.save(out / "queries" / f"{query_id}.npy", pplx.as_array(model.encode_query([text])))
        print(f"pplx-text: {added} Markdown pages added, {len(md)} in all", flush=True)


def colsmol_pages():
    from huggingface_hub import snapshot_download
    from sentence_transformers import MultiVectorEncoder
    import group_a_colsmol as colsmol

    snapshot = snapshot_download(COLSMOL_REPO, revision=COLSMOL_REV, cache_dir=str(common.PROBE_HUB))
    torch.set_num_threads(common.THREADS)
    model = MultiVectorEncoder(snapshot, device="cpu")
    rows = all_pages()
    qrows = [json.loads(line) for line in (RESEARCH / "queries.jsonl").read_text(encoding="utf-8").splitlines()]
    if common.SMOKE:
        rows, qrows = rows[:1], qrows[:1]
    name = common.name("colsmol-pages")
    meta = {"model": COLSMOL_REPO, "model_version": COLSMOL_REV, "licence": colsmol.licence(snapshot),
            "prompt_sha256": "none", "items": len(rows) + len(qrows), "pages": len(rows), "queries": len(qrows),
            "pool_factor": 1, "dtype": "float16", "settings": {"encoder": "MultiVectorEncoder", "device": "cpu"},
            "threads": common.THREADS, "machine": common.machine(), "seed": common.SEED}
    with Recording(name, **meta) as out:
        have = carry_over(name, out)
        (out / "images").mkdir(exist_ok=True)
        (out / "queries").mkdir(exist_ok=True)
        todo = [r for r in rows if f"images/{r['page_id']}.npy" not in have]
        for row in todo:
            image = Image.open(derived(row["page_id"])).convert("RGB")
            np.save(out / "images" / f"{row['page_id']}.npy", colsmol.as_array(model.encode_document([image])))
        for row in qrows:
            if f"queries/{row['query_id']}.npy" not in have:
                np.save(out / "queries" / f"{row['query_id']}.npy", colsmol.as_array(model.encode_query([row["text"]])))
        print(f"colsmol-pages: {len(todo)} pages added, {len(rows)} in all", flush=True)


if __name__ == "__main__":
    {"docling-research": docling_research, "pplx-pages": pplx_pages, "pplx-text": pplx_text,
     "colsmol-pages": colsmol_pages}[sys.argv[1]]()

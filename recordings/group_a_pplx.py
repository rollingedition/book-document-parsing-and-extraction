"""Group A, step 4: pplx-embed-v2-late-0.6b vectors through sentence-transformers' MultiVectorEncoder, 2 threads.

Two recordings, `python group_a_pplx.py`:
- pplx-pages: the page-image vectors of the research sample's pages that have an image in the book (60 of 386), one
  float16 array per page, at pool factor 1 (no pooling).
- pplx-text: the vectors of each converted page's Markdown (from docling-research's conversions, step 1), and of the
  166 queries in examples/data/research/queries.jsonl. Chunk vectors wait for chapter 10's chunker.

Model: perplexity-ai/pplx-embed-v2-late-0.6b at 7bba8e7cf2075dec747fa8557f41eb90e70361ed, licence from its card.
"""
import gzip
import hashlib
import importlib.metadata
import json
from pathlib import Path

import group_a_common as common  # first: threads and offline settings

import numpy as np
import torch
from huggingface_hub import snapshot_download
from PIL import Image
from sentence_transformers import MultiVectorEncoder
from recorded import Recording

REPO, REV = "perplexity-ai/pplx-embed-v2-late-0.6b", "7bba8e7cf2075dec747fa8557f41eb90e70361ed"
RESEARCH = common.DATA / "research"
POOL_FACTOR = 1


def licence(snapshot):
    for line in (Path(snapshot) / "README.md").read_text(encoding="utf-8").splitlines()[:30]:
        if line.startswith("license:"):
            return line.split(":", 1)[1].strip()
    return "not stated on the card"


def meta(recording, items, snapshot):
    return {"model": REPO, "model_version": REV, "licence": licence(snapshot),
            "prompt_sha256": "none", "items": items, "pool_factor": POOL_FACTOR, "dtype": "float16",
            "library": f"sentence-transformers {importlib.metadata.version('sentence-transformers')}",
            "settings": {"encoder": "MultiVectorEncoder", "device": "cpu", "dtype_saved": "float16"},
            "threads": common.THREADS, "machine": common.machine(), "seed": common.SEED,
            "recording": recording}


def as_array(vectors):
    """One item's token vectors as a float16 array (tokens, dimension)."""
    return vectors[0].float().cpu().numpy().astype(np.float16)


def research_pages():
    rows = [json.loads(line) for line in (RESEARCH / "pages.jsonl").read_text(encoding="utf-8").splitlines()]
    return [r for r in rows if (RESEARCH / "images" / f"{r['page_id']}.jpg").exists()]


def markdown_pages(source):
    """Each converted page's Markdown, from step 1's recording in the book (its gzipped JSON)."""
    out = []
    for path in sorted(source.glob("*.json.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            row = json.load(fh)
        out.append((row["page_id"], row["markdown"]))
    return out


def queries():
    rows = [json.loads(line) for line in (RESEARCH / "queries.jsonl").read_text(encoding="utf-8").splitlines()]
    return [(r["query_id"], r["text"]) for r in rows]


def main():
    snapshot = snapshot_download(REPO, revision=REV, cache_dir=str(common.PROBE_HUB))
    torch.set_num_threads(common.THREADS)
    model = MultiVectorEncoder(snapshot, device="cpu")

    pages = research_pages()[:1] if common.SMOKE else research_pages()
    with Recording(common.name("pplx-pages"), **meta("pplx-pages", len(pages), snapshot)) as out:
        (out / "images").mkdir()
        for row in pages:
            image = Image.open(RESEARCH / "images" / f"{row['page_id']}.jpg").convert("RGB")
            vectors = as_array(model.encode_document([image]))
            np.save(out / "images" / f"{row['page_id']}.npy", vectors)
        print(f"pplx-pages: {len(pages)} pages", flush=True)

    source = common.BOOK / "examples" / "data" / "recorded" / common.name("docling-research")
    md = markdown_pages(source)[:1] if common.SMOKE else markdown_pages(source)
    qs = queries()[:1] if common.SMOKE else queries()
    with Recording(common.name("pplx-text"), markdown_pages=len(md), queries=len(qs),
                   source="docling-research (step 1's Markdown)", **meta("pplx-text", len(md) + len(qs), snapshot)) as out:
        (out / "markdown").mkdir()
        (out / "queries").mkdir()
        for page_id, text in md:
            np.save(out / "markdown" / f"{page_id}.npy", as_array(model.encode_document([text])))
        for query_id, text in qs:
            np.save(out / "queries" / f"{query_id}.npy", as_array(model.encode_query([text])))
        print(f"pplx-text: {len(md)} Markdown pages, {len(qs)} queries", flush=True)


if __name__ == "__main__":
    main()

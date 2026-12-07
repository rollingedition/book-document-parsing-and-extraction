"""Group A, step 5: colSmol-256M page-image vectors and query vectors, through sentence-transformers' MultiVectorEncoder,
2 threads, float16, pool factor 1.

Model: vidore/colSmol-256M at c79b633e17e060cc109b11aa2bf92a1517d3bd6f (licence from its card: MIT; its card also says the
Qwen2-VL backbone is Apache-2.0). Items: the research sample's pages that have an image in the book (60 of 386), and the
166 queries in examples/data/research/queries.jsonl.
"""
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

REPO, REV = "vidore/colSmol-256M", "c79b633e17e060cc109b11aa2bf92a1517d3bd6f"
RESEARCH = common.DATA / "research"


def licence(snapshot):
    for line in (Path(snapshot) / "README.md").read_text(encoding="utf-8").splitlines()[:30]:
        if line.startswith("license:"):
            return line.split(":", 1)[1].strip()
    return "not stated on the card"


def as_array(vectors):
    return vectors[0].float().cpu().numpy().astype(np.float16)


def main():
    snapshot = snapshot_download(REPO, revision=REV, cache_dir=str(common.PROBE_HUB))
    torch.set_num_threads(common.THREADS)
    model = MultiVectorEncoder(snapshot, device="cpu")
    rows = [json.loads(line) for line in (RESEARCH / "pages.jsonl").read_text(encoding="utf-8").splitlines()]
    pages = [r for r in rows if (RESEARCH / "images" / f"{r['page_id']}.jpg").exists()]
    qrows = [json.loads(line) for line in (RESEARCH / "queries.jsonl").read_text(encoding="utf-8").splitlines()]
    if common.SMOKE:
        pages, qrows = pages[:1], qrows[:1]
    meta = {"model": REPO, "model_version": REV, "licence": licence(snapshot), "prompt_sha256": "none",
            "items": len(pages) + len(qrows), "pages": len(pages), "queries": len(qrows), "pool_factor": 1,
            "dtype": "float16", "library": f"sentence-transformers {importlib.metadata.version('sentence-transformers')}",
            "settings": {"encoder": "MultiVectorEncoder", "device": "cpu"}, "threads": common.THREADS,
            "machine": common.machine(), "seed": common.SEED}
    with Recording(common.name("colsmol-pages"), **meta) as out:
        (out / "images").mkdir()
        (out / "queries").mkdir()
        for row in pages:
            image = Image.open(RESEARCH / "images" / f"{row['page_id']}.jpg").convert("RGB")
            np.save(out / "images" / f"{row['page_id']}.npy", as_array(model.encode_document([image])))
        for row in qrows:
            np.save(out / "queries" / f"{row['query_id']}.npy", as_array(model.encode_query([row["text"]])))
        print(f"colsmol-pages: {len(pages)} pages, {len(qrows)} queries", flush=True)


if __name__ == "__main__":
    main()

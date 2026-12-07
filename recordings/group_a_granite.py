"""Group A, step 3: granite-docling-258M's raw DocTags for 20 dev invoice pages, through Docling's VLM pipeline.

Model: ibm-granite/granite-docling-258M at cfc93c2fafd4b19bc7ea2f4206d4579d0ab9de6a (licence from its card). Docling 2.155.0,
the GRANITEDOCLING_TRANSFORMERS spec with the pinned revision, 2 threads, remote services off. The pages are the 20
picked from all dev invoice pages by numpy's default_rng(SEED) without replacement, sorted; each page is extracted
to a one-page PDF in scratch and converted alone. The raw reply (DocTags) is written as text, one file per page.
"""
import hashlib
import importlib.metadata
import json
import os
import time
from pathlib import Path

import group_a_common as common  # first: threads and settings

import numpy
from huggingface_hub import snapshot_download

from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import VlmPipelineOptions
from docling.datamodel.vlm_model_specs import GRANITEDOCLING_TRANSFORMERS
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.pipeline.vlm_pipeline import VlmPipeline
from recorded import Recording

REPO, REV = "ibm-granite/granite-docling-258M", "cfc93c2fafd4b19bc7ea2f4206d4579d0ab9de6a"
PAGES = 20


def vlm_options():
    vo = GRANITEDOCLING_TRANSFORMERS.model_copy(deep=True)
    vo.revision = REV
    assert vo.repo_id == REPO
    return vo


def licence(snapshot):
    """The licence field of the model card at the pinned revision."""
    for line in (Path(snapshot) / "README.md").read_text(encoding="utf-8").splitlines()[:30]:
        if line.startswith("license:"):
            return line.split(":", 1)[1].strip()
    return "not stated on the card"


def pick_pages():
    """(invoice, page index) for 20 dev pages, drawn with the book's seed."""
    flat = [(doc, i) for doc in common.dev_invoices() for i in range(doc["pages"])]
    chosen = numpy.random.default_rng(common.SEED).choice(len(flat), size=PAGES, replace=False)
    return [flat[k] for k in sorted(chosen.tolist())]


def main():
    snapshot = snapshot_download(REPO, revision=REV)  # the pinned revision, cached; Docling then reads it
    vo = vlm_options()
    opts = VlmPipelineOptions(vlm_options=vo, enable_remote_services=False,
                              accelerator_options=AcceleratorOptions(num_threads=common.THREADS, device="cpu"))
    conv = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_cls=VlmPipeline,
                                                                             pipeline_options=opts)})
    picks = pick_pages()[:1] if common.SMOKE else pick_pages()
    scratch = Path(os.environ["RE_SCRATCH"]) / "granite-pages"
    prompt_sha = hashlib.sha256(vo.prompt.encode("utf-8")).hexdigest()
    meta = {"model": REPO, "model_version": REV, "licence": licence(snapshot), "prompt_sha256": prompt_sha,
            "items": len(picks), "pages_chosen_with": f"numpy default_rng(seed={common.SEED}) over the dev invoice pages",
            "settings": {"pipeline": "VlmPipeline", "spec": "GRANITEDOCLING_TRANSFORMERS (transformers)",
                         "enable_remote_services": False}, "threads": common.THREADS,
            "machine": common.machine(), "seed": common.SEED, "docling": importlib.metadata.version("docling-slim")}
    with Recording(common.name("granite-doctags"), **meta) as out:
        rows = []
        for doc, index in picks:
            pdf = common.extract_page(doc["pdf_path"], index, scratch)
            t0 = time.perf_counter()
            result = conv.convert(str(pdf), max_num_pages=1)
            seconds = round(time.perf_counter() - t0, 2)
            vr = result.pages[0].predictions.vlm_response
            name = f"{doc['id']}-p{index:03d}"
            (out / f"{name}.doctags.txt").write_text(vr.text, encoding="utf-8")
            rows.append({"page": name, "seconds": seconds, "generated_tokens": getattr(vr, "generated_tokens", None),
                         "stop_reason": str(getattr(vr, "stop_reason", ""))})
        (out / "pages.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
        print(f"granite-doctags: {len(rows)} pages, {sum(r['seconds'] for r in rows):.0f} s", flush=True)


if __name__ == "__main__":
    main()

"""Group A, step 5: pplx-embed-v2-late-0.6b vectors of chapter 10's retrievable units, one recording, `pplx-chunks`.

Units: for each of the 386 research pages (recorded in docling-research), the four kinds chapter 10 compares, as
chunk-three-ways makes them: element, section, table (Markdown, header row first) and Docling's hybrid chunks. The page
kind is left out, since each page's Markdown is already encoded in pplx-text.

Each unit's text is encoded the way pplx-text encodes a page's Markdown: the same model and revision, one item per
call, float16, pool factor 1, two threads.

Output (the recording's folder, then the book):
- shards/chunks-NNN.npz: float16 token-vector arrays keyed by unit ID, each shard at most 18,000,000 bytes;
- units.jsonl: unit ID, page ID, kind, and the SHA-256 of the unit's text (never the text);
- manifest.json (written by Recording): the settings, the counts, and the list of shards.

The full run is resumable: units whose IDs are already in a shard in the scratch folder are skipped.

Usage:
  python group_a_chunks.py           # the full recording
  python group_a_chunks.py --smoke   # one page into ~/scratch/chunks-smoke; never the book
"""
import group_a_common as common  # first: threads and offline settings

import argparse
import gzip
import hashlib
import json
import re
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(common.BOOK / "examples"))
from lib import chunks  # noqa: E402  (lib fixes the seeds before the numerical libraries load)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from docling_core.types.doc import DoclingDocument  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from sentence_transformers import MultiVectorEncoder  # noqa: E402

import group_a_pplx as pplx  # noqa: E402
from recorded import Recording  # noqa: E402

RECORDING = "pplx-chunks"
SMOKE_PAGE = "annual_report_on_intra-eu_labour_mobility-KE0125029ENN-p022"  # chapter 6's page, as chunk-three-ways
SMOKE_FOLDER = Path.home() / "scratch" / "chunks-smoke"
SHARD_BYTES = 18_000_000
SHARD_NAME = re.compile(r"^chunks-(\d{3})\.npz$")
ENCODED_KINDS = tuple(kind for kind in chunks.KINDS if kind != "page")  # the page's Markdown is in pplx-text
PAGES = 386


def load_model():
    snapshot = snapshot_download(pplx.REPO, revision=pplx.REV, cache_dir=str(common.PROBE_HUB))
    torch.set_num_threads(common.THREADS)
    return snapshot, MultiVectorEncoder(snapshot, device="cpu")


def units_of(page, chunker):
    """The encoded kinds of one page's units, in kind order, each with non-blank text."""
    made = chunks.all_units(page, chunker)
    out = [unit for kind in ENCODED_KINDS for unit in made[kind]]
    blank = [unit.unit_id for unit in out if not unit.text.strip()]
    if blank:
        raise RuntimeError(f"blank unit text on {page.page_id}: {blank[:3]}")
    return out


def encode(model, text):
    """One unit's token vectors, exactly as pplx-text encodes a Markdown page."""
    return pplx.as_array(model.encode_document([text]))


def write_units(path, units):
    with open(path, "w", encoding="utf-8") as fh:
        for unit in units:
            row = {"unit_id": unit.unit_id, "page_id": unit.unit_id.split("#", 1)[0], "kind": unit.kind,
                   "sha256": hashlib.sha256(unit.text.encode("utf-8")).hexdigest()}
            fh.write(json.dumps(row) + "\n")


def finished_units(shards):
    """The unit IDs already held by the shards in the scratch folder."""
    done = set()
    for path in shards.iterdir():
        if SHARD_NAME.match(path.name):
            with np.load(path) as shard:
                done.update(name.removesuffix(".npy") for name in shard.files)
    return done


class ShardWriter:
    """Packs unit vectors into npz shards, numbered after any shard already in the folder. A shard is flushed before it
    would pass SHARD_BYTES, counting each array's bytes plus a fixed allowance for its zip and npy headers."""

    def __init__(self, folder):
        self.folder = folder
        numbers = [int(m.group(1)) for p in folder.iterdir() if (m := SHARD_NAME.match(p.name))]
        self.index = max(numbers, default=-1) + 1
        self.arrays, self.size, self.written = {}, 0, []

    def add(self, unit_id, array):
        cost = array.nbytes + 2 * len(unit_id) + 512
        if self.arrays and self.size + cost > SHARD_BYTES - 4096:
            self.flush()
        self.arrays[unit_id] = array
        self.size += cost

    def flush(self):
        if not self.arrays:
            return
        partial = self.folder / f"partial-{self.index:03d}.npz"
        np.savez(partial, **self.arrays)
        size = partial.stat().st_size
        if size > SHARD_BYTES:
            raise RuntimeError(f"shard {self.index} is {size} bytes, over {SHARD_BYTES}")
        partial.rename(self.folder / f"chunks-{self.index:03d}.npz")
        self.written.append((self.index, len(self.arrays), size))
        self.index += 1
        self.arrays, self.size = {}, 0


def full():
    pages = chunks.pages()
    if len(pages) != PAGES:
        raise RuntimeError(f"docling-research holds {len(pages)} pages; expected {PAGES}")
    chunker = chunks.make_chunker()
    units = [unit for page in pages for unit in units_of(page, chunker)]
    counts = Counter(unit.kind for unit in units)
    print(f"pages: {len(pages)}, units: {len(units)}", flush=True)
    for kind in ENCODED_KINDS:
        print(f"units {kind}: {counts[kind]}", flush=True)

    snapshot, model = load_model()
    meta = pplx.meta(RECORDING, len(units), snapshot)
    source = "docling-research (386 recorded DoclingDocuments; units from chunk-three-ways' chunkers)"
    with Recording(RECORDING, **meta, pages=len(pages), units_by_kind={k: counts[k] for k in ENCODED_KINDS},
                   source=source, shard_bytes_max=SHARD_BYTES, fresh=False) as out:
        shards = out / "shards"
        shards.mkdir(exist_ok=True)
        for leftover in shards.glob("partial-*.npz"):
            leftover.unlink()
        write_units(out / "units.jsonl", units)
        done = finished_units(shards)
        todo = [unit for unit in units if unit.unit_id not in done]
        print(f"units already encoded: {len(done)}, to encode: {len(todo)}", flush=True)
        writer = ShardWriter(shards)
        started = time.perf_counter()
        for n, unit in enumerate(todo, 1):
            writer.add(unit.unit_id, encode(model, unit.text))
            if n % 500 == 0:
                print(f"encoded {n} of {len(todo)} in {time.perf_counter() - started:.0f} s", flush=True)
        writer.flush()
        print(f"shards: {len(list(shards.glob('chunks-*.npz')))}", flush=True)


def smoke():
    started = time.perf_counter()
    with gzip.open(chunks.RECORDED / f"{SMOKE_PAGE}.json.gz", "rt", encoding="utf-8") as fh:
        row = json.load(fh)
    doc_id, _, number = row["page_id"].rpartition("-p")
    page = chunks.Page(row["page_id"], doc_id, int(number), DoclingDocument.model_validate(row["document"]))
    units = units_of(page, chunks.make_chunker())
    counts = Counter(unit.kind for unit in units)

    if SMOKE_FOLDER.exists():
        shutil.rmtree(SMOKE_FOLDER)
    shards = SMOKE_FOLDER / "shards"
    shards.mkdir(parents=True)
    write_units(SMOKE_FOLDER / "units.jsonl", units)

    load_started = time.perf_counter()
    _, model = load_model()
    encode_started = time.perf_counter()
    writer = ShardWriter(shards)
    for unit in units:
        writer.add(unit.unit_id, encode(model, unit.text))
    writer.flush()
    finished = time.perf_counter()

    # Read the shards back: every unit is there once, as a float16 array of two dimensions.
    seen = set()
    for path in shards.glob("chunks-*.npz"):
        with np.load(path) as shard:
            for name in shard.files:
                array = shard[name]
                assert array.dtype == np.float16 and array.ndim == 2, name
                seen.add(name.removesuffix(".npy"))
    assert seen == {unit.unit_id for unit in units}

    print(f"page: {SMOKE_PAGE}")
    for kind in ENCODED_KINDS:
        print(f"units {kind}: {counts[kind]}")
    print(f"units on the page: {len(units)}")
    print(f"shards: {len(writer.written)}, bytes: {[size for _, _, size in writer.written]}")
    print(f"model load: {encode_started - load_started:.1f} s, encoding: {finished - encode_started:.1f} s "
          f"({(finished - encode_started) / len(units):.3f} s a unit)")
    print(f"smoke run total: {finished - started:.1f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="pplx-embed vectors of chapter 10's chunk units")
    parser.add_argument("--smoke", action="store_true", help="one page into the scratch folder, never the book")
    args = parser.parse_args()
    smoke() if args.smoke else full()

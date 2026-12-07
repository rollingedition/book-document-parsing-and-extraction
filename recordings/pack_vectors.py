"""Packs a vector recording's one-file-per-item `.npy` arrays into `.npz` shards (plan item 25).

One `.npy` per page gave hundreds of files per recording, and the bridge takes at most 400 files a commit and hit
GitHub's rate limit on blobs. Each group folder (`images`, `markdown`, `queries`) becomes `{group}-{nn}.npz` shards of
at most 18 MB, keyed by the item ID (the old file's stem), arrays unchanged (float16). The manifest's `outputs` list
names the shards, and `shards` maps each group to its shards in order. `examples/lib/pages.py` reads them.

Usage: python recordings/pack_vectors.py NAME [NAME ...]   (folders under examples/data/recorded/)
"""
import json
import shutil
import sys

import numpy as np

from recorded import BOOK, RECORDED, Recording, scratch

LIMIT = 18 * 1024 * 1024  # bytes of array data per shard; the zip adds a little per entry


def pack_group(folder, group):
    files = sorted((folder / group).glob("*.npy"))
    shards, batch, size = [], {}, 0
    def flush():
        nonlocal batch, size
        if batch:
            name = f"{group}-{len(shards):02d}.npz"
            np.savez(folder / name, **batch)
            shards.append(name)
            batch, size = {}, 0
    for path in files:
        array = np.load(path)
        if size + array.nbytes > LIMIT:
            flush()
        batch[path.stem] = array
        size += array.nbytes
    flush()
    for name in shards:  # read every shard back before any per-item file is removed
        with np.load(folder / name) as z:
            for key in z.files:
                assert np.array_equal(z[key], np.load(folder / group / f"{key}.npy"))
    for path in files:
        path.unlink()
    (folder / group).rmdir()
    return shards, len(files)


def pack(name):
    """Pack a copy in scratch, then hand the shards to Recording, which puts them in the book in one step."""
    manifest = json.loads((RECORDED / name / "manifest.json").read_text(encoding="utf-8"))
    folder = scratch() / "pack-vectors" / name
    if folder.exists():
        shutil.rmtree(folder)
    shutil.copytree(RECORDED / name, folder)
    shards = {}
    for group in sorted(p.name for p in folder.iterdir() if p.is_dir()):
        shards[group], count = pack_group(folder, group)
        print(f"{name}/{group}: {count} arrays into {len(shards[group])} shard(s)")
    own = ("script", "model", "model_version", "prompt_sha256", "created", "outputs", "shards")
    kept = {k: v for k, v in manifest.items() if k not in own}
    with Recording(name, model=manifest["model"], model_version=manifest["model_version"],
                   prompt_sha256=manifest["prompt_sha256"], script=str(BOOK / manifest["script"]),
                   recorded_on=manifest.get("created"), shards=shards, **kept) as out:
        for path in folder.iterdir():
            if path.is_file() and path.name != "manifest.json":
                shutil.copy2(path, out / path.name)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        pack(arg)

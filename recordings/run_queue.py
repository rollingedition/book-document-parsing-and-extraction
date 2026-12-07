"""Restart-safe recording queue. One model process at a time; logs to ~/scratch/rec/queue.log.

    python recordings/run_queue.py --kind text-4b-free [--limit N]
    python recordings/run_queue.py --kind NAME --smoke

For each kind: the kind's items are read; any (doc_id, route) already recorded with the same input SHA-256 (in the
book's examples/data/recorded/NAME, or in the scratch rows from an earlier run) is skipped. Each new row is appended to
~/scratch/rec/NAME/replies.jsonl at once, so a killed run resumes where it stopped. When the kind finishes (or --limit
is reached), Recording copies the folder into examples/data/recorded/NAME in one step.

--smoke runs one item into ~/scratch/rec-b-smoke/recordings/NAME with no seeding from the book and no copy into the
book. It takes the same queue lock as a real run, so it never overlaps a model process.
"""
import argparse
import fcntl
import importlib
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import BOOK, SCRATCH, append_row, read_rows  # noqa: E402
import os  # noqa: E402
os.environ["RE_SCRATCH"] = str(SCRATCH)  # the kit's Recording writes to ~/scratch/rec/recordings/NAME while it runs
from recorded import Recording, scratch  # noqa: E402

KINDS = {
    "text-4b-free": "kind_text_4b",
    "text-06b-free": "kind_text_06b",
    "text-4b-constrained": "kind_text_4b_constrained",
    "text-4b-perfect": "kind_text_4b_perfect",
    "text-06b-constrained": "kind_text_06b_constrained",
    "vlm-2b": "kind_vlm_2b",
    "text-4b-constrained-lp": "kind_text_4b_constrained_lp",
    # Group B (plan items 21 to 24)
    "text-4b-constrained-docling": "kind_text_4b_constrained_docling",
    "text-4b-constrained-heldout-lp": "kind_text_4b_constrained_heldout_lp",
    "vlm-2b-heldout": "kind_vlm_2b_heldout",
    "text-4b-constrained-heldout": "kind_text_4b_constrained_heldout",
    "text-4b-constrained-drift": "kind_text_4b_constrained_drift",
    "answer-from-page": "kind_answer_from_page",
    "instructor-http": "kind_instructor_http",
    "timing": "kind_timing",
}
SMOKE_ROOT = Path.home() / "scratch" / "rec-b-smoke"
LOG = SCRATCH / "queue.log"
ROWS = "replies.jsonl"


def log(msg):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ} {msg}\n")
    print(msg, flush=True)


def main():
    global LOG
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=sorted(KINDS))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--smoke", action="store_true",
                    help="one item into ~/scratch/rec-b-smoke; nothing is copied into the book")
    args = ap.parse_args()
    if args.smoke:
        args.limit = 1
        LOG = SMOKE_ROOT / "queue.log"

    SCRATCH.mkdir(parents=True, exist_ok=True)
    lock = open(SCRATCH / "queue.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("another queue run holds ~/scratch/rec/queue.lock: one model process at a time")

    kind = importlib.import_module(KINDS[args.kind])
    if args.smoke:
        folder = SMOKE_ROOT / "recordings" / kind.NAME
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True, exist_ok=True)
        done_rows = []
        all_items = list(islice(kind.items(), 1))  # one item only: the smoke test never computes the whole set
    else:
        final = BOOK / "examples" / "data" / "recorded" / kind.NAME / ROWS
        folder = scratch() / "recordings" / kind.NAME
        folder.mkdir(parents=True, exist_ok=True)
        # Seed scratch from the book's copy, so rows from an earlier finished run are kept.
        done_rows = read_rows(folder / ROWS)
        if not done_rows and final.exists():
            shutil.copy(final, folder / ROWS)
            done_rows = read_rows(folder / ROWS)
        all_items = list(kind.items())  # computes the inputs the examples compute (cases, OCR, text layers)
    done = {(r["doc_id"], r["route"]): r["input_sha256"] for r in done_rows}

    log(f"{args.kind}: {len(done_rows)} row(s) already recorded{' (smoke)' if args.smoke else ''}")
    pending = []
    for item in all_items:
        if done.get((item["doc_id"], item["route"])) == _key(kind, item):
            continue
        pending.append(item)
    log(f"{args.kind}: {len(pending)} pending of {len(all_items)}")
    if args.limit is not None:
        pending = pending[: args.limit]

    if not pending:
        log(f"{args.kind}: nothing to record")
        return
    t0 = time.time()
    meta = kind.manifest()
    model, version = meta.pop("model_id"), meta.pop("model_version")
    prompt_sha = meta.pop("prompt_sha256_all")
    meta.pop("prompt_sha256", None)  # the per-prompt hashes stay in the manifest via prompt_sha256_all
    if args.smoke:
        (folder / "manifest.json").write_text(json.dumps(
            dict(meta, model=model, model_version=version, prompt_sha256=prompt_sha, smoke=True), indent=1,
            default=str) + "\n", encoding="utf-8")
        _record(kind, pending, folder)
    else:
        with Recording(kind.NAME, model=model, model_version=version, prompt_sha256=prompt_sha, fresh=False,
                       script=str(HERE / f"{kind.__name__}.py"), **meta) as out:
            _record(kind, pending, out)
    log(f"{args.kind}: finished {len(pending)} in {round(time.time() - t0)} s")


def _record(kind, pending, out):
    rows_path = out / ROWS
    state = kind.load_model()
    log(f"{kind.NAME}: model loaded")
    for item in pending:
        row = kind.run_item(state, item)
        append_row(rows_path, row)
        log(f"{kind.NAME}: {item['doc_id']} {item['route']} {row.get('completion_tokens', '')} tokens "
            f"{row.get('seconds', '')} s")
    del state


def _key(kind, item):
    if hasattr(kind, "key"):  # the kind's own input key (schema or grammar, where it has one)
        return kind.key(item)
    from common import input_key, prompt
    _, sha = prompt(kind.PROMPT_NAMES[item["kind"]])
    return input_key(item["text"], sha, "free", extra=kind.MODEL_ID["text-4b"])


if __name__ == "__main__":
    main()

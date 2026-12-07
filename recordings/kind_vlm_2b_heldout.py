"""Recording kind `vlm-2b-heldout`: the vision model on the 40 held-out receipts, exactly as `vlm-2b` reads the dev
receipts (same model, prompt, grammar, image scaling and sampling); only the split changes. Added after chapter 9's
first held-out run showed the router untested on held-out: the router's rule (the vision model for receipts) was fixed
on dev, and the held-out recordings held only the 4B route. Nothing about the rule changes with this recording.
"""
import sys

from common import BOOK, sha256_bytes
import kind_vlm_2b as base

NAME = "vlm-2b-heldout"
PROMPT_NAMES = base.PROMPT_NAMES
MAX_TOKENS = base.MAX_TOKENS
LOGPROBS = base.LOGPROBS
MODEL_ID = base.MODEL_ID
key = base.key
load_model = base.load_model
run_item = base.run_item


def items():
    sys.path.insert(0, str(BOOK / "examples"))
    from lib import cases  # noqa: E402

    for doc in cases.load_receipts("held"):
        png, size = base._scaled_png(doc["image_path"])
        yield {"kind": "receipt", "doc_id": doc["id"], "route": "image-960", "text": sha256_bytes(png),
               "image_png": png, "image_size": list(size)}


def manifest():
    return {**base.manifest(), "split": "held-out receipts (40)", "same_route_as": "vlm-2b"}

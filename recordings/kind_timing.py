"""Recording kind `timing`: the dedicated timing pass (plan item 14). Each route's model call, without logprobs, over
the dev documents, with the same models and SAMPLING as the recordings. Every second a chapter prints comes from here,
as a median with its count. Run it last, with nothing else on the machine.

Routes (one call per document):
  4b-free             Qwen3-4B free, chapter-1 route, 100 dev documents       (kind_text_4b)
  4b-constrained      Qwen3-4B under the grammar, chapter-1 route, 100 dev     (kind_text_4b_constrained)
  4b-constrained-docling  Qwen3-4B under the grammar, Docling Markdown, dev invoices with a recorded conversion
                                                                              (kind_text_4b_constrained_docling)
  06b-constrained     Qwen3-0.6B under the grammar, chapter-1 route, 100 dev  (kind_text_06b_constrained)
  vlm-receipts        Qwen3.5-2B under the grammar, the image in the call, 40 dev receipts (kind_vlm_2b)
The first call after each model load carries warm-up (plan item 12): its row has after_load true, so a median can
leave it out, and the printed count says how many calls it covers.
Models are loaded one at a time, in the order above; the holder releases the previous model first.
"""
import time

from common import RUNTIME, SAMPLING, input_key, machine, llama_build, package_versions, prompt, sha256_bytes
import kind_text_4b
import kind_text_4b_constrained as base
import kind_text_4b_constrained_docling as docling
import kind_text_06b
import kind_text_06b_constrained as b06
import kind_vlm_2b
from schema import dumps

NAME = "timing"
LOGPROBS = False
MODEL_ID = {"text-4b": kind_text_4b.MODEL_ID["text-4b"] + " | timing pass, one model at a time"}
ORDER = ["4b", "06b", "vlm"]


def items():
    for it in kind_text_4b.items():
        yield dict(it, route="4b-free", model="4b", mode="free")
    for it in base.items():
        yield dict(it, route="4b-constrained", model="4b", mode="constrained")
    for it in docling.items():
        yield dict(it, route="4b-constrained-docling", model="4b", mode="constrained")
    for it in b06.items():
        yield dict(it, route="06b-constrained", model="06b", mode="constrained")
    for it in kind_vlm_2b.items():
        yield dict(it, route="vlm-receipts", model="vlm", mode="constrained")


def _schema_sha(item):
    return "free" if item["mode"] == "free" else sha256_bytes(dumps(item["kind"]).encode("utf-8"))


def key(item):
    _, sha = _prompt(item)
    return input_key(item["text"], sha, _schema_sha(item), extra=f"{item['route']} | {MODEL_ID['text-4b']}")


class Holder:
    """One model in memory at a time; the first call after a load is flagged."""

    def __init__(self):
        self.name, self.llm, self.fresh = None, None, False

    def use(self, name):
        if self.name != name:
            self.llm = None
            if name == "4b":
                self.llm = kind_text_4b.load_model(False)
            elif name == "06b":
                self.llm = kind_text_06b.load_model(False)
            else:
                self.llm = kind_vlm_2b.load_model()
            self.name, self.fresh = name, True
        return self.llm


def load_model():
    return Holder()


def run_item(state, item):
    llm = state.use(item["model"])
    after_load = state.fresh
    state.fresh = False
    if item["route"] == "4b-free":
        row = kind_text_4b.reply(llm, item, *_prompt(item), logprobs=LOGPROBS)
    elif item["route"] in ("4b-constrained", "4b-constrained-docling"):
        row = base.reply(llm, item, *_prompt(item))
    elif item["route"] == "06b-constrained":
        row = b06.reply(llm, item, *_prompt(item))
    else:
        row = kind_vlm_2b.reply(llm, item, *_prompt(item))
    return dict(row, route=item["route"], after_load=after_load, timing_pass=True)


def _prompt(item):
    """The prompt file and hash the route uses: receipt-free for the VLM, the kind's own name for the text models."""
    name = "receipt-free" if item["model"] == "vlm" else kind_text_4b.PROMPT_NAMES[item["kind"]]
    return prompt(name)


def manifest():
    return {"model_id": MODEL_ID["text-4b"], "model_version": "a06e946b", "runtime": RUNTIME,
            "quantisation": "Q4_K_M (4B, VLM); Q8_0 (0.6B)", "decoding": "temperature 0, seed 42, per route",
            "prompt_sha256_all": "receipt-free and invoice-free, as the routes use them",
            "sampling": SAMPLING, "logprobs": LOGPROBS, "order": ORDER, "after_load_flag": True,
            "machine": machine(), "llama_build": llama_build(), "packages": package_versions()}

"""Recording kind `answer-from-page`: chapter 11's answers from the page (plan section 10, `answer-from-the-page`).
20 value-bearing research queries; each query's page is the top page by MaxSim over the pplx page-image vectors (pool
factor 1); then the vision model answers from the page image and the 4B model answers from the page's Markdown.
The value is scored later with chapter 2's normalisers. Each item is one call: 20 `vlm-page-image` then 20
`4b-page-markdown`, so the model is loaded twice, not 40 times.

Free replies, no grammar, no logprobs (the plan names no grammar for answers).

WAITS ON (items() yields nothing and says so on stderr until these exist):
  - pplx page-image vectors for every research page that has an image: examples/data/recorded/pplx-pages/images/
    (group A; at writing, 60 of the imaged pages are recorded);
  - pplx query vectors: examples/data/recorded/pplx-text query vectors, packed into .npz shards (plan item 25).
PROPOSED, NOT IN THE PLAN, for the editor to confirm: "value-bearing" means the answer contains a digit, and the 20 are
the first 20 such queries by query_id. The prompt `answer-from-page.txt` is a draft written for this kind.
"""
import base64
import json
import re
import sys
import time

import numpy as np

from common import BOOK, SAMPLING, input_key, machine, llama_build, package_versions, prompt, sha256_bytes, RUNTIME
import kind_text_4b
import kind_vlm_2b

NAME = "answer-from-page"
PROMPT_NAME = "answer-from-page"
MAX_TOKENS = 256
LOGPROBS = False
N_QUERIES = 20
MODEL_ID = {"text-4b": f"{kind_vlm_2b.MODEL_ID['text-4b']} | {kind_text_4b.MODEL_ID['text-4b']}"}
DATA = BOOK / "examples" / "data"
RESEARCH = DATA / "research"
from recorded import RECORDED  # read only: this kind writes through Recording in run_queue


def packed(name, group):
    """A packed vector group (plan item 25): {item ID: array} from the recording's .npz shards, as lib/pages.py reads it."""
    folder = RECORDED / name
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    out = {}
    for shard in manifest.get("shards", {}).get(group, []):
        with np.load(folder / shard) as z:
            out.update({key: z[key] for key in z.files})
    return out


def value_bearing(queries):
    """PROPOSED rule: the first N_QUERIES queries, by query_id, whose answer contains a digit."""
    picked = [q for q in sorted(queries, key=lambda q: q["query_id"]) if re.search(r"\d", q["answer"])]
    return picked[:N_QUERIES]


def retrieve(queries, pages):
    """Top page per query by MaxSim over the recorded pplx page-image vectors (pool 1). None while group A is short."""
    corpus = [p for p in pages if (RESEARCH / "images" / f"{p['page_id']}.jpg").exists()]
    page_vectors, query_vectors = packed("pplx-pages", "images"), packed("pplx-text", "queries")
    short = [p["page_id"] for p in corpus if p["page_id"] not in page_vectors]
    no_query = [q["query_id"] for q in queries if q["query_id"] not in query_vectors]
    if short or no_query:
        print(f"{NAME}: waits on group A: {len(short)} of {len(corpus)} imaged pages and {len(no_query)} of "
              f"{len(queries)} query vectors are not recorded yet", file=sys.stderr)
        return None
    qvecs = {q["query_id"]: query_vectors[q["query_id"]].astype(np.float32) for q in queries}
    best = {qid: (-np.inf, None) for qid in qvecs}
    for page in corpus:
        P = page_vectors[page["page_id"]].astype(np.float32)
        for qid, Q in qvecs.items():
            score = float((Q @ P.T).max(axis=1).sum())
            if score > best[qid][0]:
                best[qid] = (score, page["page_id"])
    return {qid: page_id for qid, (_, page_id) in best.items()}


def items():
    sys.path.insert(0, str(BOOK / "examples"))
    queries = [json.loads(line) for line in (RESEARCH / "queries.jsonl").read_text(encoding="utf-8").splitlines()]
    pages = [json.loads(line) for line in (RESEARCH / "pages.jsonl").read_text(encoding="utf-8").splitlines()]
    chosen = value_bearing(queries)
    top = retrieve(chosen, pages)
    if top is None:
        return
    by_id = {p["page_id"]: p for p in pages}
    # Vision-model items first, then the 4B items: the holder loads each model once.
    for q in chosen:
        png, size = kind_vlm_2b._scaled_png(RESEARCH / "images" / f"{top[q['query_id']]}.jpg")
        yield {"kind": "answer", "doc_id": q["query_id"], "route": "vlm-page-image", "text": sha256_bytes(png),
               "query": q["text"], "page_id": top[q["query_id"]], "image_png": png, "image_size": list(size)}
    for q in chosen:
        page_md = by_id[top[q["query_id"]]]["markdown"]
        yield {"kind": "answer", "doc_id": q["query_id"], "route": "4b-page-markdown", "text": page_md,
               "query": q["text"], "page_id": top[q["query_id"]]}


def _prompt():
    return prompt(PROMPT_NAME)


def key(item):
    """The queue's resume key: the page input and the question, the prompt and the model."""
    _, sha = _prompt()
    return input_key(item["text"] + "\n" + item["query"], sha, "free", extra=MODEL_ID["text-4b"])


class Holder:
    """Holds one model at a time: the vision model for the image items, the 4B model for the Markdown items."""

    def __init__(self):
        self.name, self.llm = None, None

    def use(self, name):
        if self.name != name:
            self.llm = None  # release the previous model before the next one loads
            self.llm = kind_vlm_2b.load_model() if name == "vlm" else kind_text_4b.load_model(LOGPROBS)
            self.name = name
        return self.llm


def load_model():
    return Holder()


def run_item(state, item):
    text, sha = _prompt()
    body_before, body_after = text.replace("{question}", item["query"]).split("{document}")
    t0 = time.perf_counter()
    if item["route"] == "vlm-page-image":
        llm = state.use("vlm")
        data_uri = "data:image/png;base64," + base64.b64encode(item["image_png"]).decode("ascii")
        content = [{"type": "text", "text": kind_vlm_2b.NO_THINK + body_before},
                   {"type": "image_url", "image_url": {"url": data_uri}}, {"type": "text", "text": body_after}]
        out = llm.create_chat_completion(messages=[{"role": "user", "content": content}], temperature=0,
                                         seed=SAMPLING["seed"], max_tokens=MAX_TOKENS)
    else:
        llm = state.use("4b")
        body = body_before + item["text"] + body_after
        out = llm.create_chat_completion(messages=[{"role": "user", "content": body}], temperature=0,
                                         seed=SAMPLING["seed"], max_tokens=MAX_TOKENS)
    seconds = round(time.perf_counter() - t0, 2)
    choice = out["choices"][0]
    return {"doc_id": item["doc_id"], "route": item["route"], "input_sha256": key(item), "page_id": item["page_id"],
            "reply": choice["message"]["content"], "finish_reason": choice.get("finish_reason"),
            "prompt_tokens": out["usage"]["prompt_tokens"], "completion_tokens": out["usage"]["completion_tokens"],
            "seconds": seconds, "prompt_sha256": sha, "logprobs_requested": False}


def manifest():
    _, sha = _prompt()
    return {"model_id": MODEL_ID["text-4b"], "model_version": "f6d5376b | a06e946b", "runtime": RUNTIME,
            "quantisation": "Q4_K_M (both)", "decoding": "free, no grammar",
            "prompt_sha256_all": f"answer-from-page:{sha}", "sampling": SAMPLING, "max_tokens": MAX_TOKENS,
            "logprobs": LOGPROBS, "retrieval": "pplx-embed-v2-late-0.6b page-image vectors, MaxSim, top 1, pool 1",
            "selection": "PROPOSED: first 20 queries by query_id whose answer has a digit",
            "machine": machine(), "llama_build": llama_build(), "packages": package_versions()}

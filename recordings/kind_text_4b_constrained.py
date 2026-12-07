"""Recording kind `text-4b-constrained`: the Qwen3-4B-Instruct-2507 Q4_K_M reply with the book's schema enforced by
llama.cpp's JSON-schema grammar (plan section 6: `grammar=LlamaGrammar.from_json_schema(...)`, same settings). The
prompt is the free prompt, unchanged; the schema is `schema.dumps(kind)`. Items are kind_text_4b's items (100 dev).

LOGPROBS is False (plan item 24): chapter 8's token logprobs come from `text-4b-constrained-lp`, a 45-item subset.
The first 22 rows here were recorded with logprobs before that change; their reply text is the same (greedy decoding).
"""
import time

from common import RUNTIME, SAMPLING, input_key, machine, llama_build, package_versions, prompt, sha256_bytes
import kind_text_4b
from schema import dumps

NAME = "text-4b-constrained"
PROMPT_NAMES = kind_text_4b.PROMPT_NAMES
MAX_TOKENS = kind_text_4b.MAX_TOKENS
LOGPROBS = False
MODEL_ID = {"text-4b": kind_text_4b.MODEL_ID["text-4b"] + " + JSON-schema grammar (recordings/schema.py)"}
_GRAMMARS = {}


def items():
    return kind_text_4b.items()


def load_model(logprobs=LOGPROBS):
    return kind_text_4b.load_model(logprobs)


def grammar(kind):
    """The grammar for one document type, built once: LlamaGrammar.from_json_schema on the schema's text."""
    if kind not in _GRAMMARS:
        from llama_cpp import LlamaGrammar

        _GRAMMARS[kind] = LlamaGrammar.from_json_schema(dumps(kind))
    return _GRAMMARS[kind]


def key(item):
    """The queue's resume key: includes the schema's hash, so constrained rows are not mistaken for free ones."""
    _, sha = prompt(PROMPT_NAMES[item["kind"]])
    schema_sha = sha256_bytes(dumps(item["kind"]).encode("utf-8"))
    return input_key(item["text"], sha, schema_sha, extra=MODEL_ID["text-4b"])


def reply(llm, item, prompt_text, prompt_sha, logprobs=LOGPROBS):
    schema_sha = sha256_bytes(dumps(item["kind"]).encode("utf-8"))
    body = prompt_text.replace("{document}", item["text"])
    key_ = input_key(item["text"], prompt_sha, schema_sha, extra=MODEL_ID["text-4b"])
    extra = {"logprobs": True, "top_logprobs": 3} if logprobs else {}
    t0 = time.perf_counter()
    out = llm.create_chat_completion(messages=[{"role": "user", "content": body}], temperature=0,
                                     seed=SAMPLING["seed"], max_tokens=MAX_TOKENS,
                                     grammar=grammar(item["kind"]), **extra)
    seconds = round(time.perf_counter() - t0, 2)
    choice = out["choices"][0]
    return {"doc_id": item["doc_id"], "route": item["route"], "input_sha256": key_,
            "text_sha256": sha256_bytes(item["text"].encode("utf-8")), "reply": choice["message"]["content"],
            "finish_reason": choice.get("finish_reason"), "prompt_tokens": out["usage"]["prompt_tokens"],
            "completion_tokens": out["usage"]["completion_tokens"], "seconds": seconds,
            "logprobs": (choice.get("logprobs") or {}).get("content", []), "prompt_sha256": prompt_sha,
            "schema_sha256": schema_sha, "logprobs_requested": logprobs}


def run_item(state, item):
    text, sha = prompt(PROMPT_NAMES[item["kind"]])
    return reply(state, item, text, sha)


def manifest():
    _, receipt_sha = prompt("receipt-free")
    _, invoice_sha = prompt("invoice-free")
    schemas = {k: sha256_bytes(dumps(k).encode("utf-8")) for k in ("receipt", "invoice")}
    return {"model_id": MODEL_ID["text-4b"], "model_version": "a06e946b", "runtime": RUNTIME,
            "quantisation": "Q4_K_M", "decoding": "llama.cpp JSON-schema grammar",
            "prompt_sha256_all": f"receipt:{receipt_sha} invoice:{invoice_sha}",
            "schema_sha256": schemas, "sampling": SAMPLING, "logprobs": LOGPROBS,
            "prompt_sha256": {"receipt": receipt_sha, "invoice": invoice_sha},
            "max_tokens": MAX_TOKENS, "machine": machine(), "llama_build": llama_build(),
            "packages": package_versions()}

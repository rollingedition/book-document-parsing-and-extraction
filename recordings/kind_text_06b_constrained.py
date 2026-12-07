"""Recording kind `text-06b-constrained`: Qwen3-0.6B Q8_0 under the book's schema, enforced by llama.cpp's JSON-schema
grammar (plan section 6: the 0.6B free and constrained recordings, 100 dev each, chapters 3, 9 and 12). The prompt is
the free prompt with the `/no_think` line, as in `text-06b-free`; the grammar is `schema.dumps(kind)`.

LOGPROBS is False (plan section 6, item 16).
"""
import time

from common import RUNTIME, SAMPLING, input_key, machine, llama_build, package_versions, prompt, sha256_bytes
import kind_text_06b
from schema import dumps

NAME = "text-06b-constrained"
PROMPT_NAMES = kind_text_06b.PROMPT_NAMES
MAX_TOKENS = kind_text_06b.MAX_TOKENS
NO_THINK = kind_text_06b.NO_THINK
LOGPROBS = False
MODEL_ID = {"text-4b": kind_text_06b.MODEL_ID["text-4b"] + " + JSON-schema grammar (recordings/schema.py)"}
_GRAMMARS = {}


def items():
    return kind_text_06b.items()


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


def load_model(logprobs=LOGPROBS):
    return kind_text_06b.load_model(logprobs)


def reply(llm, item, prompt_text, prompt_sha, logprobs=LOGPROBS):
    schema_sha = sha256_bytes(dumps(item["kind"]).encode("utf-8"))
    body = NO_THINK + prompt_text.replace("{document}", item["text"])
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
    return {"model_id": MODEL_ID["text-4b"], "model_version": "23749fef", "runtime": RUNTIME,
            "quantisation": "Q8_0", "decoding": "llama.cpp JSON-schema grammar",
            "prompt_sha256_all": f"receipt:{receipt_sha} invoice:{invoice_sha}",
            "schema_sha256": schemas, "sampling": SAMPLING, "logprobs": LOGPROBS,
            "prompt_sha256": {"receipt": receipt_sha, "invoice": invoice_sha},
            "max_tokens": MAX_TOKENS, "thinking": "off, /no_think line", "machine": machine(),
            "llama_build": llama_build(), "packages": package_versions()}

"""Recording kind `text-06b-free`: Qwen3-0.6B Q8_0 free replies on the same 100 dev documents as `text-4b-free` (plan
section 6). The prompt is the book's free prompt, unchanged, with one `/no_think` line before it: the 0.6B model opens a
`<think>` block otherwise (plan section 6, decision 5), and llama-cpp-python 0.3.38 has no chat-template switch for it.
The prefix is part of the model id below, so it is part of every row's input key.

LOGPROBS is False (plan section 6, item 16): the model loads without `logits_all` and the reply asks for no logprobs.
"""
import time

from common import PROBE_LLM, RUNTIME, SAMPLING, input_key, machine, llama_build, package_versions, prompt, sha256_bytes
import kind_text_4b

NAME = "text-06b-free"
PROMPT_NAMES = kind_text_4b.PROMPT_NAMES
MAX_TOKENS = kind_text_4b.MAX_TOKENS
NO_THINK = "/no_think\n"
GGUF = PROBE_LLM / "models/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf"
GGUF_SHA256 = "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031"
LOGPROBS = False
# The queue's skip check reads kind.MODEL_ID["text-4b"] (run_queue.py `_key`), so the key has that name.
MODEL_ID = {"text-4b": "Qwen/Qwen3-0.6B-GGUF Qwen3-0.6B-Q8_0.gguf (head 23749fef, sha256 9465e63a) "
                       "with a /no_think line before the prompt"}


def items():
    return kind_text_4b.items()


def key(item):
    """The queue's resume key: the same input key `reply` writes, with the free schema."""
    _, sha = prompt(PROMPT_NAMES[item["kind"]])
    return input_key(item["text"], sha, "free", extra=MODEL_ID["text-4b"])


def load_model(logprobs=LOGPROBS):
    from llama_cpp import Llama

    return Llama(model_path=str(GGUF), n_ctx=SAMPLING["n_ctx"], n_threads=SAMPLING["n_threads"],
                 n_batch=SAMPLING["n_batch"], seed=SAMPLING["seed"], logits_all=logprobs, verbose=False)


def reply(llm, item, prompt_text, prompt_sha, logprobs=LOGPROBS):
    body = NO_THINK + prompt_text.replace("{document}", item["text"])
    key_ = input_key(item["text"], prompt_sha, "free", extra=MODEL_ID["text-4b"])
    extra = {"logprobs": True, "top_logprobs": 3} if logprobs else {}
    t0 = time.perf_counter()
    out = llm.create_chat_completion(messages=[{"role": "user", "content": body}], temperature=0,
                                     seed=SAMPLING["seed"], max_tokens=MAX_TOKENS, **extra)
    seconds = round(time.perf_counter() - t0, 2)
    choice = out["choices"][0]
    return {"doc_id": item["doc_id"], "route": item["route"], "input_sha256": key_,
            "text_sha256": sha256_bytes(item["text"].encode("utf-8")), "reply": choice["message"]["content"],
            "finish_reason": choice.get("finish_reason"), "prompt_tokens": out["usage"]["prompt_tokens"],
            "completion_tokens": out["usage"]["completion_tokens"], "seconds": seconds,
            "logprobs": (choice.get("logprobs") or {}).get("content", []), "prompt_sha256": prompt_sha,
            "logprobs_requested": logprobs}


def run_item(state, item):
    text, sha = prompt(PROMPT_NAMES[item["kind"]])
    return reply(state, item, text, sha)


def manifest():
    _, receipt_sha = prompt("receipt-free")
    _, invoice_sha = prompt("invoice-free")
    return {"model_id": MODEL_ID["text-4b"], "model_version": "23749fef", "runtime": RUNTIME,
            "quantisation": "Q8_0", "gguf_sha256": GGUF_SHA256,
            "prompt_sha256_all": f"receipt:{receipt_sha} invoice:{invoice_sha}",
            "sampling": SAMPLING, "prompt_sha256": {"receipt": receipt_sha, "invoice": invoice_sha},
            "max_tokens": MAX_TOKENS, "thinking": "off, /no_think line", "logprobs": LOGPROBS,
            "machine": machine(), "llama_build": llama_build(), "packages": package_versions()}

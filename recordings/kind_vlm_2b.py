"""Recording kind `vlm-2b`: Qwen3.5-2B Q4_K_M with its F16 mmproj reading the receipt image itself, under the receipt
JSON-schema grammar, in one call (plan section 6: `MTMDChatHandler`, image and schema together, 4 threads, images
scaled to 960 px, n_ctx 4096). Receipts only: the 40 dev receipts (plan section 6's table). The prompt is the free
receipt prompt; its `{document}` line is where the image goes. LOGPROBS is False and the model loads without
`logits_all` (plan section 6, item 16): the row holds the raw reply, tokens and time.
"""
import base64
import io
import sys
import time

from common import BOOK, MODELS, RUNTIME, SAMPLING, input_key, machine, llama_build, package_versions, prompt, sha256_bytes
from schema import dumps

NAME = "vlm-2b"
PROMPT_NAMES = {"receipt": "receipt-free"}
MAX_TOKENS = 1024
MAX_SIDE = 960
LOGPROBS = False
NO_THINK = "/no_think\n"
MODEL_ID = {"text-4b": "unsloth/Qwen3.5-2B-GGUF Qwen3.5-2B-Q4_K_M.gguf (sha256 aaf42c8b) + mmproj-F16.gguf "
                       "(sha256 7035e9cb), head f6d5376b, grammar, PNG scaled to 960 px, /no_think line"}
MMPROJ_SHA256 = "7035e9cb8d7c6a9681d07eef9a364783e86ea4cd73faab2eabb4f43a101830c7"
GGUF_SHA256 = "aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223"


def _scaled_png(path):
    from PIL import Image

    img = Image.open(path).convert("RGB")
    if max(img.size) > MAX_SIDE:
        img.thumbnail((MAX_SIDE, MAX_SIDE))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue(), img.size


def items():
    sys.path.insert(0, str(BOOK / "examples"))
    from lib import cases  # noqa: E402

    for doc in cases.load_receipts("dev"):
        png, size = _scaled_png(doc["image_path"])
        yield {"kind": "receipt", "doc_id": doc["id"], "route": "image-960", "text": sha256_bytes(png),
               "image_png": png, "image_size": list(size)}


def key(item):
    """The queue's resume key: the grammar's schema hash, as `reply` writes it."""
    _, sha = prompt(PROMPT_NAMES[item["kind"]])
    schema_sha = sha256_bytes(dumps("receipt").encode("utf-8"))
    return input_key(item["text"], sha, schema_sha, extra=MODEL_ID["text-4b"])


def load_model():
    from llama_cpp import Llama
    from llama_cpp.llama_chat_format import MTMDChatHandler

    handler = MTMDChatHandler(clip_model_path=str(MODELS["vlm-qwen35-2b-mmproj"]), verbose=False, use_gpu=False)
    return Llama(model_path=str(MODELS["vlm-qwen35-2b"]), chat_handler=handler, n_ctx=SAMPLING["n_ctx"],
                 n_threads=SAMPLING["n_threads"], n_threads_batch=SAMPLING["n_threads"],
                 n_batch=SAMPLING["n_batch"], seed=SAMPLING["seed"], verbose=False)


_GRAMMAR = {}


def grammar():
    if "receipt" not in _GRAMMAR:
        from llama_cpp import LlamaGrammar

        _GRAMMAR["receipt"] = LlamaGrammar.from_json_schema(dumps("receipt"))
    return _GRAMMAR["receipt"]


def reply(llm, item, prompt_text, prompt_sha):
    schema_sha = sha256_bytes(dumps("receipt").encode("utf-8"))
    before, after = prompt_text.split("{document}")
    data_uri = "data:image/png;base64," + base64.b64encode(item["image_png"]).decode("ascii")
    content = [{"type": "text", "text": NO_THINK + before}, {"type": "image_url", "image_url": {"url": data_uri}},
               {"type": "text", "text": after}]
    key = input_key(item["text"], prompt_sha, schema_sha, extra=MODEL_ID["text-4b"])
    t0 = time.perf_counter()
    out = llm.create_chat_completion(messages=[{"role": "user", "content": content}], temperature=0,
                                     seed=SAMPLING["seed"], max_tokens=MAX_TOKENS, grammar=grammar())
    seconds = round(time.perf_counter() - t0, 2)
    choice = out["choices"][0]
    return {"doc_id": item["doc_id"], "route": item["route"], "input_sha256": key,
            "image_sha256": item["text"], "image_size": item["image_size"], "reply": choice["message"]["content"],
            "finish_reason": choice.get("finish_reason"), "prompt_tokens": out["usage"]["prompt_tokens"],
            "completion_tokens": out["usage"]["completion_tokens"], "seconds": seconds,
            "prompt_sha256": prompt_sha, "schema_sha256": schema_sha, "logprobs_requested": LOGPROBS}


def run_item(state, item):
    text, sha = prompt(PROMPT_NAMES[item["kind"]])
    return reply(state, item, text, sha)


def manifest():
    _, receipt_sha = prompt("receipt-free")
    return {"model_id": MODEL_ID["text-4b"], "model_version": "f6d5376b", "runtime": RUNTIME,
            "quantisation": "Q4_K_M + F16 mmproj", "decoding": "llama.cpp JSON-schema grammar, one call with the image",
            "gguf_sha256": GGUF_SHA256, "mmproj_sha256": MMPROJ_SHA256,
            "prompt_sha256_all": f"receipt:{receipt_sha}", "prompt_sha256": {"receipt": receipt_sha},
            "sampling": SAMPLING, "max_tokens": MAX_TOKENS, "image_max_side": MAX_SIDE, "logprobs": LOGPROBS,
            "machine": machine(), "llama_build": llama_build(), "packages": package_versions()}

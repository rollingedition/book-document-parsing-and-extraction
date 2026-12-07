"""Recording kind `instructor-http`: Instructor's HTTP exchanges for chapter 3's `instructor-retries` (plan section 6:
4 documents, plus the forced-truncation retry; plan item 21).

Runtime: llama-cpp-python's own OpenAI-compatible server (`llama_cpp.server.app.create_app`, a fastapi 0.141.1 app)
serving Qwen3-4B-Instruct-2507 Q4_K_M on 127.0.0.1, in TOOLS mode (the only Instructor mode that worked at the pin,
llm.md, item 8). The client is `openai` with an httpx transport that records each exchange, normalised: the path and
the JSON bodies, with response ids and timestamps replaced by sequence numbers and no headers but content-type. Only
the local server's replies are recorded; nothing leaves the machine.

Items: the first 4 dev receipts (RapidOCR text, the receipt prompt), route `instructor-tools`; and the forced-truncation
retry on the first of them, route `instructor-tools-forced-truncation`: the first request's max_tokens is forced to 24,
so the reply is cut off and fails validation; Instructor's retry then goes out with the normal budget.
LOGPROBS is False. The server path is the one chapter 3 says it uses; the in-process library path records the main
replies (plan section 6).
"""
import copy
import json
import socket
import sys
import threading
import time
from importlib.metadata import version

import httpx

from common import BOOK, MODELS, RUNTIME, SAMPLING, input_key, machine, prompt, sha256_bytes
from schema import dumps

NAME = "instructor-http"
MODEL_ALIAS = "qwen3-4b-instruct-2507"
MODEL_ID = {"text-4b": "unsloth/Qwen3-4B-Instruct-2507-GGUF Qwen3-4B-Instruct-2507-Q4_K_M.gguf (head a06e946b) "
                       "via llama_cpp.server (fastapi), Instructor TOOLS mode"}
PROMPT_NAME = "receipt-free"
ROUTE = "instructor-tools"
FORCED_ROUTE = "instructor-tools-forced-truncation"
N_DOCS = 4
FORCED_MAX_TOKENS = 24
MAX_TOKENS = 1024
MAX_RETRIES = 2
LOGPROBS = False


def items():
    sys.path.insert(0, str(BOOK / "examples"))
    from lib import cases, ocr  # noqa: E402

    docs = cases.load_receipts("dev")[:N_DOCS]
    texts = [(doc, ocr.receipt_text(doc["image_path"])) for doc in docs]
    for doc, text in texts:
        yield {"kind": "receipt", "doc_id": doc["id"], "route": ROUTE, "text": text}
    doc, text = texts[0]
    yield {"kind": "receipt", "doc_id": doc["id"], "route": FORCED_ROUTE, "text": text,
           "forced_max_tokens": FORCED_MAX_TOKENS}


def key(item):
    _, sha = prompt(PROMPT_NAME)
    schema_sha = sha256_bytes(dumps("receipt").encode("utf-8"))
    return input_key(item["text"], sha, schema_sha, extra=f"{MODEL_ID['text-4b']} | {item['route']}")


_SEQ = {}


def _normal_id(value):
    """One sequence number per distinct id, so the same id in the same place reads the same in every recording."""
    if value not in _SEQ:
        _SEQ[value] = f"id-{len(_SEQ) + 1}"
    return _SEQ[value]


def normalise(obj):
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k == "system_fingerprint":
                continue
            if k == "created" and isinstance(v, int):
                out[k] = 0
            elif k in ("id", "tool_call_id") and isinstance(v, str):
                out[k] = _normal_id(v)
            else:
                out[k] = normalise(v)
        return out
    if isinstance(obj, list):
        return [normalise(v) for v in obj]
    return obj


class Recorder(httpx.BaseTransport):
    """Sends each request to the local server and keeps a normalised copy of the exchange."""

    def __init__(self, force_max_tokens=None):
        self.inner = httpx.HTTPTransport()
        self.force = force_max_tokens
        self.exchanges = []

    def handle_request(self, request):
        body = json.loads(request.content) if request.content else None
        forced = self.force is not None and not self.exchanges
        if forced and isinstance(body, dict):
            body["max_tokens"] = self.force
            if "max_completion_tokens" in body:
                body["max_completion_tokens"] = self.force
            request = httpx.Request(request.method, request.url, headers=[
                (k, v) for k, v in request.headers.items() if k.lower() != "content-length"],
                content=json.dumps(body).encode("utf-8"))
        response = self.inner.handle_request(request)
        raw = response.read()
        headers = [(k, v) for k, v in response.headers.items()
                   if k.lower() not in ("content-length", "content-encoding", "transfer-encoding")]
        self.exchanges.append({
            "method": request.method, "path": request.url.path, "forced_max_tokens": forced,
            "request": normalise(body), "status": response.status_code,
            "response": normalise(json.loads(raw)) if raw else None})
        return httpx.Response(response.status_code, headers=headers, content=raw, request=request)


class Server:
    """The llama-cpp-python server app under uvicorn, on a free local port."""

    def __init__(self):
        import uvicorn
        from llama_cpp.server.app import create_app
        from llama_cpp.server.settings import ModelSettings, ServerSettings

        settings = ModelSettings(model=str(MODELS["text-4b"]), model_alias=MODEL_ALIAS, n_ctx=SAMPLING["n_ctx"],
                                 n_threads=SAMPLING["n_threads"], n_batch=SAMPLING["n_batch"],
                                 seed=SAMPLING["seed"], verbose=False)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        app = create_app(server_settings=ServerSettings(host="127.0.0.1", port=self.port), model_settings=[settings])
        self.server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="warning"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        deadline = time.time() + 600
        while not self.server.started:
            if time.time() > deadline or not self.thread.is_alive():
                raise RuntimeError("the llama.cpp server did not start")
            time.sleep(0.5)

    def client(self, recorder):
        import instructor
        import openai

        raw = openai.OpenAI(base_url=f"http://127.0.0.1:{self.port}/v1", api_key="local-no-key",
                            http_client=httpx.Client(transport=recorder))
        return instructor.from_openai(raw, mode=instructor.Mode.TOOLS)


def load_model():
    return Server()


def run_item(state, item):
    from lib.receipts import MODELS as SCHEMA_MODELS  # noqa: E402  (the book's Receipt model, as the examples use it)

    body_text, _ = prompt(PROMPT_NAME)
    body = body_text.replace("{document}", item["text"])
    recorder = Recorder(force_max_tokens=item.get("forced_max_tokens"))
    client = state.client(recorder)
    t0 = time.perf_counter()
    error, result = None, None
    try:
        result = client.chat.completions.create(
            model=MODEL_ALIAS, response_model=SCHEMA_MODELS["receipt"], max_retries=MAX_RETRIES,
            messages=[{"role": "user", "content": body}], temperature=0, seed=SAMPLING["seed"],
            max_tokens=MAX_TOKENS)
    except Exception as exc:  # the row keeps the exchanges and the error; the run goes on
        error = f"{type(exc).__name__}: {str(exc)[:300]}"
    seconds = round(time.perf_counter() - t0, 2)
    return {"doc_id": item["doc_id"], "route": item["route"], "input_sha256": key(item),
            "text_sha256": sha256_bytes(item["text"].encode("utf-8")), "exchanges": recorder.exchanges,
            "attempts": len(recorder.exchanges), "result": result.model_dump(mode="json") if result else None,
            "error": error, "seconds": seconds, "logprobs_requested": LOGPROBS}


def manifest():
    _, sha = prompt(PROMPT_NAME)
    names = ("instructor", "openai", "httpx", "fastapi", "starlette", "uvicorn", "opentelemetry-api",
             "llama-cpp-python")
    return {"model_id": MODEL_ID["text-4b"], "model_version": "a06e946b", "runtime": RUNTIME,
            "quantisation": "Q4_K_M", "decoding": "llama.cpp server, TOOLS mode, temperature 0, seed 42",
            "prompt_sha256_all": f"receipt:{sha}", "prompt_sha256": {"receipt": sha},
            "schema_sha256": {"receipt": sha256_bytes(dumps("receipt").encode("utf-8"))},
            "sampling": SAMPLING, "max_retries": MAX_RETRIES, "max_tokens": MAX_TOKENS,
            "forced_max_tokens": FORCED_MAX_TOKENS, "logprobs": LOGPROBS,
            "normalisation": "id and tool_call_id to sequence numbers, created to 0, system_fingerprint dropped, "
                             "headers reduced to none (content-length, encoding and transfer headers left out)",
            "server_packages": {n: version(n) for n in names}, "machine": machine()}

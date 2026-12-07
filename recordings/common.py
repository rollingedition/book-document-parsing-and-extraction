"""Shared by the recording kinds: the pinned runtime, sampling, the machine facts, hashes and the row store.

A kind's item is keyed by (doc_id, route). Its row stores the input's SHA-256, so the replay reader can tell when a
recorded input differs from the input an example computes on another machine (plan section 6, Risk 2).
"""
import hashlib
import json
import os
import platform
from pathlib import Path

BOOK = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
SCRATCH = Path(os.environ.get("RE_SCRATCH", Path.home() / "scratch")) / "rec"
PROMPTS = HERE / "prompts"

# Sampling and runtime, pinned (plan section 6): temperature 0, seed 42, 4 threads, n_ctx 4096, n_batch 512.
SAMPLING = {"temperature": 0, "seed": 42, "n_threads": 4, "n_ctx": 4096, "n_batch": 512}
RUNTIME = "llama-cpp-python 0.3.38"
PROBE_LLM = Path.home() / "scratch" / "probe-llm"
MODELS = {
    "text-4b": PROBE_LLM / "models/Qwen3-4B-Instruct-2507-GGUF/Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
    "vlm-qwen35-2b": PROBE_LLM / "models/qwen35/Qwen3.5-2B-Q4_K_M.gguf",
    "vlm-qwen35-2b-mmproj": PROBE_LLM / "models/qwen35/mmproj-F16.gguf",
}
MODEL_ID = {
    "text-4b": "unsloth/Qwen3-4B-Instruct-2507-GGUF Qwen3-4B-Instruct-2507-Q4_K_M.gguf (head a06e946b)",
    "vlm-qwen35-2b": "unsloth/Qwen3.5-2B-GGUF Qwen3.5-2B-Q4_K_M.gguf + mmproj-F16.gguf (head f6d5376b)",
}


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    return sha256_bytes(Path(path).read_bytes())


def prompt(name):
    """The prompt file's text and its hash (recorded in the manifest)."""
    data = (PROMPTS / f"{name}.txt").read_bytes()
    return data.decode("utf-8"), sha256_bytes(data)


def input_key(text, prompt_sha, schema_sha, extra=""):
    """The SHA-256 of everything that determines a reply: input text, prompt, schema or grammar, settings."""
    settings = json.dumps({**SAMPLING, "extra": extra}, sort_keys=True)
    return sha256_bytes("\n".join([sha256_bytes(text.encode()), prompt_sha, schema_sha, settings]).encode())


def cpu_model():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def machine():
    return {"cpu": cpu_model(), "vcpus": os.cpu_count(), "threads": SAMPLING["n_threads"]}


def llama_build():
    import llama_cpp

    try:
        info = llama_cpp.llama_print_system_info()
        info = info.decode() if isinstance(info, bytes) else str(info)
    except Exception:
        info = "unavailable"
    return {"llama_cpp_python": llama_cpp.__version__, "system_info": info.strip()[:300]}


def package_versions():
    from importlib.metadata import version

    out = {}
    for name in ("llama-cpp-python", "pypdf", "pypdfium2", "rapidocr", "onnxruntime", "instructor", "openai",
                 "httpx", "pydantic", "numpy", "Pillow"):
        try:
            out[name] = version(name)
        except Exception:
            out[name] = "absent"
    return out


def read_rows(path):
    """Rows as written, one JSON object per line; a torn last line (a killed run) is skipped."""
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def append_row(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True, default=float) + "\n")
        fh.flush()
        os.fsync(fh.fileno())

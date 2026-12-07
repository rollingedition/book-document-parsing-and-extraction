"""Group A's shared settings: two threads, the pinned Docling artifacts (offline), the dev-invoice listing, the machine,
and the smoke switch. Used by the group_a_*.py recordings, which run under the book's examples venv or the previous
Docling pin's venv, so this module imports nothing heavy.

A smoke run (GROUP_A_SMOKE=1) takes one item and records under a "-smoke" name; delete that output afterwards.
"""
import glob
import json
import os
import platform
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("RE_SCRATCH", str(Path.home() / "scratch" / "rec-a"))

BOOK = Path(__file__).resolve().parent.parent
DATA = BOOK / "examples" / "data"
THREADS = 2
SEED = 0  # the book's seed (examples/lib/__init__.py)
SMOKE = os.environ.get("GROUP_A_SMOKE") == "1"
# The retrieval probes' Hugging Face cache already holds the pplx and colSmol snapshots at their pins.
PROBE_HUB = Path.home() / "scratch" / "probe-retrieval" / "hf_home" / "hub"

MODELS_REPO, MODELS_REV = "docling-project/docling-models", "fc0f2d45e2218ea24bce5045f58a389aed16dc23"
LAYOUT_REPO, LAYOUT_REV = "docling-project/docling-layout-heron", "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8"


def name(recording):
    """The recording's name; a smoke run gets a suffix so its output can be deleted without touching the real one."""
    return recording + ("-smoke" if SMOKE else "")


def artifacts_path():
    """Docling's artifacts folder: the two pinned repositories as links to their offline snapshots (as lib/layout.py)."""
    import huggingface_hub
    from huggingface_hub import snapshot_download

    folder = Path(os.environ.get("HF_HOME") or huggingface_hub.constants.HF_HOME) / "docling-artifacts"
    folder.mkdir(parents=True, exist_ok=True)
    for repo, rev in ((MODELS_REPO, MODELS_REV), (LAYOUT_REPO, LAYOUT_REV)):
        target = snapshot_download(repo, revision=rev, local_files_only=True)
        link = folder / repo.replace("/", "--")
        if link.is_symlink() and (not link.exists() or os.readlink(link) != str(target)):
            link.unlink()
        if not link.exists():
            link.symlink_to(target, target_is_directory=True)
    try:  # RapidOCR's three ONNX models ship in the rapidocr package (rapidocr==3.10.0); Docling reads them from here
        import rapidocr

        ocr = folder / "RapidOcr"
        ocr.mkdir(exist_ok=True)
        for model in (Path(rapidocr.__file__).parent / "models").glob("*.onnx"):
            if not (ocr / model.name).exists():
                (ocr / model.name).symlink_to(model)
    except ImportError:
        pass  # the previous-pin runtime does no OCR
    return str(folder)


def dev_invoices(cls=None):
    """Dev invoices as the generator wrote them, sorted by ID; `pdf_path` is the file beside the JSON."""
    out = []
    for path in sorted(glob.glob(str(DATA / "invoices" / "inv-dev-*.json"))):
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        if cls is None or doc["class"] == cls:
            doc["pdf_path"] = path[:-5] + ".pdf"
            out.append(doc)
    return sorted(out, key=lambda d: d["id"])


def extract_page(pdf, index, out_dir):
    """One page of a PDF as a single-page PDF in scratch, for converting one page at a time."""
    from pypdf import PdfReader, PdfWriter

    out_dir.mkdir(parents=True, exist_ok=True)
    writer = PdfWriter()
    writer.add_page(PdfReader(pdf).pages[index])
    target = out_dir / f"{Path(pdf).stem}-p{index:03d}.pdf"
    with open(target, "wb") as fh:
        writer.write(fh)
    return target


def machine():
    cpu = "unknown"
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        cpu = platform.processor() or "unknown"
    return {"cpu": cpu, "vcpus": os.cpu_count(), "threads": THREADS}


def clean_docling(doc):
    """Docling's JSON export with the file's name and binary hash removed."""
    data = doc.export_to_dict()
    data.pop("origin", None)
    return data

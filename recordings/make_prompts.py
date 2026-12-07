"""Writes the book's prompts from the schema's field descriptions (examples/lib/receipts.py), so they can't drift.

One prompt per document type serves both decodings (plan section 4): the free recording sends it as it is, and the
constrained recording sends the same text with the grammar from schema.py. `{document}` is replaced by the
document's text. No few-shot example: none can name a graded document.

    python make_prompts.py          # rewrites prompts/receipt-free.txt and prompts/invoice-free.txt
    python make_prompts.py --check  # exits 1 if either file differs from the schema
"""
import sys
from pathlib import Path

from schema import MODELS, optional_fields

PROMPTS = Path(__file__).resolve().parent / "prompts"


def _keys(model, indent=""):
    optional = set(optional_fields(model))
    lines = []
    for name, info in model.model_fields.items():
        mark = "" if name in optional else " (always a value)"
        lines.append(f'{indent}- "{name}"{mark}: {info.description}.')
        item = getattr(info.annotation, "__args__", (None,))[0]
        if isinstance(item, type) and hasattr(item, "model_fields"):
            lines.append(f"{indent}  Each entry is an object with these keys:")
            lines.extend(_keys(item, indent + "  "))
    return lines


def render(kind):
    model = MODELS[kind]
    return "\n".join([
        f"You extract fields from the text of one {kind}. The text is between the lines BEGIN and END. "
        "Reply with one JSON object and nothing else, with exactly these keys, in this order:",
        *_keys(model),
        "Copy text and amounts exactly as printed, including separators, signs and any currency mark"
        + ("; only dates are rewritten, as YYYY-MM-DD" if any("date" in f for f in model.model_fields) else "")
        + ". Do not add, round or compute values. A key marked (always a value) never holds null. "
        f"Any other key holds null when its value is not on the {kind}.",
        "",
        "BEGIN",
        "{document}",
        "END",
        "",
    ])


def main(check=False):
    stale = []
    for kind in MODELS:
        path = PROMPTS / f"{kind}-free.txt"
        text = render(kind)
        if path.exists() and path.read_text(encoding="utf-8") == text:
            continue
        stale.append(path.name)
        if not check:
            path.write_text(text, encoding="utf-8")
    if check and stale:
        sys.exit(f"prompts differ from the schema: {', '.join(stale)}; run make_prompts.py")


if __name__ == "__main__":
    main(check="--check" in sys.argv)

"""The JSON Schemas for the constrained recordings (plan section 6), derived from the book's models.

The models live in examples/lib/receipts.py, the same ones the examples validate with; this module only adds the
path and exposes their JSON Schemas, so a recording and an example can't disagree on a field name. No `pattern` or
`format` keyword appears (plan section 4). The prompts are generated from the same models by make_prompts.py.
"""
import json
import sys
from pathlib import Path

_EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
if str(_EXAMPLES) not in sys.path:
    sys.path.insert(0, str(_EXAMPLES))

from lib.receipts import MODELS, optional_fields, required_fields  # noqa: E402

SCHEMAS = {kind: model.model_json_schema() for kind, model in MODELS.items()}
for _schema in SCHEMAS.values():
    _text = json.dumps(_schema)
    assert '"pattern"' not in _text and '"format"' not in _text, "llama.cpp's grammar can't take pattern or format"


def dumps(name):
    """The schema as the text given to LlamaGrammar.from_json_schema and hashed into each recording's key."""
    return json.dumps(SCHEMAS[name], sort_keys=True)

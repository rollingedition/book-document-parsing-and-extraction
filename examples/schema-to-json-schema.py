"""What pydantic writes for the book's receipt and invoice models, which is the schema the grammar is built from. The
points rest on three things: every key is listed as required, null is what makes a field optional, and the book sorts
the keys before it builds the grammar, while pydantic declares them in another order. The invoice's money fields come
after its line items in both orders, so the order of the keys is a choice the schema makes."""
from lib import receipts, schemas  # first: lib fixes the threads and seeds

from decimal import Decimal
import json

from pydantic import BaseModel


class DecimalProbe(BaseModel):
    """Why amounts are strings: a Decimal field's schema carries both a number and a string."""
    total: Decimal


for name, model in receipts.MODELS.items():
    schema = schemas.json_schema(model)
    props = schema["properties"]
    nullable = [k for k, v in props.items() if schemas.allows_null(v)]
    print(f"{name} fields: {len(props)}")
    print(f"{name} listed as required: {len(schema['required'])}")
    print(f"{name} allowing null: {len(nullable)}")
    print(f"{name} must hold a value: {len(receipts.required_fields(model))}")
    print(f"{name} enum fields: {', '.join(schemas.enum_fields(schema))}")
    # the book sorts the keys before the grammar is built (schemas.dumps), so the order below is the sort's, not pydantic's
    print(f"{name} key order after the book's sort: {', '.join(schemas.sorted_properties(model))}")

# no pattern or format keyword: llama-cpp-python mistranslates pattern and has not been tested with format
used = schemas.keywords_used(receipts.Receipt.model_json_schema(), {"pattern", "format"}) | \
    schemas.keywords_used(receipts.Invoice.model_json_schema(), {"pattern", "format"})
print("pattern or format keywords:", len(used))
assert not used

order = schemas.sorted_properties(receipts.Invoice)
# the keys the grammar writes after line_items: the invoice's money fields come among them, as the prose says
after = order[order.index("line_items") + 1:]
money_after = [k for k in after if k in ("subtotal", "tax", "total")]
print(f"invoice fields after line_items: {len(after)}")
print(f"money fields after line_items: {len(money_after)}")
print(f"money fields after line_items, names: {', '.join(money_after)}")
assert set(money_after) == {"subtotal", "tax", "total"}
# pydantic's declared order, before the book's sort: the money fields come after line_items there too
declared = list(receipts.Invoice.model_json_schema()["properties"])
declared_money_after = [k for k in declared[declared.index("line_items") + 1:] if k in ("subtotal", "tax", "total")]  # + 1: the fields after line_items, not line_items itself
print(f"money fields after line_items as pydantic declares them: {len(declared_money_after)}")
assert set(declared_money_after) == {"subtotal", "tax", "total"}

branches = [b["type"] for b in DecimalProbe.model_json_schema()["properties"]["total"]["anyOf"]]
print("Decimal field branches:", ", ".join(branches))

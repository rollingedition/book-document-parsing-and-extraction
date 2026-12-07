"""Fields the reply fills where the truth says the document has no value, counted apart for required and optional fields,
on the free 4B route and on the constrained 4B route. The point rests on the two counts of invented values: a required
field must hold a value, so the model fills it, while an optional field can stay null. Only the replies that parse as
JSON have fields to count, so the cut-off replies are left out of both routes."""
from lib import cases, receipts, recorded  # first: lib fixes the threads and seeds

import json

docs = {d["id"]: d for d in cases.load_receipts("dev") + cases.load_invoices("dev")}

for route in ("text-4b-free", "text-4b-constrained"):
    path = recorded.RECORDED / route / "replies.jsonl"  # every row the recording holds, not a chosen subset
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    print(f"{route} replies recorded: {len(rows)}")
    read = []
    for row in rows:
        try:
            read.append((docs[row["doc_id"]], json.loads(row["reply"])))
        except json.JSONDecodeError:  # a cut-off or otherwise broken reply: no fields to count
            pass
    print(f"{route} replies read as JSON: {len(read)}")

    absent = {"required": 0, "optional": 0}  # (document, field) pairs where the truth has no value
    invented = {"required": [], "optional": []}  # the same pairs where the reply fills the field anyway
    for doc, reply in read:
        model = receipts.Receipt if doc["id"].startswith("rcp-") else receipts.Invoice
        truth = cases.truth_fields(doc)
        required = set(receipts.required_fields(model))
        for field in model.model_fields:
            if field == "line_items" or truth[field] is not None:  # line items are scored elsewhere
                continue
            kind = "required" if field in required else "optional"
            absent[kind] += 1
            if reply.get(field) is not None:
                invented[kind].append(f"{doc['id']}.{field}")

    for kind in ("required", "optional"):
        print(f"{route}, {kind} fields the truth says absent: {absent[kind]}")
        print(f"{route}, {kind} fields the reply fills anyway: {len(invented[kind])}")
        print(f"{route}, {kind} fields filled, IDs: {', '.join(sorted(invented[kind])) or 'none'}")

"""One recorded reply that failed: the invoice inv-dev-0003's reply, replayed against its truth. The reply ran out of
tokens before its JSON closed, so it is invalid and counts wrong on every field. The point rests on the finish reason
and on the open array at the end of the reply: the reply was cut off by the token limit, not by a wrong value."""
from lib import cases, metrics, recorded, receipts  # first: the threads and seeds are fixed by lib before any reader

doc = [d for d in cases.load_invoices("dev") if d["id"] == "inv-dev-0003"][0]  # born-digital, one of the 5 cut off
route = metrics.chapter1_route(doc)                 # pypdf's text layer for a born-digital invoice
text = metrics.chapter1_input(doc)                  # the input the model was given, computed live
row = recorded.lookup(metrics.RECORDING, doc["id"], route, text)   # the recorded reply, input hash checked
assert row is not None, "the recording has no reply for this invoice"

truth = cases.truth_fields(doc)
valid, right = metrics.chapter1_score(row["reply"], receipts.Invoice, truth)
print("document:", doc["id"])
print("truth line items:", len(truth["line_items"]))
print("token limit:", recorded.manifest(metrics.RECORDING)["max_tokens"])
print("finish_reason:", row["finish_reason"])
print("reply tokens:", row["completion_tokens"])
print("reply ends with:", repr(row["reply"][-60:]))     # the last 60 characters: an array still open
print("valid:", "yes" if valid else "no")
print("fields right:", sum(right.values()), "of", len(right))
print("input hash mismatches:", recorded.mismatch_count(metrics.RECORDING))

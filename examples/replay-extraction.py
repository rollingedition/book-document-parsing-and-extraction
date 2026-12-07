"""One recorded reply from the 4B model, replayed against its receipt: the reply is parsed into the Receipt model and
scored on the five chapter 1 fields. The point rests on the validity line: an invalid reply counts as wrong on every
field, so a reply the schema refuses is not a partly right one."""
from lib import cases, metrics, recorded, receipts  # first: the threads and seeds are fixed by lib

doc = cases.load_receipts("dev")[0]                 # the first dev receipt, the same one ocr-one-receipt reads
route = metrics.chapter1_route(doc)                 # RapidOCR for a receipt
text = metrics.chapter1_input(doc)                  # the input the model was given, computed live
row = recorded.lookup(metrics.RECORDING, doc["id"], route, text)   # the recorded reply, input hash checked
assert row is not None, "the recording has no reply for this receipt"

valid, right = metrics.chapter1_score(row["reply"], receipts.Receipt, cases.truth_fields(doc))
print("document:", doc["id"])
print("reply tokens:", row["completion_tokens"])
print("valid:", "yes" if valid else "no")           # the prose quotes this line, so it is printed as yes or no
print("fields right:", sum(right.values()), "of", len(right))
for field, ok in right.items():                     # in chapter 1's order: each field on its own line
    print(f"{field} right:", "yes" if ok else "no")
print("input hash mismatches:", recorded.mismatch_count(metrics.RECORDING))

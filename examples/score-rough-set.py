"""The rough pipeline's replies for all 30 chapter 1 documents, scored on the five fields, and the invalid replies broken
down by class and by cause. The point rests on the invalid replies: each one counts as wrong on every field, and most
of them broke a rule on a field this chapter does not score. Only document IDs and counts are printed."""
import statistics
from collections import Counter

from lib import metrics, receipts, recorded  # first: the threads and seeds are fixed by lib

SCORED = set(receipts.CHAPTER_1_FIELDS)
results = metrics.chapter1_results()               # (doc, valid, right, row) for each of the 30 documents, in order
n = len(results)

group_of = metrics.group_of

print("documents scored:", n)
print("receipts:", sum(group_of(doc) == "receipts" for doc, *_ in results))
print("invoices:", sum(group_of(doc) == "invoices" for doc, *_ in results))
print("invalid replies:", sum(not valid for _, valid, *_ in results), "of", n)
for field in receipts.CHAPTER_1_FIELDS:             # each field on its own line, with its denominator beside it
    print(f"{field}: {sum(right[field] for _, _, right, _ in results)}/{n}")

invalid = [(doc, row, metrics.schema_errors(doc, row)) for doc, valid, _, row in results if not valid]
groups = ("receipts", "invoices")
for group in groups:
    print(f"invalid {group}: {sum(group_of(d) == group for d, _, _ in invalid)} of "
          f"{sum(group_of(d) == group for d, *_ in results)}")

# Replies cut off at the token limit, and which invoices they were
cut = [doc["id"] for doc, row, _ in invalid if row["finish_reason"] == "length"]
print("replies cut off at the token limit:", len(cut), "of", n)
print("invoice replies cut off at the token limit:", sum(i.startswith("inv-") for i in cut), "of",
      sum(group_of(d) == "invoices" for d, *_ in results))
print("cut off, IDs:", ", ".join(cut))

# Invalid replies that ran to the end but broke no scored field: every schema error is on a field this chapter does not score
complete = [(doc, errs) for doc, row, errs in invalid if row["finish_reason"] != "length"]
unscored = [doc for doc, errs in complete if errs and all(e["loc"] and e["loc"][0] not in SCORED for e in errs)]
print("complete invalid replies:", len(complete), "of", len(invalid))
print("complete invalid replies that broke only an unscored field:", len(unscored), "of", len(complete))

# Causes of the invalid replies, by class: one line per cause and class
causes = Counter((metrics.invalid_cause(row, errs), group_of(doc)) for doc, row, errs in invalid)
for cause in sorted({c for c, _ in causes}):
    for group in groups:
        print(f"{cause}, {group}: {causes.get((cause, group), 0)}")

# Median completion tokens per reply, by class, each with its n
for group in groups:
    toks = [row["completion_tokens"] for doc, _, _, row in results if group_of(doc) == group]
    print(f"median completion tokens, {group}: {statistics.median(toks):g} (n {len(toks)})")

# The invoices in the 30, by class
mix = Counter(doc["class"] for doc, *_ in results if group_of(doc) == "invoices")
for cls in sorted(mix):
    print(f"invoices, {cls}: {mix[cls]}")
print("input hash mismatches:", recorded.mismatch_count(metrics.RECORDING))

"""Scores every field of the 100 recorded replies against the truth, counting missing, wrong and extra apart, then gives
document accuracy and the all-fields-right rate with 95% bootstrap intervals over documents. It also prints where the
wrong fields sit, the extra subtotals beside the truth's total, and chapter 1's 30 documents with the same interval.
The point rests on the document accuracy line and its interval; the field lines show where the wrong answers sit."""
from lib import metrics, stats  # first: lib fixes the threads and seeds


def report(name, values):
    """A mean and its 95% percentile bootstrap interval over documents, printed on three labelled lines."""
    mean, low, high = stats.bootstrap_interval(values)  # 2,000 resamples, lib.SEED
    print(f"{name}: {mean:.3f}")
    print(f"{name}, 95% interval low: {low:.3f}")
    print(f"{name}, 95% interval high: {high:.3f}")


results = metrics.recorded_results()
print("documents scored:", len(results))
print("receipts:", sum(doc["id"].startswith("rcp-") for doc, *_ in results))
print("invoices:", sum(doc["id"].startswith("inv-") for doc, *_ in results))
print("invalid replies:", sum(not valid for _, valid, *_ in results))

statuses = [st for _, _, st, _ in results for st in st.values()]
print("scored fields:", len(statuses))
for kind in ("right", "wrong", "missing", "extra"):
    print(f"{kind} fields:", statuses.count(kind))

# An invalid reply is wrong on every field, so its wrong fields are counted apart from the valid replies' wrong values
wrong_on = lambda valid: sum(list(st.values()).count("wrong") for _, v, st, _ in results if v == valid)
print("wrong fields on invalid replies:", wrong_on(False))
print("wrong fields on valid replies:", wrong_on(True))

for doc, reply, total in metrics.extra_subtotals(results):  # the reply's subtotal, beside the truth's total
    print(f"extra subtotal: {doc['id']} reply {reply!r}, truth total {total!r}")

for field in sorted({f for _, _, st, _ in results for f in st}):  # one line per field, over the documents that have it
    field_statuses = [st[field] for _, _, st, _ in results if field in st]
    counts = {k: field_statuses.count(k) for k in ("right", "missing", "wrong", "extra")}
    print(f"{field}: right {counts['right']} of {len(field_statuses)} "
          f"(missing {counts['missing']}, wrong {counts['wrong']}, extra {counts['extra']})")

doc_acc = [sum(s == "right" for s in st.values()) / len(st) for _, _, st, _ in results]  # share of right fields per document
all_right = [float(all(s == "right" for s in st.values())) for _, _, st, _ in results]
report("document accuracy", doc_acc)
report("all-fields-right rate", all_right)
report("receipts, document accuracy", [a for (doc, *_), a in zip(results, doc_acc) if doc["id"].startswith("rcp-")])

c1_acc = metrics.chapter1_accuracies()  # chapter 1's 30 documents, on its five fields
print("chapter 1 documents:", len(c1_acc))
report("chapter 1 document accuracy", c1_acc)

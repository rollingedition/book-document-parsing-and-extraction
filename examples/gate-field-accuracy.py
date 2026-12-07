"""A CI gate on dev only: the 0.6B model's recorded constrained replies stand in for a degraded release, and the gate compares
their field accuracy with the current 4B constrained replies, one document at a time. The gate blocks when the paired 95%
interval of the difference lies wholly below zero. The verdict line is the point; the per-field lines show where the drop is."""
from lib import metrics, stats  # lib first: threads and seeds are fixed before any library loads

CURRENT, RELEASE = "text-4b-constrained", "text-06b-constrained"  # the current model's replies; the degraded release's

current = metrics.recorded_results(CURRENT)  # (doc, valid, status, row) for each dev document the recording holds
release = metrics.recorded_results(RELEASE)
assert [d["id"] for d, *_ in current] == [d["id"] for d, *_ in release], "the recordings hold different documents"
assert all(d["split"] == "dev" for d, *_ in current), "the gate reads held-out documents"  # dev only, never held-out

print("dev documents:", len(current))
print("receipts:", sum(d["id"].startswith("rcp-") for d, *_ in current))
print("invoices:", sum(d["id"].startswith("inv-") for d, *_ in current))
print("valid replies, current:", sum(valid for _, valid, _, _ in current))
print("valid replies, release:", sum(valid for _, valid, _, _ in release))


def document_accuracy(status):
    """The share of one document's fields that are right. An invalid reply is wrong on every field, as score_fields
    scores it, so it counts as 0."""
    return sum(s == "right" for s in status.values()) / len(status)


current_acc = [document_accuracy(status) for _, _, status, _ in current]
release_acc = [document_accuracy(status) for _, _, status, _ in release]
print("field accuracy, current (mean over documents):", round(sum(current_acc) / len(current_acc), 3))
print("field accuracy, release (mean over documents):", round(sum(release_acc) / len(release_acc), 3))

# One difference per document, release minus current: the paired comparison the gate's interval is taken over.
diffs = [r - c for c, r in zip(current_acc, release_acc)]
mean, low, high = stats.bootstrap_interval(diffs)  # 2,000 resamples of the documents, 95% percentile interval
print("paired difference, release minus current:", round(mean, 3))
print("95% interval low:", round(low, 3))
print("95% interval high:", round(high, 3))

# Descriptive only: a per-field count is not an interval, so no field is named as the winner here.
for field in ("line_items", "total"):
    right_current = sum(status[field] == "right" for _, _, status, _ in current)
    right_release = sum(status[field] == "right" for _, _, status, _ in release)
    print(f"{field} right, current:", right_current)
    print(f"{field} right, release:", right_release)

verdict = "blocked" if high < 0 else "passes"  # the gate blocks an established drop, not a difference the interval leaves open
print("gate verdict:", verdict)
assert verdict == "blocked", "the gate passed the degraded release"

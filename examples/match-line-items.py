"""Matches each valid receipt reply's line items to the truth's one to one, and scores them as line-item F1. The point
rests on the receipts whose line-item F1 is below 1: their reply and truth line counts, matched pairs and F1 are printed
under the receipt's ID, and the rest agree exactly."""
from lib import metrics  # first: lib fixes the threads and seeds

rows = [(doc, row) for doc, valid, _, row in metrics.recorded_results() if doc["id"].startswith("rcp-") and valid]
print("valid receipt replies:", len(rows))
exact = 0
below = 0
for doc, row in rows:
    f1, reply_lines, truth_lines, matched = metrics.line_items_for(doc, row["reply"])
    exact += f1 == 1.0
    if f1 < 1.0:  # the receipts that a line-item rule can get wrong are the ones printed, under their IDs
        below += 1
        print(f"{doc['id']} reply line items: {reply_lines}")
        print(f"{doc['id']} truth line items: {truth_lines}")
        print(f"{doc['id']} matched pairs: {matched}")
        print(f"{doc['id']} line-item F1: {f1:.3f}")
print("valid receipt replies with line-item F1 below 1:", below)
print("valid receipt replies with line-item F1 of 1:", exact)

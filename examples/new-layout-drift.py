"""Chapter 8's checks on the drift invoices, a layout no dev or held-out invoice uses, and on the born-digital dev invoices,
on the same pypdf route. Each set prints its counts, the failed-check rate, the fields that are not right on its valid
replies, and its field accuracy against the truth. The two sets are different documents, so their rates are compared as
counts, not as a paired or unpaired interval."""
import lib  # first: threads and seeds are fixed before any library loads
from collections import Counter

from lib import stats, upkeep

DEV_RECORDING, DRIFT_RECORDING = "text-4b-constrained", "text-4b-constrained-drift"  # the 4B model under the grammar
dev, drift = upkeep.load_sets()  # the born-digital dev set, and the drift set


# Prints one set's counts, rates, wrong fields and accuracy. A field accuracy of an invalid reply is 0, as score_fields
# scores it.
def report(label, results):
    valid = [r for r in results if r[1]]
    flagged = [r for r in valid if r[2]]
    wrong = Counter(field for r in valid for field, s in r[4].items() if s != "right")
    print(f"{label} invoices:", len(results))
    print(f"{label} valid replies:", len(valid))
    print(f"{label} invalid replies:", len(results) - len(valid))
    print(f"{label} invoices with at least one failed check:", len(flagged))
    print(f"{label} failed-check rate, over valid replies:", round(len(flagged) / len(valid), 3))
    print(f"{label} valid replies with a failed sum rule:", sum(any(f.startswith("sum") for f in r[2]) for r in valid))
    print(f"{label} valid replies with an amount not on the page:",
          sum(any(f.startswith("not") for f in r[2]) for r in valid))
    pairs = ", ".join(f"{field} {n}" for field, n in sorted(wrong.items())) or "none"
    print(f"{label} wrong fields on valid replies: {pairs}")
    mean, low, high = stats.bootstrap_interval([r[3] for r in results])  # one value per document, interval over documents
    print(f"{label} field accuracy (mean over documents):", round(mean, 3))
    print(f"{label} field accuracy, 95% interval low:", round(low, 3))
    print(f"{label} field accuracy, 95% interval high:", round(high, 3))


report("dev, born-digital", upkeep.read_set(DEV_RECORDING, dev))
report("drift", upkeep.read_set(DRIFT_RECORDING, drift))

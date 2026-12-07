"""Attributes the receipt fields that the 4B model gets wrong on OCR text, in two levels. Level 1 sorts each receipt by
whether its reply is valid on the OCR text and on the true words, and gives the paired difference in valid replies.
Level 2 takes the receipts valid both ways and attributes each wrong field: a reading error is wrong on the OCR text and
right on the true words, and a model error stays wrong on the true words. The point rests on the level 1 counts and its
interval, and on the level 2 counts and its interval."""
from lib import metrics, stats  # first: lib fixes the threads and seeds

OCR, TRUE = metrics.RECORDING, "text-4b-perfect"  # the same model and prompt; only the input text differs

# Each recording's receipts, keyed by document ID. The true-words recording holds the 40 dev receipts only.
ocr = {doc["id"]: (valid, status) for doc, valid, status, _ in metrics.recorded_results(OCR)}
true = {doc["id"]: (valid, status) for doc, valid, status, _ in metrics.recorded_results(TRUE)}
ids = sorted(true)
assert all(i in ocr for i in ids), "every receipt with a true-words reply has an OCR reply"


def accuracy(status):
    return sum(s == "right" for s in status.values()) / len(status)


# Level 1: each receipt by validity on the two inputs. A receipt in the last group is invalid both ways.
both_valid = [i for i in ids if ocr[i][0] and true[i][0]]
ocr_only = [i for i in ids if not ocr[i][0] and true[i][0]]  # the misread broke the reply
true_only = [i for i in ids if ocr[i][0] and not true[i][0]]
both_invalid = [i for i in ids if not ocr[i][0] and not true[i][0]]
print("receipts paired:", len(ids))
print("valid both ways:", len(both_valid))
print("invalid on OCR only:", len(ocr_only))
print("invalid on the true words only:", len(true_only))
print("invalid both ways:", len(both_invalid))
print("invalid replies, OCR:", len(ids) - sum(ocr[i][0] for i in ids))
print("invalid replies, true words:", len(ids) - sum(true[i][0] for i in ids))
# Where the wrong receipt fields with OCR come from: an invalid reply is wrong on every field, so it fills its row
# of the count, and the rest are wrong on a reply that parses.
print("receipt fields wrong with OCR, all receipts:", sum(s != "right" for i in ids for s in ocr[i][1].values()))
print("receipt fields wrong with OCR, on invalid replies:", sum(len(ocr[i][1]) for i in ids if not ocr[i][0]))

# The paired difference in valid replies, per receipt: 1 when the true-words reply is valid and the OCR reply is not, and
# so on. Each receipt counts once in the interval, which is the bootstrap over receipts.
valid_diff = [float(true[i][0]) - float(ocr[i][0]) for i in ids]
mean, low, high = stats.bootstrap_interval(valid_diff)  # 95% percentile bootstrap, 2,000 resamples, lib.SEED
print(f"valid replies, paired difference (true words minus OCR): {mean:.3f}")
print(f"valid replies, paired difference, 95% interval low: {low:.3f}")
print(f"valid replies, paired difference, 95% interval high: {high:.3f}")

# Level 2: each wrong field on the receipts valid both ways, attributed to reading or to the model
counts, by_field = metrics.attribute_errors([(ocr[i][1], true[i][1]) for i in both_valid])
print("fields scored, valid both ways:", counts["scored"])
print("fields wrong with OCR, valid both ways:", counts["wrong_with_ocr"])
print("reading error (wrong on OCR, right on the true words):", counts["reading"])
print("model error (wrong on both):", counts["model"])
print("wrong only on the true words (right on OCR):", counts["right_only_with_true"])
for field in sorted(by_field):  # the receipt fields, in alphabetical order
    wrong, reading, model = by_field[field]
    print(f"{field}: wrong with OCR {wrong}, reading {reading}, model {model}")

# The paired difference in field accuracy over the same receipts: the share of right fields per receipt, true words minus
# OCR, with its own interval over these receipts.
acc_diff = [accuracy(true[i][1]) - accuracy(ocr[i][1]) for i in both_valid]
mean, low, high = stats.bootstrap_interval(acc_diff)
print(f"field accuracy, valid both ways, paired difference (true words minus OCR): {mean:.3f}")
print(f"field accuracy, valid both ways, paired difference, 95% interval low: {low:.3f}")
print(f"field accuracy, valid both ways, paired difference, 95% interval high: {high:.3f}")

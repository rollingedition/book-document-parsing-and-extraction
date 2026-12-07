"""Two confidences for each scalar field of the 45 recorded replies that have token logprobs: the probability of the field's
value tokens, and for receipts the OCR score of the box its amount was found in (0 when not on the page). Each signal ranks right
fields above wrong ones by an area under the ROC curve. The point rests on the two areas over the receipts' amounts, their
paired difference and its 95% bootstrap interval over receipts. The logprobs are the model's probabilities before the grammar's
mask, so they are rankings, not calibrated chances."""
from lib import checks, review  # first: lib fixes the threads and seeds before RapidOCR loads

rows, base, docs = review.logprob_replies()
print("documents with logprobs:", len(rows))
print("receipts:", sum(i.startswith("rcp-") for i in rows))
print("born-digital invoices:", sum(i.startswith("inv-") for i in rows))
print("replies identical to text-4b-constrained:", sum(base[i]["reply"] == rows[i]["reply"] for i in rows))
print("generated tokens, summed over the replies:", sum(r["completion_tokens"] for r in rows.values()))
print("logprob entries, summed over the replies:", sum(len(r["logprobs"]) for r in rows.values()))

# The first token of one receipt: the grammar's choice, and the model's top choice, before the mask.
chosen, top, forced = review.first_tokens(rows)
print("first token, rcp-dev-0000, chosen:", f"{chosen:.3f}")
print("first token, rcp-dev-0000, top choice:", f"{top:.3f}")
# The second token is one the grammar forces. Its logprob is taken before the mask, so it is far below zero, not zero.
print("forced token, rcp-dev-0000, text:", repr(forced["token"]))
print("forced token, rcp-dev-0000, logprob:", f"{forced['logprob']:.2f}")
print("forced token, rcp-dev-0000, model's top choice:", repr(forced["top_logprobs"][0]["token"]))

c, split = review.calibration(rows, docs)  # the scalar fields, and the same fields by status
print("generated tokens missing from the stream:", sum(r["completion_tokens"] - len(r["logprobs"]) for r in rows.values()))
print("replies whose tokens fit their text:", c["fitted"])  # every reply, valid or not: a mismatch raises above
print("valid replies:", c["valid"])
print("invalid replies, counted apart:", c["invalid"])
print("scalar fields scored on valid replies:", len(c["single"]))
print("wrong scalar fields:", sum(w for _, w in c["single"]))
for kind in ("wrong", "missing", "extra"):
    print(f"wrong scalar fields, {kind}:", split[kind])
print("extra scalar fields that are subtotals:", split["extra subtotals"])
print("valid invoice replies with logprobs:", split["valid invoice replies"])
print("value tokens:", c["tokens"])
print("value tokens the model did not rank first before the grammar:", c["not_top"])

print(f"area under the ROC curve, value probability, all scalar fields: {review.scalar_auc(c):.3f}")
print("wrong fields with value probability below 0.50:", sum(1 for p, w in c["single"] if w and p < 0.5))
print("right fields with value probability below 0.50:", sum(1 for p, w in c["single"] if not w and p < 0.5))

a_all, b_all, w_all = review.receipt_signals(c["paired"])  # receipts only: the same amounts scored two ways
print("receipt amounts paired, both signals:", len(a_all))
print("receipt amounts paired, wrong:", sum(w_all))
print("receipt amounts paired, wrong, in boxes scored 0.99 or more:", sum(1 for s, w in zip(b_all, w_all) if w and s >= 0.99))
print(f"area under the ROC curve, value probability, receipt amounts: {checks.auc(a_all, w_all):.3f}")
print(f"area under the ROC curve, OCR score, receipt amounts: {checks.auc(b_all, w_all):.3f}")
gap, low, high = checks.paired_auc_gap(c["paired"])  # 95% percentile bootstrap over receipts, 2,000 resamples, lib.SEED
for label, value in (("value probability minus OCR score", gap), ("95% interval low", low), ("95% interval high", high)):
    print(f"area difference, {label}: {value:.3f}")
assert low > 0 or high < 0, "the interval includes zero"  # the established-difference rule: the interval must exclude zero

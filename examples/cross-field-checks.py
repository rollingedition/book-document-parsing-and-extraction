"""Two sum rules on the dev documents: first on the truth, where a flag on a correct document is a false flag, then on the
recorded replies. The printed counts rest on the false flags, the injected errors caught, and the replies flagged. A flag
is a reason to look at a document, not proof that a value is wrong."""
from lib import checks, metrics, review  # first: lib fixes the threads and seeds before numpy loads

docs, readable, unreadable = review.dev_truth()
print("dev documents:", len(docs))
print("truth documents left out, unreadable amounts:", len(unreadable))
receipts = [values for doc, values, _ in readable if doc["id"].startswith("rcp-")]
print("receipts, correct documents readable:", len(receipts))
print("receipts, correct documents with no subtotal in the truth:", sum(v["subtotal"] is None for v in receipts))

for kind, prefix in (("receipts", "rcp-"), ("invoices", "inv-")):
    rules, flags, rate, low, high = review.flag_rates(readable, prefix)  # 95% percentile bootstrap over documents
    print(f"{kind}, correct documents with a rule that can run: {len(rules)}")
    print(f"{kind}, correct documents flagged by a rule: {sum(flags)}")
    print(f"{kind}, false-flag rate on correct documents: {rate:.3f}")
    print(f"{kind}, false-flag rate, 95% interval low: {low:.3f}")
    print(f"{kind}, false-flag rate, 95% interval high: {high:.3f}")
    if not any(flags):  # zero flags give the bootstrap interval 0 to 0, which bounds nothing: the rule of three does
        print(f"{kind}, rule of three, 95% upper bound on the rate: {3 / len(rules):.3f}")
    print(f"{kind}, correct documents failing the lines rule: {sum(r['lines'] is False for r in rules)}")
    print(f"{kind}, correct documents failing the total rule: {sum(r['total'] is False for r in rules)}")

planted = checks.planted_outcomes(readable)  # the generator's labelled total mismatches, and one injected error per field
print("planted total mismatches, caught by the total rule:", f"{planted['labelled caught']} of {planted['labelled']}")
print("planted total mismatches, flagged by any rule:", f"{planted['labelled flagged']} of {planted['labelled']}")
for name in sorted(planted["planted"]):
    print(f"injected error in {name}, caught: {planted['caught'][name]} of {planted['planted'][name]}")
read, unread = review.split_planted(planted)  # the fields a sum rule reads, and the fields none reads
print("injected errors in fields a rule reads, caught:",
      f"{sum(planted['caught'][n] for n in read)} of {sum(planted['planted'][n] for n in read)}")
print("injected errors in fields a rule reads, missed on a document with no subtotal:", planted["missed without subtotal"])
print("injected errors in fields no rule reads, caught:",
      f"{sum(planted['caught'][n] for n in unread)} of {sum(planted['planted'][n] for n in unread)}")
print("fields no rule reads:", ", ".join(sorted(unread)))

results = metrics.recorded_results("text-4b-constrained")  # 100 dev documents, each with its recorded reply
valid, counts = checks.reply_outcomes(results)  # counted apart here; chapter 1 scores an invalid reply wrong on every field
print("recorded replies, valid:", valid, "of", len(results))
for outcome in ("flagged, with a wrong field", "flagged, right, on a planted page error",
                "flagged, right, no page error (false flags)", "not flagged, with a wrong field (missed)",
                "not flagged, all fields right"):
    print(f"valid replies {outcome}: {counts[outcome]}")
missed = checks.missed_by_reach(results)  # the missed replies, split by whether a sum rule reads a wrong field
for reach in ("missed, with a wrong field that a rule reads", "missed, wrong only in fields no rule reads"):
    print(f"valid replies {reach}: {missed[reach]}")

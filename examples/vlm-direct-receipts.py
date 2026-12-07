"""The vision model's recorded replies on the 40 dev receipts, each checked against the receipt schema: valid, cut off at
the token limit, not valid JSON, or broken on a rule for one field. The point rests on the valid count and the failure
counts in chapter 3's three kinds, and on the pydantic message printed for each reply that breaks a rule."""
from collections import Counter

from lib import cases, metrics, recorded  # first: lib fixes the threads and seeds before any model library loads

docs = {d["id"]: d for d in cases.load_receipts("dev")}
replies = recorded.replies("vlm-2b")  # one reply per receipt, read as recorded: no model runs here
print("vision replies:", len(replies))
print("dev receipts answered:", sum(d in docs for d in replies))

valid, causes, fields, multi = 0, Counter(), Counter(), 0
for doc_id in sorted(replies):
    row = replies[doc_id]
    errs = metrics.schema_errors(docs[doc_id], row)  # pydantic's errors for the reply; empty when it is valid
    if not errs:
        valid += 1
        continue
    causes[metrics.invalid_cause(row, errs)] += 1
    if errs[0]["loc"]:  # a rule broken on a field, named by the first field pydantic reports
        fields[errs[0]["loc"][0]] += 1
        if len({e["loc"][0] for e in errs}) > 1:
            multi += 1
        print(f"broken, {doc_id}, {errs[0]['loc'][0]}: {errs[0]['msg']}")

print("valid replies:", valid)
print("replies that stopped:", sum(r["finish_reason"] == "stop" for r in replies.values()))
print("failed by cut-off:", causes["cut off at the token limit"])
print("failed as not valid JSON:", causes["not valid JSON"])
print("failed on a rule:", sum(n for cause, n in causes.items() if cause.startswith("rule broken")))
print("failed on a rule, on more than one field:", multi)
for field, n in sorted(fields.items()):
    print(f"rule broken on {field}, receipts: {n}")
assert valid + sum(causes.values()) == len(replies)  # every reply is either valid or counted in one failure kind

"""Instructor's retry loop on the recorded HTTP exchanges: the attempts each receipt takes, the finish reason and error of
each attempt, and the forced-truncation retry, where the first reply is cut off at 24 tokens and Instructor asks again
with the validation message. Every final result is scored against the truth with chapter 2's field scores."""
from lib import SEED, decoding  # first: lib fixes the threads and seeds

LIMIT = 160  # characters of Instructor's retry message the chapter quotes
docs = decoding.dev_docs()
rows = decoding.instructor_rows()
for row in rows:
    exchanges = row["exchanges"]
    print(f"{row['doc_id']} {row['route']}: attempts {row['attempts']}, requests {len(exchanges)}")
    for number, exchange in enumerate(exchanges, 1):
        finish = decoding.choice(exchange)["finish_reason"]
        print(f"  attempt {number}: finish {finish}, {decoding.outcome(row, number)}")

# the forced retry: its first request is capped at 24 tokens, so the reply stops inside its arguments
forced = decoding.forced_row(rows)
first = forced["exchanges"][0]
message = " ".join(decoding.retry_message(forced["exchanges"][1]).split())  # the retry message on one line
print("forced first reply, finish reason:", decoding.choice(first)["finish_reason"])
print("forced first reply, completion tokens:", first["response"]["usage"]["completion_tokens"])
print("forced first reply, arguments characters:", len(decoding.arguments(first)))
print("forced retry message limit, characters:", LIMIT)
print("forced retry message:", message[:LIMIT])
print("forced second attempt validated:", "yes" if forced["error"] is None else "no")

ids = sorted({row["doc_id"] for row in rows})
print("requests across the 5 rows:", sum(len(row["exchanges"]) for row in rows))
print("attempts across the 5 rows:", sum(row["attempts"] for row in rows))
print("distinct receipts:", len(ids))
print("receipts that needed a retry:", sum(row["attempts"] > 1 for row in decoding.main_rows(rows)))

# the grammar route on the same receipts: one reply per receipt, recorded with the library, on the same OCR text
same, valid = decoding.grammar_route(docs, rows, ids)
print("same OCR text on the grammar route:", "yes" if same else "no")
print("grammar route, valid replies on the same receipts:", valid)
print("grammar route, requests on the same receipts:", len(ids))

# final results scored against the truth, field by field, with chapter 2's metrics
final = [decoding.score_final(docs, row) for row in rows]
for row, (ok, right, total) in zip(rows, final):
    print(f"final result, {row['doc_id']} {row['route']}: valid {ok}, right fields {right} of {total}")
print("final results valid:", sum(ok for ok, _, _ in final))
print("final results:", len(rows))
print("final fields right:", sum(right for _, right, _ in final))
print("final fields:", sum(total for _, _, total in final))
print(f"scoring seed: {SEED}")

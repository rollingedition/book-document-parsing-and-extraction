"""Chapter 11's answers from the page: the vision model on the retrieved page image against the 4B model on that page's
Markdown, on the 20 value-bearing queries (the first 20 by query ID whose reference answer has a digit).

Match rule: an answer matches when every number in the query's reference answer appears in the answer. A number is a
run of digits with an optional decimal part; grouping commas are dropped, so 1,200 and 1200 are the same number.
Percent signs, units and words are ignored. Chapter 2's money normaliser reads currency amounts, and none of these 20
references holds one, so this example reads plain numbers. The rule was written before the replies were scored and is
not tuned on them.
"""
from lib import imagesearch, stats  # first: lib fixes the threads and seeds before numpy loads

ROUTES = imagesearch.ROUTES
queries, judged, by_key, chosen = imagesearch.answer_rows()
print("value-bearing queries:", len(chosen))
print(f"retrieved pages judged relevant (of {len(chosen)}): {imagesearch.relevant_pages(judged, by_key, chosen)}")


def matches(reply, reference):
    """True when every number in the reference appears in the reply."""
    return imagesearch.numbers(reference) <= imagesearch.numbers(reply)


# Score every answer against its query's reference answer.
hits = {route: {qid: matches(by_key[(qid, route)]["reply"], queries[qid]["answer"]) for qid in chosen} for route in ROUTES}
for route in ROUTES:
    print(f"{route}, answers whose value matches (of {len(hits[route])}): {sum(hits[route].values())}")

# Diagnostics only: these counts show why so few answers match. They don't change the match rule above.
for route in ROUTES:
    with_number, says_absent, matched, matched_relevant = imagesearch.diagnostics(
        by_key, judged, chosen, route, hits[route])
    print(f"{route}, answers containing any number (of {len(chosen)}): {with_number}")
    print(f"{route}, answers saying the page does not hold the answer (of {len(chosen)}): {says_absent}")
    print(f"{route}, matches on pages judged relevant (of {matched}): {matched_relevant}")

# Paired difference per query, page image minus Markdown, with a 95 percent bootstrap interval over queries.
diffs = [float(hits[ROUTES[0]][qid]) - float(hits[ROUTES[1]][qid]) for qid in chosen]
mean, low, high = stats.bootstrap_interval(diffs)
print(f"paired difference, page image minus Markdown: {mean:+.3f}")
print(f"paired difference, 95% interval low: {low:+.3f}")
print(f"paired difference, 95% interval high: {high:+.3f}")
print("difference established:", "yes" if low > 0 or high < 0 else "no, the interval includes zero")

# One query where the two routes differ: the first by query ID whose match flags differ.
differ = [qid for qid in chosen if hits[ROUTES[0]][qid] != hits[ROUTES[1]][qid]]
if differ:
    qid = differ[0]
    print(f"query where the routes differ: {qid}")
    print("question:", queries[qid]["text"][:120])
    print("reference:", queries[qid]["answer"][:120])
    for route in ROUTES:
        print(f"{route}, matches={hits[route][qid]}: {by_key[(qid, route)]['reply'][:120]}")
else:
    print("no query where the two routes' match flags differ")

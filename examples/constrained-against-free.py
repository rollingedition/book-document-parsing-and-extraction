"""Constrained decoding against free decoding on the dev documents that both 4B recordings hold, with the same model,
prompts and OCR text. The point rests on the paired difference in the share of valid replies, with its 95% percentile
bootstrap interval over documents, and on the six documents where the two routes differ, printed one by one with the
first error each route makes. The cut-off constrained replies stop inside line_items and never reach the money fields."""
from lib import SEED, decoding, recorded, stats  # first: lib fixes the threads and seeds

docs = decoding.dev_docs()
free = recorded.replies("text-4b-free")
constrained = recorded.replies("text-4b-constrained")
shared, fv, cv = decoding.paired(docs, free, constrained)  # all 100 dev documents, which both recordings hold
pairs = list(zip(fv, cv))
diffs = [c - f for f, c in pairs]  # one difference per document, constrained minus free
mean, low, high = stats.bootstrap_interval(diffs)  # 95% percentile interval, 2,000 resamples of the documents
for label, value in [
    ("replies in the free recording:", len(free)),
    ("replies in the constrained recording:", len(constrained)),
    ("documents both recordings hold:", len(shared)),
    ("valid replies, free, on those documents:", sum(fv)),
    ("valid replies, constrained, on those documents:", sum(cv)),
    ("documents where both routes are valid:", sum(f and c for f, c in pairs)),
    ("documents where both routes are invalid:", sum(not f and not c for f, c in pairs)),
    ("bootstrap seed:", SEED),
    ("paired difference in the valid share, constrained minus free:", f"{mean:.3f}"),
    ("95% interval low:", f"{low:.3f}"),
    ("95% interval high:", f"{high:.3f}"),
    ("established difference:", "yes" if low > 0 or high < 0 else "no"),  # the interval must exclude zero
]:
    print(label, value)

# the six documents where the routes differ, and the first error each route makes on them
discordant = decoding.discordant(docs, free, constrained, shared, pairs)
print("discordant documents:", len(discordant))
print("discordant documents valid only under the grammar:", sum(c for f, c in pairs if f != c))
print("discordant documents valid only free:", sum(f for f, c in pairs if f != c))
for d, free_text, constrained_text in discordant:
    print(f"discordant, {d}, free: {free_text}; constrained: {constrained_text}")
print("free replies with a type error, string_type:", decoding.string_type_count(docs, free, shared))
print("constrained replies with a type error, string_type:", decoding.string_type_count(docs, constrained, shared))

# the first 4B receipt whose free reply breaks a rule on discount, with the grammar route's reply for it
found = decoding.first_discount(docs, free, constrained)  # None when no receipt has that error
if found:
    print(f"same document, text-4b-constrained, {found[0]}, reply line: {found[1]}")
    print(f"same document, text-4b-constrained, {found[0]}, pydantic: {found[2]}")

# the grammar route's counts, then the 0.6B pairing, in the order the chapter quotes them
for label, value in decoding.grammar_rows(docs, free, constrained, shared) + decoding.small_rows(docs):
    print(label, value)

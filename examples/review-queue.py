"""A review queue over the 45 recorded replies that have token logprobs, on the dev documents only. A scalar field goes to a
person when its surprisal (the negative log of its confidence, in nats) is above a cut, or when a sum rule it sits in fails.
The confidence is the lower of the value's probability and its OCR part. An invalid reply goes to a person whole. The cut
is chosen on these dev documents by the rule in lib, so these are dev counts; the held-out run is chapter 9's. The figure
plots the grid's documents sent against the wrong fields caught, with the chosen cut marked."""
import math

from lib import checks, review  # first: lib fixes the threads and seeds before RapidOCR loads

rows, fields, invalid = review.queue_setup()
wrong_total = sum(w for _, _, w, _ in fields)
valid = len(dict.fromkeys(d for d, _, _, _ in fields))
print("valid replies:", valid)
print("invalid replies, sent whole and counted apart:", len(invalid))
print("scalar fields on valid replies:", len(fields))
print("wrong scalar fields on valid replies:", wrong_total)
print("valid replies with a failed sum rule:", len(dict.fromkeys(d for d, _, _, rule in fields if rule)))

grid = [0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 3.0]  # surprisal cuts, in nats
curve = []
for cut in grid:
    sent, caught, documents = checks.queue_at(fields, invalid, cut)
    curve.append((documents, caught))
    print(f"cut {cut:.3f} nats, fields sent: {sent}")
    print(f"cut {cut:.3f} nats, wrong fields caught: {caught} of {wrong_total}")
    print(f"cut {cut:.3f} nats, documents sent: {documents} of {len(rows)}")

chosen = checks.choose_cut(fields, invalid, grid)  # the highest cut that catches two in three wrong fields
sent, caught, documents = checks.queue_at(fields, invalid, chosen)
print("chosen cut, the highest that catches 2 in 3 wrong fields (nats):", f"{chosen:.3f}")
print("chosen cut, value probability:", f"{math.exp(-chosen):.3f}")
print("at the chosen cut, fields sent:", f"{sent} of {len(fields)}")
print("at the chosen cut, wrong fields caught:", f"{caught} of {wrong_total}")
print("at the chosen cut, wrong fields missed:", wrong_total - caught)
print("at the chosen cut, right fields sent (false alarms):", sent - caught)
print("at the chosen cut, documents sent:", f"{documents} of {len(rows)}")
valid_sent = len(dict.fromkeys(d for d, c, _, rule in fields if checks.surprisal(c) > chosen or rule))
print("at the chosen cut, valid replies sent:", f"{valid_sent} of {valid}")
print("documents sent whole, invalid replies:", len(invalid))
print("sum rules alone catch wrong fields:", f"{sum(1 for _, _, w, rule in fields if rule and w)} of {wrong_total}")

review.draw_trade(curve, chosen, documents, caught, len(rows), wrong_total)

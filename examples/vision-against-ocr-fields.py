"""The vision model's replies against the 4B model's constrained replies on RapidOCR's text, on the 40 dev receipts that
both recordings hold, in two levels as chapter 2 does. Level 1 pairs each receipt by validity: a receipt scores +1 when
the vision reply is valid and the OCR reply is not, -1 for the reverse, and 0 when both agree. Level 2 takes the
receipts valid on both routes and pairs each field's right answers. Each mean over receipts has a 95% percentile
interval, and a difference is established when that interval excludes zero. The two receipts rcp-dev-0007 and rcp-dev-0017
print their line items on each route. On rcp-dev-0007 the OCR route makes the discount a second item; on rcp-dev-0017
neither route makes an extra item."""
from lib import cases, review  # first: lib fixes the threads and seeds before any model loads

docs, vision, ocr, shared, vis, txt = review.dev_routes()
print("receipts both recordings hold:", len(shared))

# Level 1: validity, paired per receipt (vision minus OCR route), with the interval over receipts.
print("vision valid replies:", sum(v for v, _ in vis.values()))
print("OCR route valid replies:", sum(v for v, _ in txt.values()))
both = [d for d in shared if vis[d][0] and txt[d][0]]
print("receipts valid on both routes:", len(both))
mean, low, high = review.validity_interval(vis, txt, shared)  # 95% percentile bootstrap, 2,000 resamples, lib.SEED
for label, value in (("mean", mean), ("95% interval low", low), ("95% interval high", high)):
    print(f"valid replies, vision minus OCR route, {label}: {value:.3f}")
print("valid replies, established difference:", "yes" if low > 0 or high < 0 else "no")
assert low > 0 or high < 0, "the paired validity difference is established"  # the prose states it

# The OCR route's invalid replies by the cause pydantic reports: each rule broken, on the field named first.
causes = review.invalid_causes(docs, ocr, txt, shared)
print("OCR route invalid replies:", sum(causes.values()))
for cause in sorted(causes):
    print(f"OCR route invalid, {cause}: {causes[cause]}")

# Level 2: each field's paired difference over the receipts valid on both routes only.
print("receipts in the field comparison:", len(both))
established = []  # the fields whose paired difference excludes zero on the receipts valid on both routes
for f, n_vision, n_ocr, mean, low, high in review.field_intervals(vis, txt, both):
    print(f"vision right on {f}: {n_vision} of {len(both)}")
    print(f"OCR route right on {f}: {n_ocr} of {len(both)}")
    print(f"{f}, vision minus OCR route, mean: {mean:.3f}")
    print(f"{f}, 95% interval low: {low:.3f}")
    print(f"{f}, 95% interval high: {high:.3f}")
    print(f"{f}, established difference:", "yes" if low > 0 or high < 0 else "no")
    if low > 0 or high < 0: established.append(f)
assert not established, "no field difference is established on the receipts valid on both routes"  # the prose states it

# The line items of the two receipts with merged items, item by item, against the truth's items on each route.
for d in ("rcp-dev-0007", "rcp-dev-0017"):
    truth = cases.truth_fields(docs[d])
    for k, item in enumerate(truth["line_items"], 1):
        print(f"{d}, truth, item {k}: {item['description']} | {item['amount']}")
    for name, got, f1 in review.line_item_scores(docs, d, vision, ocr):
        if got is None:
            print(f"{d}, {name}, reply not valid")
            continue
        for k, item in enumerate(got, 1):
            print(f"{d}, {name}, item {k}: {item['description']} | {item['amount']}")
        print(f"{d}, {name}, line items: {len(got)} against {len(truth['line_items'])} in the truth")
        print(f"{d}, {name}, line item F1: {f1:.3f}")

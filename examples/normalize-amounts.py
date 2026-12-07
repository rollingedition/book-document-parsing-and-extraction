"""Reads every amount string in the truth of the 100 dev documents the free recording holds with the money validator, and shows that
amounts written in different styles compare equal once normalised in the document's currency. The point rests on
the unread lines: two amount strings do not read, and each is printed by ID, not hidden."""
from lib import cases, metrics, money  # first: lib fixes the threads and seeds

MONEY_FIELDS = ("subtotal", "discount", "service_charge", "tax", "total", "cash_paid", "change")

amounts, unread, by_currency = 0, [], {}
for doc in metrics.recorded_docs():
    truth = cases.truth_fields(doc)
    cur = truth["currency"]
    values = [truth.get(f) for f in MONEY_FIELDS]  # invoices have no discount, service charge or cash fields
    values += [i["amount"] for i in truth["line_items"]]
    values += [i["unit_price"] for i in truth["line_items"] if "unit_price" in i]  # invoices only: CORD has no unit price here
    for text in values:
        if text is None:  # the truth has no value here: nothing to read
            continue
        amounts += 1
        by_currency[cur] = by_currency.get(cur, 0) + 1
        if not money.is_amount(text, cur):
            unread.append((doc["id"], text))

print("documents:", len(metrics.recorded_docs()))
print("amount strings in the truth:", amounts)
print("amount strings the validator reads:", amounts - len(unread))
print("amount strings it does not read:", len(unread))
for doc_id, text in unread:
    print(f"unread: {doc_id} {text!r}")
for cur in sorted(by_currency):
    print(f"amount strings in {cur}: {by_currency[cur]}")

# The same money, written in two styles, normalises to one value in its currency (round half up for IDR's decimal part)
assert money.parse_amount("Rp 45.500", "IDR") == money.parse_amount("45,500", "IDR")
print("Rp 45.500 as IDR:", money.parse_amount("Rp 45.500", "IDR"))
print("45500.5 as IDR, rounded half up:", money.parse_amount("45500.5", "IDR"))
print("1.250,00 as EUR:", money.parse_amount("1.250,00", "EUR"))
print("1,250.50 as USD:", money.parse_amount("1,250.50", "USD"))

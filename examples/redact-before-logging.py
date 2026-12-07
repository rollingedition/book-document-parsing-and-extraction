"""A log line is masked before it is written: a supplier's email and bank account are masked by field name, and the same two
values are masked where they repeat in the message text. The point rests on the redacted line, which holds neither value,
and on the three masking counts. The values come from a generated dev invoice, so they are fictional."""
import json
import re

from lib import upkeep  # lib first, for the shared data loader

doc, fields = upkeep.supplier_with_contacts()
PERSONAL_FIELDS = ("supplier.email", "supplier.bank_account")  # masked by name, whatever the value; organisation names stay
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")  # an address in free text
BANK = re.compile(r"\b[A-Z]{2}[:/~._#-]\d[\w:/~._#-]*\b")  # a bank string in free text, in the separators the generator uses


# A masked copy of one log record, and the counts of what was masked: by field name, emails in text, bank strings in text.
# Only text values are searched for patterns, so a number is never changed.
def redact(record):
    out, counts = {}, {"by field": 0, "email": 0, "bank": 0}
    for key, value in record.items():
        if key in PERSONAL_FIELDS and value:
            out[key] = "[MASKED]"
            counts["by field"] += 1
        elif isinstance(value, str):
            value, n_email = EMAIL.subn("[EMAIL]", value)  # the address pattern first, so the bank pattern never sees it
            value, n_bank = BANK.subn("[BANK]", value)
            counts["email"] += n_email
            counts["bank"] += n_bank
            out[key] = value
        else:
            out[key] = value
    return out, counts


record = {
    "event": "field-read",
    "document": doc["id"],
    "supplier.name": fields["supplier.name"],  # an organisation's name is not personal data, so it is not masked
    "supplier.email": fields["supplier.email"],
    "supplier.bank_account": fields["supplier.bank_account"],
    "message": f"Read supplier details: {fields['supplier.email']} and bank {fields['supplier.bank_account']}",
}
masked, counts = redact(record)
line = json.dumps(masked, sort_keys=True)

print("record fields:", len(record))
print("masked by field name:", counts["by field"])
print("emails masked in text:", counts["email"])
print("bank strings masked in text:", counts["bank"])
print("redacted line:", line)
assert fields["supplier.email"] not in line and fields["supplier.bank_account"] not in line, "a raw value reached the log"
upkeep.no_account_digits(line, fields["supplier.bank_account"])  # four or more digits of the account must not reach the line

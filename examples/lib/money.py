"""The amount validator and normaliser, and the currency literal.

Money fields are amount strings. The validator accepts an optional sign (a leading minus, or one before `Rp`, as in
CORD's discounts), an optional currency prefix, an optional wrap in brackets or parentheses, then grouped or plain
digits with an optional decimal part. The normaliser reads separators by the document's currency, never by guessing:
IDR has no minor unit (a final group of one or two digits is a decimal part, rounded half up to whole rupiah, and every other
separator groups thousands); USD groups with ',' and marks decimals with '.'; EUR groups with '.' and marks decimals
with ','. Unit prices written with '@' and percentages are not money fields and are not accepted here.

Introduced in chapter 1 (validator) and chapter 2 (normaliser).
"""
import re
from typing import Literal

Currency = Literal["IDR", "USD", "EUR"]
CURRENCIES = ("IDR", "USD", "EUR")

_AMOUNT = re.compile(
    r"^\s*(?P<sign>-)?\s*"
    r"(?:(?P<prefix>Rp|IDR|USD|EUR|\$)\.?\s*)?"
    r"(?P<open>[\[(])?"
    r"(?P<body>\d{1,3}(?:[.,]\d{3})+|\d+)(?:(?P<dec>[.,]\d{1,2}))?"
    r"(?P<close>[\])])?\s*$"
)
_OPEN = {"[": "]", "(": ")"}


def _split(text, currency):
    """Returns (negative, value, None): the value in rupiah (IDR) or in cents (USD, EUR). Raises ValueError."""
    m = _AMOUNT.match(text)
    if not m:
        raise ValueError(f"not an amount: {text!r}")
    if m.group("open") and _OPEN[m.group("open")] != (m.group("close") or ""):
        raise ValueError(f"unbalanced wrap: {text!r}")
    body = m.group("body")
    dec = m.group("dec")
    if currency == "IDR":
        # A final group of one or two digits after a separator is a decimal part (CORD writes e.g. 45500.5).
        whole = re.sub(r"[.,]", "", body)
        frac = dec[1:] if dec else ""
        # integers only: a decimal part of one half or more rounds up (round half up), so no float is ever formed
        value = int(whole) + (1 if frac and 2 * int(frac) >= 10 ** len(frac) else 0)
        return m.group("sign") is not None, value, None
    grp = "," if currency == "USD" else "."
    if dec and dec[0] == grp:  # the decimal mark is the currency's own: 12.50 is not an amount in EUR, nor 12,50 in USD
        raise ValueError(f"wrong decimal mark for {currency}: {text!r}")
    whole = body.replace(grp, "")
    frac = dec[1:] if dec else ""
    cents = int(whole) * 100 + int((frac + "00")[:2]) if frac else int(whole) * 100
    return m.group("sign") is not None, cents, None


def parse_amount(text, currency: Currency):
    """Normalises one money string. IDR gives an int of rupiah; USD and EUR give a two-decimal string."""
    negative, value, _ = _split(text, currency)
    if currency == "IDR":
        return -value if negative else value
    whole, cents = divmod(value, 100)
    sign = "-" if negative else ""
    return f"{sign}{whole}.{cents:02d}"


def is_amount(text, currency: Currency = "IDR") -> bool:
    """True when the text parses as a money string in this currency."""
    try:
        parse_amount(text, currency)
        return True
    except ValueError:
        return False

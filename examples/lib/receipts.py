"""The receipt and invoice models: the book's one extraction schema (pydantic, strings with validators).

One model per document type, sharing the amount and currency types and `LineItem`. Every key is always present in a
reply. A *required* field must hold a value; an *optional* field holds `None` when the value is not on the document,
and `None` means exactly that. The split is deliberate: chapter 3 counts values invented in required fields where the
truth says absent (a receipt's `total`), against optional ones (an invoice's `due_date`).

Amounts are strings checked by `money.is_amount`, never `Decimal`; dates are `YYYY-MM-DD` strings; currency is a
`Literal`. No field uses `pattern` or `format`, which llama.cpp's grammar mistranslates or has not been tested with.
Each field's description is the schema in words: the free prompt is generated from it (`recordings/make_prompts.py`).

Introduced in chapter 1; its JSON Schema is chapter 3's.
"""
import re
import types
from typing import Annotated, Optional, Union, get_args, get_origin

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

from .money import Currency, is_amount


def _amount(text: str) -> str:
    if not is_amount(text):
        raise ValueError(f"not an amount as printed: {text!r}")
    return text


_ISO_DATE = re.compile(r"^\d{4}-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])$")


def _date(text: str) -> str:
    if not _ISO_DATE.match(text):
        raise ValueError(f"not a YYYY-MM-DD date: {text!r}")
    return text


Amount = Annotated[str, AfterValidator(_amount)]
IsoDate = Annotated[str, AfterValidator(_date)]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LineItem(_Model):
    description: str = Field(description="the item's name or description, copied as printed")
    quantity: Optional[str] = Field(description="the quantity as printed, as text, or null if none is printed")
    amount: Optional[Amount] = Field(description="the line's amount as printed, or null if none is printed")


class InvoiceLineItem(LineItem):
    unit_price: Optional[Amount] = Field(description="the price of one unit as printed, or null if none is printed")


class Receipt(_Model):
    currency: Currency = Field(description='the currency of the amounts: "IDR" when they carry Rp or no currency mark')
    line_items: list[LineItem] = Field(
        description="one entry per purchased item, in the order printed; options and add-ons printed under an item "
                    "are not separate line items")
    subtotal: Optional[Amount] = Field(description="the subtotal before tax, service and discount, or null")
    discount: Optional[Amount] = Field(
        description="the discount on the whole receipt, with any sign or brackets as printed, or null")
    service_charge: Optional[Amount] = Field(description="the service charge, or null")
    tax: Optional[Amount] = Field(description="the tax, or null")
    total: Amount = Field(description="the grand total the customer pays")
    cash_paid: Optional[Amount] = Field(description="the cash the customer handed over, or null")
    change: Optional[Amount] = Field(description="the change given back, or null")


class Invoice(_Model):
    invoice_number: str = Field(description="the invoice number as printed")
    invoice_date: IsoDate = Field(description="the invoice date, written as YYYY-MM-DD")
    due_date: Optional[IsoDate] = Field(description="the payment due date, written as YYYY-MM-DD, or null")
    purchase_order: Optional[str] = Field(description="the buyer's purchase order number as printed, or null")
    supplier_name: str = Field(description="the name of the supplier who issued the invoice")
    supplier_email: Optional[str] = Field(description="the supplier's email address, or null")
    supplier_bank_account: Optional[str] = Field(description="the supplier's bank account as printed, or null")
    buyer_name: str = Field(description="the name of the buyer the invoice is addressed to")
    currency: Currency = Field(description='the currency of the amounts: "IDR", "USD" or "EUR"')
    line_items: list[InvoiceLineItem] = Field(description="one entry per invoiced line, in the order printed")
    subtotal: Amount = Field(description="the subtotal before tax")
    tax: Amount = Field(description="the tax")
    total: Amount = Field(description="the total due")


MODELS = {"receipt": Receipt, "invoice": Invoice}

# Chapter 1's five scored fields, the same five for both document types so its figure compares like with like.
# In chapter 1, `line_items` is right when the reply has the truth's number of line items; chapter 2 scores every
# field, and line items by line-item F1.
CHAPTER_1_FIELDS = ("currency", "subtotal", "tax", "total", "line_items")


def is_optional(info) -> bool:
    """True when a field may be None ("not on the document")."""
    ann = info.annotation
    return get_origin(ann) in (Union, types.UnionType) and type(None) in get_args(ann)


def required_fields(model) -> list[str]:
    """The fields that must hold a value in a valid reply, in schema order."""
    return [name for name, info in model.model_fields.items() if not is_optional(info)]


def optional_fields(model) -> list[str]:
    """The fields that are None when the value is not on the document, in schema order."""
    return [name for name, info in model.model_fields.items() if is_optional(info)]

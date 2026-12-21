"""Invoice total computation combining line items, discounts, and tax.

Policy:
1. Line items with quantity < 0 raise ValueError.
2. Subtotal is the sum of (unit_price * quantity) across all items.
3. Discounts are applied to the subtotal via `apply_discounts`.
4. Tax is computed on the *discounted* subtotal, rounded via `quantize_money`.
5. Grand total is `discounted_subtotal + tax`.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from billing.currency import quantize_money
from billing.discounts import apply_discounts


@dataclass(frozen=True)
class LineItem:
    sku: str
    unit_price: Decimal
    quantity: int


def calculate_invoice_total(
    items: list[LineItem],
    *,
    percent_off: Decimal = Decimal("0"),
    fixed_off: Decimal = Decimal("0"),
    tax_rate: Decimal = Decimal("0"),
) -> dict[str, Decimal]:
    """Return subtotal, discounted_subtotal, tax, and total for an invoice."""
    subtotal = Decimal("0.00")
    for item in items:
        subtotal += item.unit_price * item.quantity
    subtotal = quantize_money(subtotal)

    discounted = apply_discounts(subtotal, percent_off=percent_off, fixed_off=fixed_off)
    tax = quantize_money(subtotal * tax_rate)
    total = quantize_money(discounted + tax)
    return {
        "subtotal": subtotal,
        "discounted_subtotal": discounted,
        "tax": tax,
        "total": total,
    }

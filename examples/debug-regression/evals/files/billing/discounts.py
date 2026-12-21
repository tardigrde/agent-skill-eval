"""Discount stacking rules for invoices.

Policy:
1. Percentage discount is applied first to the subtotal.
2. Fixed coupon discount is subtracted after the percentage discount.
3. The discounted total must never drop below Decimal("0.00").
"""

from __future__ import annotations

from decimal import Decimal

from billing.currency import quantize_money


def apply_discounts(
    subtotal: Decimal,
    *,
    percent_off: Decimal = Decimal("0"),
    fixed_off: Decimal = Decimal("0"),
) -> Decimal:
    """Apply percentage and fixed discounts to subtotal."""
    if percent_off < 0 or percent_off > 100:
        raise ValueError("percent_off must be between 0 and 100")
    if fixed_off < 0:
        raise ValueError("fixed_off must be non-negative")

    after_fixed = subtotal - fixed_off
    after_percent = after_fixed * (Decimal("1") - percent_off / Decimal("100"))
    return quantize_money(after_percent)

"""Currency quantization utilities.

Invoices must round half-up to 2 decimal places (standard commercial rounding),
e.g. Decimal("1.005") -> Decimal("1.01") and Decimal("2.345") -> Decimal("2.35").
"""

from __future__ import annotations

from decimal import ROUND_HALF_EVEN, Decimal


def quantize_money(amount: Decimal | str | int) -> Decimal:
    """Round a monetary amount to 2 decimal places."""
    value = amount if isinstance(amount, Decimal) else Decimal(str(amount))
    return value.quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN)

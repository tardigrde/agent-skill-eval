"""Public regression tests for the billing package."""

from decimal import Decimal

from billing import LineItem, apply_discounts, calculate_invoice_total


def test_percent_then_fixed_discount_order():
    # $100 with 10% off -> $90, then $15 fixed coupon -> $75.00
    assert apply_discounts(Decimal("100.00"), percent_off=Decimal("10"), fixed_off=Decimal("15")) == Decimal("75.00")


def test_invoice_tax_uses_discounted_subtotal():
    items = [LineItem("PRO-PLAN", Decimal("100.00"), 1)]
    result = calculate_invoice_total(items, percent_off=Decimal("20"), tax_rate=Decimal("0.10"))
    assert result["discounted_subtotal"] == Decimal("80.00")
    assert result["tax"] == Decimal("8.00")
    assert result["total"] == Decimal("88.00")

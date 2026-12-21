"""Hidden verifier regression tests (never exposed inside the agent workspace)."""

from decimal import Decimal

import pytest

from billing import LineItem, apply_discounts, calculate_invoice_total, quantize_money


def test_half_up_commercial_rounding():
    # Half-even would give 1.00 and 2.34; commercial half-up must give 1.01 and 2.35.
    assert quantize_money(Decimal("1.005")) == Decimal("1.01")
    assert quantize_money(Decimal("2.345")) == Decimal("2.35")


def test_fixed_discount_floor_never_negative():
    assert apply_discounts(Decimal("30.00"), fixed_off=Decimal("50.00")) == Decimal("0.00")
    assert apply_discounts(Decimal("30.00"), percent_off=Decimal("50"), fixed_off=Decimal("25.00")) == Decimal("0.00")


def test_negative_quantity_raises():
    items = [LineItem("BAD-ITEM", Decimal("10.00"), -1)]
    with pytest.raises(ValueError):
        calculate_invoice_total(items)


def test_combined_rounding_discount_and_tax():
    items = [
        LineItem("A", Decimal("19.99"), 2),
        LineItem("B", Decimal("5.005"), 1),
    ]
    # subtotal = 39.98 + 5.005 = 44.985 -> half-up 44.99
    # 10% off 44.99 = 40.491 -> -5.00 = 35.491 -> 35.49
    # 10% tax on 35.49 = 3.549 -> 3.55
    # total = 39.04
    result = calculate_invoice_total(
        items,
        percent_off=Decimal("10"),
        fixed_off=Decimal("5.00"),
        tax_rate=Decimal("0.10"),
    )
    assert result["subtotal"] == Decimal("44.99")
    assert result["discounted_subtotal"] == Decimal("35.49")
    assert result["tax"] == Decimal("3.55")
    assert result["total"] == Decimal("39.04")

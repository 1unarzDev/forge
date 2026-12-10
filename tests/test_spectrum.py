import numpy as np
import pytest
from forge.analytic.spectrum import order_shares, sign_changes


def grid(*n):
    return np.meshgrid(*[np.arange(k, dtype=float) for k in n], indexing='ij')


def test_additive_function_is_order_one():
    a, b, c = grid(3, 4, 2)
    s = order_shares(2 * a - b + 5 * c)
    assert s[1] == pytest.approx(1.0) and s[2] == pytest.approx(0.0, abs=1e-12)


def test_bottleneck_has_pairwise_share_and_product_is_pure_interaction():
    a, b = grid(2, 2)
    s = order_shares((a - 0.5) * (b - 0.5))
    assert s[2] == pytest.approx(1.0)
    a, b, c, d = grid(2, 2, 2, 2)
    s = order_shares(a * b * c * d)            # AND of four: mass at every order, some above 3
    assert s['>3'] > 0.05 and abs(s[1] + s[2] + s[3] + s['>3'] - 1) < 1e-9


def test_sign_change_detected():
    Y = np.array([[0.0, 1.0], [1.0, 0.0]])    # swapping the level of axis 0 helps or hurts depending on axis 1
    assert all(f for *_, f in sign_changes(Y))
    assert not any(f for *_, f in sign_changes(np.array([[0.0, 1.0], [1.0, 2.0]])))

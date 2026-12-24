"""Hilbert series, Hilbert polynomials, and Gelfand-Kirillov dimension."""

import math
import warnings

import sympy as sp

from ncalg import (
    contact_weyl,
    cumulative_growth,
    diamond_failure,
    gk_dimension,
    heisenberg,
    hilbert_polynomial,
    hilbert_series,
    laurent,
    toeplitz,
    weyl_a1,
)


def test_weyl_hilbert_polynomial_and_gk_dimension():
    algebra = weyl_a1()
    assert cumulative_growth(algebra, 6) == [math.comb(length + 2, 2) for length in range(7)]
    polynomial = hilbert_polynomial(algebra, 6)
    length = sp.symbols("L")
    assert sp.expand(polynomial - (length**2 / 2 + 3 * length / 2 + 1)) == 0
    assert gk_dimension(algebra, 6) == 2


def test_heisenberg_and_laurent_growth():
    assert cumulative_growth(heisenberg(), 5) == [math.comb(length + 3, 3) for length in range(6)]
    assert gk_dimension(heisenberg(), 5) == 3
    assert cumulative_growth(laurent(), 5) == [2 * length + 1 for length in range(6)]
    assert gk_dimension(laurent(), 5) == 1
    length = sp.symbols("L")
    assert sp.expand(hilbert_polynomial(laurent(), 5) - (2 * length + 1)) == 0


def test_toeplitz_hilbert_series_counts_normal_words():
    algebra = toeplitz()
    variable = sp.symbols("t")
    series = hilbert_series(algebra, 6, variable=variable)
    expected = sum((degree + 1) * variable**degree for degree in range(7))
    assert sp.expand(series - expected) == 0
    words = algebra.normal_words(6)
    for degree in range(7):
        counted = sum(1 for text in words if len(text) == degree)
        assert counted == degree + 1


def test_weighted_contact_growth_and_inconfluence_warning():
    weights = {"n": 2, "x": 1, "d": 1}
    growth = cumulative_growth(contact_weyl(), 4, weights=weights)
    assert growth[0] == 1
    assert growth[-1] >= growth[0]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cumulative_growth(diamond_failure(), 2)
    assert caught
    assert "check_confluence" in str(caught[0].message)

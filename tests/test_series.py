"""Truncated noncommutative series, BCH, and adjoint exponentials."""

from fractions import Fraction

import sympy as sp

from ncalg import (
    adjoint_exponential,
    bch,
    exp_series,
    geometric_series,
    heisenberg,
    inverse_series,
    log_series,
    weyl_a1,
    word,
)


def test_exp_log_inverse_and_geometric_series():
    generator = word("x")
    product = exp_series(generator, 6) * exp_series(-generator, 6)
    assert product.polynomial() == word("")
    assert log_series(exp_series(generator, 6), 6).polynomial() == generator
    inverse = inverse_series(word("") - generator, 5).polynomial()
    geometric = geometric_series(generator, 5).polynomial()
    assert inverse == geometric
    weyl = weyl_a1()
    reduced = exp_series(word("d"), 5, weyl) * exp_series(-word("d"), 5, weyl)
    assert reduced.polynomial() == word("")


def test_heisenberg_conjugation_by_series():
    algebra = heisenberg()
    conjugate = (
        exp_series(word("X"), 6, algebra)
        * word("Y")
        * exp_series(-word("X"), 6, algebra)
    )
    assert conjugate.polynomial() == word("Y") + word("Z")


def test_bch_and_adjoint_exponential_in_heisenberg_and_weyl():
    algebra = heisenberg()
    for order in range(2, 6):
        assert bch(word("X"), word("Y"), order, algebra) == word("X") + word("Y") + word(
            "Z", Fraction(1, 2)
        )
    for order in range(1, 5):
        assert adjoint_exponential(word("X"), word("Y"), order, algebra) == word("Y") + word("Z")
        assert adjoint_exponential(word("d"), word("x"), order, weyl_a1()) == word("x") + word("")


def test_bch_low_degree_terms_and_antisymmetry():
    series = bch(word("a"), word("b"), 3)
    degree_two = word("ab", Fraction(1, 2)) - word("ba", Fraction(1, 2))
    assert series.terms["ab"] == degree_two.terms["ab"]
    assert series.terms["ba"] == degree_two.terms["ba"]
    # [a, [a, b]] / 12 + [b, [b, a]] / 12
    nested = (
        word("aab", Fraction(1, 12))
        - word("aba", Fraction(1, 6))
        + word("baa", Fraction(1, 12))
        + word("bba", Fraction(1, 12))
        - word("bab", Fraction(1, 6))
        + word("abb", Fraction(1, 12))
    )
    for text, coeff in nested.terms.items():
        assert series.terms.get(text, 0) == coeff
    total = bch(word("a"), word("b"), 5) + bch(-word("b"), -word("a"), 5)
    assert not total


def test_series_accept_symbolic_coefficients():
    hbar = sp.symbols("hbar")
    series = exp_series(word("x", hbar), 3)
    assert series.polynomial().terms["xx"] == hbar**2 / 2

"""LaTeX, SymPy, JSON, and parsing of noncommutative polynomials."""

import random
from fractions import Fraction

import pytest
import sympy as sp

from ncalg import (
    NCPoly,
    format_poly,
    from_json,
    from_sympy,
    latex_poly,
    parse_poly,
    power,
    rand_poly,
    to_json,
    to_sympy,
    word,
)

hbar = sp.symbols("hbar")


def _random_rational_poly(rng):
    poly = rand_poly("xd", 4, 5, rng)
    extra = word("xxd", Fraction(rng.randint(-5, 5), rng.randint(1, 6)))
    if extra.terms.get("xxd", 0) == 0:
        extra = word("xxd", Fraction(1, 3))
    return poly + extra + word("", Fraction(rng.randint(-4, 4), rng.randint(1, 5)))


def _random_symbolic_poly(rng):
    poly = _random_rational_poly(rng)
    return poly + word("xd", hbar) + word("", hbar + 1) + word("d", 2 * hbar - 1)


def test_latex_poly_exponents_fractions_unit_and_zero():
    assert latex_poly(NCPoly()) == "0"
    assert latex_poly(word("")) == "1"
    assert latex_poly(word("", Fraction(1, 3))) == r"\frac{1}{3}"
    assert latex_poly(2 * word("xxd") + word("", Fraction(1, 3))) == r"\frac{1}{3} + 2 x^{2} d"
    assert latex_poly(word("dx")) == "d x"
    assert latex_poly(word("x", Fraction(-1, 2))) == r"-\frac{1}{2} x"
    assert latex_poly(word("xx", -1)) == "-x^{2}"
    assert latex_poly(word("d", hbar + 1)) == r"\left(\hbar + 1\right) d"
    assert latex_poly(word("x"), generator_names={"x": r"\xi"}) == r"\xi"
    assert format_poly(word("dx") + word("")) == "1*1 + 1*dx"


def test_sympy_roundtrip_and_factor_order():
    expr = to_sympy(word("dx"))
    d, x = sp.symbols("d x", commutative=False)
    assert expr == d * x
    assert expr != x * d
    rng = random.Random(19)
    for _ in range(40):
        poly = _random_rational_poly(rng)
        assert from_sympy(to_sympy(poly)) == poly
        symbolic = _random_symbolic_poly(rng)
        recovered = from_sympy(to_sympy(symbolic))
        assert recovered == symbolic
        assert recovered.terms["d"] == symbolic.terms["d"]


def test_from_sympy_expands_noncommutative_powers():
    x, d = sp.symbols("x d", commutative=False)
    assert from_sympy((x + d) ** 3) == power(word("x") + word("d"), 3)
    assert from_sympy(sp.Rational(1, 3) + 2 * d * x) == word("", Fraction(1, 3)) + 2 * word("dx")


def test_json_roundtrip_rationals_and_symbolic():
    rng = random.Random(20)
    for _ in range(40):
        poly = _random_rational_poly(rng)
        encoded = to_json(poly)
        assert from_json(encoded) == poly
        assert all(isinstance(coeff, Fraction) for coeff in from_json(encoded).terms.values())
        symbolic = _random_symbolic_poly(rng)
        restored = from_json(to_json(symbolic))
        assert restored == symbolic
        assert restored.terms["d"] == symbolic.terms["d"]
    negative = word("x", Fraction(-2, 5)) + word("", Fraction(-1, 3))
    assert from_json(to_json(negative)) == negative
    assert '"-2/5"' in to_json(negative)


def test_parse_poly_products_powers_and_rationals():
    assert parse_poly("d*x") == word("dx")
    assert parse_poly("(x + d)^3") == power(word("x") + word("d"), 3)
    assert parse_poly("2*d*x - x*d + 1/3") == 2 * word("dx") - word("xd") + word("", Fraction(1, 3))
    assert parse_poly("2 x d") == 2 * word("xd")
    assert parse_poly("1/3") == word("", Fraction(1, 3))
    assert parse_poly("-2/5") == word("", Fraction(-2, 5))
    assert isinstance(parse_poly("1/3").terms[""], Fraction)
    assert isinstance(parse_poly("-2/5").terms[""], Fraction)
    parsed = parse_poly("hbar*x*d", symbols=["hbar"])
    assert parsed == word("xd", hbar)
    assert parsed.terms["xd"] == hbar


def test_parse_poly_accepts_format_poly_including_negatives():
    rng = random.Random(21)
    for _ in range(50):
        poly = _random_rational_poly(rng)
        assert parse_poly(format_poly(poly)) == poly
    symbolic = word("xd", 2 * hbar) + word("", hbar + 1) + word("x", -hbar)
    assert parse_poly(format_poly(symbolic), symbols=["hbar"]) == symbolic


def test_parse_poly_invalid_input_reports_position():
    with pytest.raises(ValueError, match="position"):
        parse_poly("x +* d")
    with pytest.raises(ValueError, match="position"):
        parse_poly("(x + d")
    with pytest.raises(ValueError, match="position"):
        parse_poly("")

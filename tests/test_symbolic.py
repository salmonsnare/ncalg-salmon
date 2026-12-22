"""Symbolic coefficients in noncommutative polynomials and rewriting."""

from fractions import Fraction

import pytest
import sympy as sp

from ncalg import (
    NCPoly,
    QuotientAlgebra,
    Rewriter,
    act_differential,
    centralizer,
    format_poly,
    solve_nullspace,
    substitute_coefficients,
    weyl_a1,
    word,
)


hbar = sp.symbols("hbar")


def parametric_weyl():
    return Rewriter({"dx": {"xd": 1, "": hbar}})


def test_rational_coefficients_remain_fractions():
    poly = word("dx") + word("", Fraction(1, 2)) + word("x", sp.Rational(2, 3))
    assert poly.terms["dx"] == Fraction(1)
    assert poly.terms[""] == Fraction(1, 2)
    assert poly.terms["x"] == Fraction(2, 3)
    assert all(isinstance(coeff, Fraction) for coeff in poly.terms.values())
    assert format_poly(word("dx") + word("")) == "1*1 + 1*dx"
    assert format_poly(word("x", Fraction(-1, 2))) == "-1/2*x"


def test_zero_symbolic_coefficients_are_removed():
    poly = NCPoly({"": hbar - hbar, "x": (hbar + 1) ** 2 - hbar**2 - 2 * hbar - 1, "d": hbar})
    assert "" not in poly.terms
    assert "x" not in poly.terms
    assert poly.terms["d"] == hbar
    assert NCPoly({"x": hbar}) - NCPoly({"x": hbar}) == NCPoly()


def test_symbolic_arithmetic_and_format():
    poly = word("", hbar + 1) + word("xd", 2 * hbar)
    assert poly.terms[""] == hbar + 1
    assert poly.terms["xd"] == 2 * hbar
    assert format_poly(poly) == "(hbar + 1)*1 + 2*hbar*xd"
    scaled = hbar * word("x", 2)
    assert scaled.terms["x"] == 2 * hbar


def test_subs_specializes_and_restores_fractions():
    poly = word("xd") + word("", 3 * hbar)
    specialized = poly.subs({hbar: 1})
    assert specialized == word("xd") + word("", 3)
    assert all(isinstance(coeff, Fraction) for coeff in specialized.terms.values())
    assert substitute_coefficients(poly, {"hbar": 1}) == specialized
    assert poly.subs({hbar: 0}) == word("xd")


def test_parametric_weyl_leibniz_and_specialization():
    rewriter = parametric_weyl()
    rational = weyl_a1()
    for n in range(0, 9):
        got = rewriter.reduce(word("d" + "x" * n))
        expect = word("x" * n + "d")
        if n:
            expect = expect + (n * hbar) * word("x" * (n - 1))
        assert got == expect
        assert got.subs({hbar: 1}) == rational.reduce(word("d" + "x" * n))
    ok, _bad, _count = rewriter.check_confluence()
    assert ok


def test_parametric_rule_from_ncpoly():
    rules = {"dx": word("xd") + word("", hbar)}
    got = Rewriter(rules).reduce(word("dxx"))
    assert got == word("xxd") + word("x", 2 * hbar)


def test_differential_representation_accepts_symbolic_coefficients():
    x = sp.symbols("x")
    normal = parametric_weyl().reduce(word("dx"))
    image = act_differential(normal, x**3, x)
    # xd acts as x d/dx, and the unit acts as the identity
    assert sp.expand(image - (3 * x**3 + hbar * x**3)) == 0


def test_nullspace_and_centralizer_reject_symbolic_entries():
    with pytest.raises(TypeError, match="rational"):
        solve_nullspace([[hbar, 1], [0, 1]], 2)
    parametric = QuotientAlgebra(parametric_weyl(), "xd", "A1(hbar)")
    with pytest.raises(TypeError, match="rational"):
        centralizer(parametric, 1, ["x"])


def test_unsupported_coefficient_type_raises():
    with pytest.raises(TypeError, match="coefficients must be"):
        NCPoly({"x": object()})

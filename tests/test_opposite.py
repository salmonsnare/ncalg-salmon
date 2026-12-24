"""Word reversal, opposite algebras, and the formal adjoint."""

import random
from fractions import Fraction

import sympy as sp

from ncalg import (
    act_differential,
    formal_adjoint,
    mul,
    opposite,
    rand_poly,
    reverse,
    weyl_a1,
    word,
)


def test_reverse_is_an_involutive_anti_automorphism():
    rng = random.Random(9)
    for _ in range(40):
        left = rand_poly("xd", 4, 4, rng)
        right = rand_poly("xd", 3, 4, rng)
        assert reverse(reverse(left)) == left
        assert reverse(mul(left, right)) == mul(reverse(right), reverse(left))
    symbolic = word("dx", sp.symbols("hbar")) + word("")
    assert reverse(symbolic) == word("xd", sp.symbols("hbar")) + word("")


def test_opposite_weyl_is_confluent_and_matches_reversal():
    algebra = weyl_a1()
    opposite_algebra = opposite(algebra)
    ok, _bad, _count = opposite_algebra.check_confluence()
    assert ok
    rng = random.Random(10)
    for _ in range(40):
        poly = rand_poly("xd", 4, 5, rng)
        reduced = algebra.reduce(poly)
        assert opposite_algebra.reduce(reverse(poly)) == reverse(reduced)
    assert opposite_algebra.reduce(word("xd")) == word("dx") + word("")


def test_formal_adjoint_involution_product_and_derivative():
    assert formal_adjoint(word("d")) == -word("d")
    assert formal_adjoint(word("x")) == word("x")
    assert formal_adjoint(word("dx")) == -word("xd")
    rng = random.Random(11)
    for _ in range(30):
        left = rand_poly("xd", 3, 4, rng)
        right = rand_poly("xd", 3, 3, rng)
        assert formal_adjoint(formal_adjoint(left)) == left
        assert formal_adjoint(mul(left, right)) == mul(
            formal_adjoint(right), formal_adjoint(left)
        )
        assert formal_adjoint(left, graded=True) == formal_adjoint(left, graded=False)


def test_formal_adjoint_integration_by_parts():
    variable = sp.symbols("x", real=True)
    left = sp.exp(-(variable**2))
    right = variable * sp.exp(-(variable**2))
    operators = [
        word("d"),
        word("x"),
        word("dx"),
        word("xd"),
        word("dd"),
        word("xxd") + word("d", Fraction(1, 2)),
        word("dx") + word("x", Fraction(-2, 3)),
    ]
    for operator in operators:
        adjoint = formal_adjoint(operator)
        image = sp.expand(
            left * act_differential(operator, right, variable)
            - act_differential(adjoint, left, variable) * right
        )
        # Compact support is represented by Gaussian decay: the transpose
        # identity is the vanishing of the integral of the difference.
        difference = sp.integrate(image, (variable, -sp.oo, sp.oo))
        assert sp.simplify(difference) == 0
        lhs = sp.integrate(
            sp.expand(left * act_differential(operator, right, variable)),
            (variable, -sp.oo, sp.oo),
        )
        rhs = sp.integrate(
            sp.expand(act_differential(adjoint, left, variable) * right),
            (variable, -sp.oo, sp.oo),
        )
        assert sp.simplify(lhs - rhs) == 0

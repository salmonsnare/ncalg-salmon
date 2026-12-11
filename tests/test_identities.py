"""Identities for the Weyl, Heisenberg, and Toeplitz algebras and the Moyal product."""

import math

import sympy as sp

from ncalg import (
    antinormal_product,
    associator,
    comm,
    contact_weyl,
    diamond_failure,
    extend_derivation,
    format_poly,
    geometric_constant_ratio,
    heisenberg,
    laurent,
    moyal,
    normal_product,
    power,
    stirling_second_kind,
    substitute,
    symplectic_weyl,
    toeplitz,
    toeplitz_idempotent,
    toeplitz_matrix_unit,
    u,
    v,
    hbar,
    vacuum_series,
    weyl_a1,
    word,
)
from ncalg.moyal import moyal_sided
from ncalg.statmech import catalan, vacuum_moment


def test_weyl_canonical_relation_and_leibniz():
    algebra = weyl_a1()
    assert algebra.reduce(word("dx")) == word("xd") + word("")
    assert algebra.reduce(word("dxx")) == word("xxd") + 2 * word("x")
    assert algebra.reduce(comm(word("d"), word("xx"))) == 2 * word("x")
    for n in range(0, 8):
        got = algebra.reduce(word("d" + "x" * n))
        expect = word("x" * n + "d")
        if n:
            expect = expect + n * word("x" * (n - 1))
        assert got == expect


def test_weyl_number_operator_and_sl2():
    algebra = weyl_a1()
    for n in range(1, 6):
        got = power(word("xd"), n, algebra)
        expect = word("") * 0
        for k in range(1, n + 1):
            expect = expect + stirling_second_kind(n, k) * word("x" * k + "d" * k)
        assert got == expect
    from fractions import Fraction

    e = word("xx", Fraction(1, 2))
    f = word("dd", Fraction(-1, 2))
    h = word("xd") + word("", Fraction(1, 2))
    assert algebra.reduce(comm(e, f)) == h
    assert algebra.reduce(comm(h, e)) == 2 * e
    assert algebra.reduce(comm(h, f)) == -2 * f


def test_weyl_a2_confluence_and_cross_term():
    algebra = symplectic_weyl("abce", {("c", "a"): 1, ("e", "b"): 1})
    ok, _bad, count = algebra.check_confluence()
    assert ok and count == 4
    assert algebra.reduce(word("ca")) == {"ac": 1, "": 1}
    assert algebra.reduce(word("cb")) == {"bc": 1}
    assert algebra.reduce(word("eb")) == {"be": 1, "": 1}


def test_heisenberg_pbw_and_image():
    algebra = heisenberg()
    ok, _bad, _n = algebra.check_confluence()
    assert ok
    assert algebra.reduce(comm(word("X"), word("Y"))) == {"Z": 1}
    assert algebra.reduce(word("XXY")) == algebra.reduce(word("YXX") + 2 * word("ZX"))
    # X^2 Y = Y X^2 + 2 Z X, both reduce to the same normal form
    assert format_poly(algebra.reduce(word("XXY"))) == "1*XXY"
    weyl = weyl_a1()
    image = weyl.reduce(substitute(algebra.reduce(word("XXY")), {"X": "d", "Y": "x", "Z": ""}))
    assert image == word("xdd") + 2 * word("d")


def test_toeplitz_one_sided_inverse_and_idempotent():
    algebra = toeplitz()
    ok, _bad, count = algebra.check_confluence()
    assert ok and count == 0
    assert algebra.reduce(word("xy")) == {"": 1}
    assert algebra.reduce(word("yx")) == {"yx": 1}
    e = toeplitz_idempotent()
    assert algebra.reduce(e * e) == algebra.reduce(e)
    assert algebra.reduce(word("x") * e) == word("") * 0
    unit = toeplitz_matrix_unit(1, 2)
    other = toeplitz_matrix_unit(2, 0)
    assert algebra.reduce(unit * other) == algebra.reduce(toeplitz_matrix_unit(1, 0))
    assert algebra.reduce(unit * toeplitz_matrix_unit(0, 0)) == word("") * 0


def test_contact_derivation_and_diamond_failure():
    algebra = contact_weyl()
    ok, _bad, _n = algebra.check_confluence()
    assert ok
    assert algebra.reduce(word("dx")) == word("xd") + word("n")
    images = {
        "n": word("nn", 2),
        "x": word("nx"),
        "d": word("nd"),
    }
    relation = word("dx") - word("xd") - word("n")
    assert algebra.reduce(extend_derivation(relation, images)) == word("") * 0
    broken = diamond_failure()
    ok, bad, count = broken.check_confluence()
    assert not ok and count >= 1
    assert format_poly(bad[0][4]) != format_poly(bad[0][5])
    laurent_algebra = laurent()
    ok, _bad, _n = laurent_algebra.check_confluence()
    assert ok


def test_moyal_low_order_and_polynomial_associativity():
    assert sp.expand(moyal(u, v) - moyal(v, u) + sp.I * hbar) == 0
    assert sp.expand(moyal(u, v) - (u * v - sp.I * hbar / 2)) == 0
    assert sp.expand(normal_product(u, v) - u * v) == 0
    assert sp.expand(normal_product(v, u) - (u * v + sp.I * hbar)) == 0
    assert sp.expand(antinormal_product(v, u) - u * v) == 0
    assert sp.expand(antinormal_product(u, v) - (u * v - sp.I * hbar)) == 0
    f = u**2
    g = v**2
    h = u * v
    assert associator(lambda a, b: moyal(a, b, max_order=6), f, g, h) == 0
    comm_uv = sp.expand(moyal(f, g, max_order=4) - moyal(g, f, max_order=4))
    assert sp.simplify(comm_uv / (sp.I * hbar) + 4 * u * v) == 0


def test_vacuum_constant_term_diverges():
    rate = 2 * sp.I / hbar
    # geometric ratio of vac * vac is -1, so partial sums do not converge
    assert sp.simplify(geometric_constant_ratio(rate, rate) + 1) == 0
    c = -sp.I * hbar / 2
    series = vacuum_series(3)
    # constant term of a degree-3 truncation against itself
    prod = moyal_sided(series, series, c, u, v, side="left")
    constant = sp.Poly(sp.expand(prod), u, v).coeff_monomial(1)
    expected = 4 * sum(((-1) ** k) for k in range(4))
    assert sp.simplify(constant - expected) == 0


def test_catalan_vacuum_moment():
    assert vacuum_moment(0) == 1
    assert vacuum_moment(2) == catalan(1)
    assert vacuum_moment(4) == catalan(2)
    assert vacuum_moment(1) == 0
    assert vacuum_moment(3) == 0
    assert int(catalan(3)) == math.comb(6, 3) // 4

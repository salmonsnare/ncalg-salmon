"""Ore extensions of quotient algebras."""

import random

import pytest
import sympy as sp

from ncalg import (
    NCPoly,
    QuotientAlgebra,
    Rewriter,
    count_normal_by_length,
    ore_extension,
    q_weyl,
    rand_poly,
    symplectic_weyl,
    tensor_product,
    weyl_a1,
    weyl_ore,
    word,
)

q = sp.symbols("q")


def test_weyl_ore_matches_weyl_a1():
    ore = weyl_ore()
    weyl = weyl_a1()
    ok, _bad, _count = ore.check_confluence()
    assert ok
    rng = random.Random(13)
    for _ in range(30):
        poly = rand_poly("xd", 4, 4, rng)
        assert ore.reduce(poly) == weyl.reduce(poly)


def test_q_weyl_from_ore_extension():
    base = QuotientAlgebra(Rewriter({}), "x", "k[x]")
    algebra = ore_extension(base, "d", sigma={"x": word("x", q)}, delta={"x": word("")})
    ok, _bad, _count = algebra.check_confluence()
    assert ok
    assert algebra.reduce(word("dx")) == q_weyl(q).reduce(word("dx"))
    for n in range(1, 6):
        assert algebra.reduce(word("d" + "x" * n)) == q_weyl(q).reduce(word("d" + "x" * n))


def test_iterated_ore_gives_second_weyl_counts():
    first = weyl_ore("a", "c")
    base = tensor_product(first, QuotientAlgebra(Rewriter({}), "b", "k[b]"))
    second = ore_extension(base, "e", delta={"a": NCPoly(), "c": NCPoly(), "b": word("")})
    ok, _bad, _count = second.check_confluence()
    assert ok
    a2 = symplectic_weyl("abce", {("c", "a"): 1, ("e", "b"): 1})
    assert count_normal_by_length(second, 5) == count_normal_by_length(a2, 5)


def test_invalid_sigma_or_delta_raises():
    base = weyl_a1()
    with pytest.raises(ValueError, match="sigma"):
        ore_extension(base, "e", sigma={"x": word("d"), "d": word("x")})
    with pytest.raises(ValueError, match="derivation"):
        ore_extension(base, "e", delta={"x": word("x"), "d": word("")})
    with pytest.raises(ValueError, match="already used"):
        ore_extension(base, "x")

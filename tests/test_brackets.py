"""Lie, Jordan, and Leibniz checks for commutators, anticommutators, and Poisson."""

import random

import sympy as sp

from ncalg import (
    anticommutator,
    check_bracket_type,
    commutator_bracket,
    heisenberg,
    jacobiator,
    jordan_identity_residual,
    mul,
    rand_poly,
    weyl_a1,
    word,
)
from ncalg.moyal import poisson, u, v


def _free_samples(seed=4, count=4):
    rng = random.Random(seed)
    return [rand_poly("xd", 2, 3, rng) for _ in range(count)]


def test_commutator_is_lie_in_free_weyl_and_heisenberg():
    samples = _free_samples()
    ok, failures = check_bracket_type(commutator_bracket(), samples, kind="lie")
    assert ok and failures == []
    weyl = weyl_a1()
    ok, failures = check_bracket_type(
        commutator_bracket(weyl), samples, algebra=weyl, kind="lie"
    )
    assert ok and failures == []
    heis_samples = [rand_poly("XYZ", 2, 3, random.Random(5)) for _ in range(3)]
    heis = heisenberg()
    ok, failures = check_bracket_type(
        commutator_bracket(heis), heis_samples, algebra=heis, kind="lie"
    )
    assert ok and failures == []
    bracket = commutator_bracket()
    a, b = word("x"), word("d")
    assert bracket(a, b) + bracket(b, a) == word("") * 0
    assert jacobiator(bracket, word("x"), word("d"), word("xd")) == word("") * 0


def test_anticommutator_satisfies_jordan_identity():
    samples = _free_samples(seed=6)
    ok, failures = check_bracket_type(anticommutator, samples, kind="jordan")
    assert ok and failures == []
    a, b = word("x") + word("d"), word("xd")
    assert jordan_identity_residual(anticommutator, a, b) == word("") * 0
    assert anticommutator(a, b) == anticommutator(b, a)


def test_poisson_bracket_is_lie():
    samples = [u**2, v**2, u * v, u + v, u**2 + v, u * v**2]
    ok, failures = check_bracket_type(poisson, samples, kind="lie")
    assert ok and failures == []
    assert sp.expand(poisson(u, v) + poisson(v, u)) == 0
    assert sp.expand(jacobiator(poisson, u**2, v**2, u * v)) == 0


def test_broken_product_bracket_fails_lie_with_witness():
    samples = [word("x"), word("d"), word("xd")]
    ok, failures = check_bracket_type(lambda left, right: mul(left, right), samples, kind="lie")
    assert not ok
    assert failures
    identity, inputs, residual = failures[0]
    assert identity in {"alternating", "skew", "jacobi"}
    assert inputs
    assert residual


def test_commutator_passes_leibniz_check():
    samples = _free_samples(seed=8, count=3)
    ok, failures = check_bracket_type(commutator_bracket(), samples, kind="leibniz")
    assert ok and failures == []

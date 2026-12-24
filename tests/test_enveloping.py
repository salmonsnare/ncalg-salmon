"""Enveloping algebras from Lie brackets and PBW normal forms."""

import math
import random

import pytest

from ncalg import (
    comm,
    count_normal_by_length,
    enveloping_algebra,
    heisenberg,
    rand_poly,
    sl2,
    so3_enveloping,
    word,
)


def test_heisenberg_from_structure_constants():
    algebra = enveloping_algebra("XYZ", {("Y", "X"): {"Z": -1}})
    classical = heisenberg()
    ok, _bad, _count = algebra.check_confluence()
    assert ok
    rng = random.Random(2)
    for _ in range(40):
        poly = rand_poly("XYZ", 4, 5, rng)
        assert algebra.reduce(poly) == classical.reduce(poly)
    counts = count_normal_by_length(algebra, 6)
    assert counts == [math.comb(length + 2, 2) for length in range(7)]


def test_reversed_bracket_is_negated():
    left = enveloping_algebra("XYZ", {("Y", "X"): {"Z": -1}})
    right = enveloping_algebra("XYZ", {("X", "Y"): {"Z": 1}})
    assert left.reduce(word("YX")) == right.reduce(word("YX"))


def test_letters_must_increase():
    with pytest.raises(ValueError, match="increasing"):
        enveloping_algebra("YXZ", {("Y", "X"): {"Z": -1}})


def test_sl2_casimir_is_central():
    algebra = sl2()
    ok, _bad, _count = algebra.check_confluence()
    assert ok
    casimir = word("hh") + 2 * word("h") + 4 * word("fe")
    for generator in "efh":
        assert algebra.reduce(comm(casimir, word(generator))) == word("") * 0
    counts = count_normal_by_length(algebra, 5)
    assert counts == [math.comb(length + 2, 2) for length in range(6)]


def test_so3_casimir_is_central():
    algebra = so3_enveloping()
    ok, _bad, _count = algebra.check_confluence()
    assert ok
    casimir = word("xx") + word("yy") + word("zz")
    for generator in "xyz":
        assert algebra.reduce(comm(casimir, word(generator))) == word("") * 0


def test_jacobi_violation_raises():
    with pytest.raises(ValueError, match="Jacobi"):
        enveloping_algebra(
            "xyz",
            {("x", "y"): {"z": 1}, ("y", "z"): {"x": 1}, ("z", "x"): {"x": 1}},
        )

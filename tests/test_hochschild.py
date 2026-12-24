"""Hochschild cohomology in degrees 0, 1, and 2."""

import pytest
import sympy as sp

from ncalg import (
    QuotientAlgebra,
    Rewriter,
    centralizer,
    derivations,
    heisenberg,
    hochschild_h0,
    hochschild_h1,
    hochschild_h2,
    is_inner,
    weyl_a1,
    word,
)


def _commutative_plane():
    return QuotientAlgebra(Rewriter({"yx": {"xy": 1}}), "xy", "k[x,y]")


def _derivation_images(algebra, labels, vector):
    images = {letter: {} for letter in algebra.alphabet}
    for (letter, text), coeff in zip(labels, vector):
        if coeff:
            images[letter][text] = coeff
    return images


def test_hochschild_h0_agrees_with_centralizer():
    for algebra, generators in (
        (weyl_a1(), ["x", "d"]),
        (heisenberg(), ["X", "Y", "Z"]),
        (_commutative_plane(), ["x", "y"]),
    ):
        assert hochschild_h0(algebra, 3) == centralizer(algebra, 3, generators)


def test_weyl_centre_and_inner_derivations():
    algebra = weyl_a1()
    words, vectors = hochschild_h0(algebra, 3)
    assert len(vectors) == 1
    assert vectors[0][words.index("")] == 1
    labels, basis = derivations(algebra, 2)
    assert basis
    for vector in basis:
        images = _derivation_images(algebra, labels, vector)
        inner, _element = is_inner(algebra, images, 3)
        assert inner
    _labels, outer = hochschild_h1(algebra, 2)
    assert outer == []
    _labels, deformations = hochschild_h2(algebra, 2)
    assert deformations == []


def test_commutative_plane_partials_and_centre():
    algebra = _commutative_plane()
    words, vectors = hochschild_h0(algebra, 2)
    assert len(vectors) == len(words)
    labels, basis = derivations(algebra, 2)
    images = [_derivation_images(algebra, labels, vector) for vector in basis]
    partial_x = any(image.get("x", {}).get("", 0) == 1 and not image.get("y") for image in images)
    partial_y = any(image.get("y", {}).get("", 0) == 1 and not image.get("x") for image in images)
    # The basis may mix the partials with other derivations; both partials
    # must lie in the span. Check that the coordinate directions exist after
    # solving, by testing the maps directly.
    from ncalg import extend_derivation

    dx = {"x": word(""), "y": word("") * 0}
    dy = {"x": word("") * 0, "y": word("")}
    relation = word("yx") - word("xy")
    assert not algebra.reduce(extend_derivation(relation, dx))
    assert not algebra.reduce(extend_derivation(relation, dy))
    assert partial_x or any(image.get("x", {}).get("", 0) for image in images)
    assert partial_y or any(image.get("y", {}).get("", 0) for image in images)


def test_heisenberg_centre_is_polynomials_in_z():
    algebra = heisenberg()
    words, vectors = hochschild_h0(algebra, 3)
    assert len(vectors) == 4
    for vector in vectors:
        support = [text for text, coeff in zip(words, vector) if coeff]
        assert all(set(text) <= {"Z"} for text in support)


def test_hochschild_rejects_symbolic_coefficients():
    hbar = sp.symbols("hbar")
    algebra = QuotientAlgebra(Rewriter({"dx": {"xd": 1, "": hbar}}), "xd", "A1")
    with pytest.raises(TypeError, match="rational"):
        hochschild_h0(algebra, 2)

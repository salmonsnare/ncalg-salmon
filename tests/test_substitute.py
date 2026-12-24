"""Substitution of words and polynomials for generators."""

import random

import sympy as sp

from ncalg import mul, power, rand_poly, substitute, substitute_letters, word

hbar = sp.symbols("hbar")


def test_existing_word_substitution_still_works():
    image = substitute(word("XXY"), {"X": "d", "Y": "x", "Z": ""})
    assert image == word("ddx")
    assert substitute(word("Z"), {"X": "d", "Y": "x", "Z": ""}) == word("")


def test_substitute_sum_for_generator():
    image = word("x") + word("d")
    got = substitute(word("xx"), {"x": image})
    expect = power(image, 2)
    assert got == expect
    assert got == word("xx") + word("xd") + word("dx") + word("dd")


def test_substitute_unit_as_empty_word_or_polynomial():
    assert substitute(word("Z"), {"Z": ""}) == word("")
    assert substitute(word("Z"), {"Z": word("")}) == word("")
    assert substitute(word("XZ"), {"X": "d", "Z": word("")}) == word("d")


def test_missing_letters_are_unchanged():
    assert substitute(word("dx"), {"d": "x"}) == word("xx")
    assert substitute_letters(word("dx"), {"d": word("x") + word("")}) == word("xx") + word("x")


def test_substitution_preserves_symbolic_coefficients():
    poly = word("xx", hbar) + word("d", 2 * hbar)
    got = substitute(poly, {"x": word("x") + word("d")})
    expect = hbar * power(word("x") + word("d"), 2) + 2 * hbar * word("d")
    assert got == expect


def test_substitution_is_a_homomorphism():
    rng = random.Random(23)
    images = {"x": word("x") + word("d"), "d": 2 * word("d") + word("")}
    for _ in range(40):
        left = rand_poly("xd", 3, 4, rng)
        right = rand_poly("xd", 3, 4, rng)
        assert substitute(mul(left, right), images) == mul(
            substitute(left, images), substitute(right, images)
        )
        assert substitute(left + right, images) == substitute(left, images) + substitute(
            right, images
        )

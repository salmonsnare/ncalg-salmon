"""Tensor products of quotient algebras."""

import random

import pytest

from ncalg import (
    count_normal_by_length,
    embed_left,
    embed_right,
    heisenberg,
    laurent,
    rand_poly,
    substitute,
    symplectic_weyl,
    tensor_power,
    tensor_product,
    toeplitz,
    weyl_a1,
    word,
)


def test_weyl_tensor_matches_second_weyl_algebra():
    left = weyl_a1("a", "c")
    right = weyl_a1("b", "e")
    product = tensor_product(left, right)
    a2 = symplectic_weyl("abce", {("c", "a"): 1, ("e", "b"): 1})
    ok, _bad, _count = product.check_confluence()
    assert ok
    rng = random.Random(6)
    for _ in range(40):
        poly = rand_poly("abce", 3, 4, rng)
        assert product.reduce(poly) == a2.reduce(poly)
    assert embed_left(product, left) == {"a": "a", "c": "c"}
    assert embed_right(product, right) == {"b": "b", "e": "e"}
    image = substitute(word("ca"), embed_left(product, left))
    assert product.reduce(image) == product.reduce(word("ac") + word(""))


def test_tensor_product_confluence_and_normal_counts():
    pairs = [
        (weyl_a1("a", "c"), weyl_a1("b", "e")),
        (toeplitz("a", "b"), laurent("c", "d")),
        (heisenberg("X", "Y", "Z"), weyl_a1("a", "c")),
    ]
    for left, right in pairs:
        product = tensor_product(left, right)
        ok, _bad, _count = product.check_confluence()
        assert ok
        maxlen = 4
        left_counts = count_normal_by_length(left, maxlen)
        right_counts = count_normal_by_length(right, maxlen)
        product_counts = count_normal_by_length(product, maxlen)
        convolution = [
            sum(left_counts[i] * right_counts[length - i] for i in range(length + 1))
            for length in range(maxlen + 1)
        ]
        assert product_counts == convolution


def test_overlapping_letters_raise_unless_renamed():
    with pytest.raises(ValueError, match="disjoint"):
        tensor_product(weyl_a1(), weyl_a1())
    product = tensor_product(weyl_a1(), weyl_a1(), left_letters="ac", right_letters="be")
    ok, _bad, _count = product.check_confluence()
    assert ok


def test_tensor_power_of_weyl_matches_a2_counts():
    power = tensor_power(weyl_a1("a", "c"), 2, letters=["ac", "be"])
    a2 = symplectic_weyl("abce", {("c", "a"): 1, ("e", "b"): 1})
    assert count_normal_by_length(power, 4) == count_normal_by_length(a2, 4)
    ok, _bad, _count = power.check_confluence()
    assert ok


def test_free_product_has_no_cross_commutation():
    product = tensor_product(weyl_a1("a", "c"), weyl_a1("b", "e"), commute=False)
    assert product.reduce(word("ba")) == word("ba")

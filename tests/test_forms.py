"""Universal derivations, 1-forms, and descent to quotients."""

import random

from ncalg import (
    descends_to_quotient,
    derivation_from_form_pairing,
    form_reduce,
    heisenberg,
    laurent,
    mul,
    rand_poly,
    toeplitz,
    universal_derivation,
    weyl_a1,
    word,
)


def test_universal_derivation_leibniz_unit_and_linearity():
    assert not universal_derivation(word(""))
    rng = random.Random(22)
    for _ in range(25):
        left = rand_poly("xd", 3, 3, rng)
        right = rand_poly("xd", 3, 3, rng)
        assert universal_derivation(mul(left, right)) == (
            universal_derivation(left) * right + left * universal_derivation(right)
        )
        assert universal_derivation(left + right) == (
            universal_derivation(left) + universal_derivation(right)
        )


def test_pairing_recovers_differentiation_in_d():
    form = universal_derivation(word("xdd") + word("dx") + word("xx"))
    image = derivation_from_form_pairing(form, {"x": word("") * 0, "d": word("")})
    # d/dd (x d^2 + d x + x^2) = 2 x d + x
    assert image == 2 * word("xd") + word("x")


def test_euler_derivation_does_not_descend_to_weyl():
    ok, failures = descends_to_quotient(weyl_a1(), {"x": word("x"), "d": word("d")})
    assert not ok and failures
    assert failures[0][2]


def test_inner_derivations_descend_to_builtin_quotients():
    cases = [
        (weyl_a1(), "x"),
        (heisenberg(), "X"),
        (toeplitz(), "y"),
        (laurent(), "x"),
    ]
    for algebra, element in cases:
        images = {}
        for letter in algebra.alphabet:
            images[letter] = algebra.reduce(
                word(element) * word(letter) - word(letter) * word(element)
            )
        ok, failures = descends_to_quotient(algebra, images)
        assert ok and failures == []


def test_form_reduce_reduces_coefficients():
    algebra = weyl_a1()
    form = universal_derivation(word("dx"))
    reduced = form_reduce(form, algebra)
    assert reduced

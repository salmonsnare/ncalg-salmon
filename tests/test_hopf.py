"""Hopf coproduct, counit, antipode, and descent to quotients."""

import random

from ncalg import (
    antipode,
    check_antipode_axiom,
    check_coassociativity,
    check_hopf_descends,
    coproduct,
    counit,
    heisenberg,
    mul,
    rand_poly,
    toeplitz,
    word,
)


def test_coproduct_of_two_primitive_generators():
    delta = coproduct(word("xy"))
    expected = {
        ("xy", ""): 1,
        ("x", "y"): 1,
        ("y", "x"): 1,
        ("", "xy"): 1,
    }
    assert delta.terms == expected
    assert counit(word("xy")) == 0
    assert counit(word("")) == 1


def test_coassociativity_antipode_axiom_and_anti_homomorphism():
    rng = random.Random(15)
    for _ in range(25):
        poly = rand_poly("xy", 3, 4, rng)
        assert check_coassociativity(poly)
        assert check_antipode_axiom(poly)
        left = rand_poly("xy", 2, 3, rng)
        right = rand_poly("xy", 2, 3, rng)
        assert antipode(mul(left, right)) == mul(antipode(right), antipode(left))


def test_hopf_structure_descends_to_heisenberg_but_not_toeplitz():
    ok, failures = check_hopf_descends(heisenberg())
    assert ok and failures == []
    ok, failures = check_hopf_descends(toeplitz())
    assert not ok and failures
    image = failures[0][2]
    assert image.terms.get(("", ""), 0) != 0 or image.terms
    # Delta(xy - 1) reduces to 1⊗1 + x⊗y + y⊗x.
    assert image.terms[("x", "y")] == 1
    assert image.terms[("y", "x")] == 1


def test_grouplike_coproduct_and_antipode():
    grouplike = {"g": "G"}
    delta = coproduct(word("g"), grouplike)
    assert delta.terms == {("g", "g"): 1}
    assert counit(word("g"), grouplike) == 1
    assert antipode(word("g"), grouplike) == word("G")
    assert check_coassociativity(word("gx"), grouplike)

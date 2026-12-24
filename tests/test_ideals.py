"""One-sided Groebner bases and ideal membership in the Weyl algebra."""

from ncalg import (
    in_left_ideal,
    in_right_ideal,
    left_groebner_basis,
    macaulay_left_membership,
    macaulay_right_membership,
    reduce_left,
    reduce_right,
    right_groebner_basis,
    weyl_a1,
    word,
)


def test_left_ideal_generated_by_x_and_d_contains_one():
    algebra = weyl_a1()
    basis = left_groebner_basis(algebra, [word("x"), word("d")])
    assert in_left_ideal(word(""), basis, algebra)
    assert not reduce_left(word(""), basis, algebra)
    assert macaulay_left_membership(word(""), [word("x"), word("d")], algebra, 4)


def test_left_ideal_generated_by_d_contains_neither_one_nor_x():
    algebra = weyl_a1()
    basis = left_groebner_basis(algebra, [word("d")])
    assert not in_left_ideal(word(""), basis, algebra)
    assert not in_left_ideal(word("x"), basis, algebra)
    assert in_left_ideal(word("xd"), basis, algebra)
    assert not macaulay_left_membership(word(""), [word("d")], algebra, 6)
    assert not macaulay_left_membership(word("x"), [word("d")], algebra, 6)


def test_left_reduction_agrees_with_macaulay_matrices():
    algebra = weyl_a1()
    generators = [word("d"), word("xx")]
    basis = left_groebner_basis(algebra, generators)
    candidates = [word(""), word("x"), word("d"), word("xd"), word("xxd"), word("x") + word("d")]
    for poly in candidates:
        reduced = not reduce_left(poly, basis, algebra)
        macaulay = macaulay_left_membership(poly, generators, algebra, 6)
        assert reduced == macaulay


def test_right_ideal_generated_by_x_and_d_contains_one():
    algebra = weyl_a1()
    basis = right_groebner_basis(algebra, [word("x"), word("d")])
    assert in_right_ideal(word(""), basis, algebra)
    assert not reduce_right(word(""), basis, algebra)
    assert macaulay_right_membership(word(""), [word("x"), word("d")], algebra, 4)
    only_d = right_groebner_basis(algebra, [word("d")])
    assert not in_right_ideal(word(""), only_d, algebra)

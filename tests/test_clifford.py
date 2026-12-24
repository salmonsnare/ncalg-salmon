"""Clifford and Grassmann algebras and supercommutators."""

import sympy as sp

from ncalg import (
    clifford,
    comm,
    grassmann,
    pauli_matrices,
    parity,
    supercommutator,
    word,
)


def test_grassmann_and_clifford_are_confluent_with_exterior_bases():
    exterior = grassmann("abc")
    cliff = clifford("abc")
    assert exterior.check_confluence()[0]
    assert cliff.check_confluence()[0]
    for algebra in (exterior, cliff):
        words = algebra.normal_words(6)
        assert len(words) == 8
        assert all(len(set(text)) == len(text) and text == "".join(sorted(text)) for text in words)
    assert not exterior.reduce(word("aa"))
    assert cliff.reduce(word("aa")) == word("")
    assert cliff.reduce(word("ba")) == -word("ab")


def test_clifford_squares_match_the_form():
    form = {("a", "a"): 2, ("b", "b"): 3, ("a", "b"): 1}
    algebra = clifford("ab", form=form)
    assert algebra.check_confluence()[0]
    assert algebra.reduce(word("aa")) == word("", 2)
    assert algebra.reduce(word("bb")) == word("", 3)
    # b a -> -a b + 2 g(a, b)
    assert algebra.reduce(word("ba")) == -word("ab") + word("", 2)


def test_supercommutator_agrees_with_commutator_and_anticommutator():
    assert parity("xd", "") == 0
    assert parity("ab", "ab") == 0
    assert parity("a", "ab") == 1
    even = supercommutator(word("xd"), word("dx"), "")
    assert even == comm(word("xd"), word("dx"))
    odd = supercommutator(word("a"), word("b"), "ab")
    assert odd == word("ab") + word("ba")
    assert supercommutator(word("a"), word("b"), "ab") == supercommutator(word("b"), word("a"), "ab")
    mixed = supercommutator(word("x"), word("a"), "a")
    assert mixed == comm(word("x"), word("a"))


def test_two_generator_clifford_matches_pauli_matrices():
    algebra = clifford("ab")
    s1, s2 = pauli_matrices()
    images = {"": sp.eye(2), "a": s1, "b": s2, "ab": s1 * s2}

    def represent(poly):
        total = sp.zeros(2)
        for text, coeff in algebra.reduce(poly).terms.items():
            total += coeff * images[text]
        return sp.simplify(total)

    assert represent(word("aa")) == sp.eye(2)
    assert represent(word("bb")) == sp.eye(2)
    assert represent(word("ab") + word("ba")) == sp.zeros(2)
    assert represent(word("ba")) == -s1 * s2

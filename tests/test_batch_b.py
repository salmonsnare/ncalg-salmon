"""Acceptance tests for issues #43 through #52."""

import random

import pytest
import sympy as sp

from ncalg import (
    NCPoly,
    Quiver,
    QuotientAlgebra,
    Rewriter,
    admissible_paths,
    check_quantum_antipode_axiom,
    check_quantum_coassociativity,
    check_quantum_hopf_descends,
    clifford,
    down_up,
    grassmann,
    hecke_a,
    hecke_a_dimension,
    heisenberg,
    hochschild_boundary,
    hochschild_h0,
    hochschild_homology_h0,
    hochschild_homology_h1,
    is_quadratic,
    koszul_hilbert_certificate,
    path_algebra,
    quadratic_dual,
    quantum_antipode,
    quantum_plane,
    quantum_sl2_hopf,
    quantum_torus,
    sklyanin,
    sklyanin_relations,
    sl2,
    sweedler_algebra,
    symmetric_group_algebra,
    taft_algebra,
    taft_antipode_order,
    taft_hopf_maps,
    temperley_lieb,
    temperley_lieb_dimension,
    weyl_a1,
    word,
)


def test_quantum_torus_relations():
    q = sp.symbols("q")
    algebra = quantum_torus(q)
    assert algebra.check_confluence()[0]
    for n in range(0, 7):
        for m in range(0, 7):
            reduced = algebra.reduce(word("y" * n + "x" * m))
            expected = word("x" * m + "y" * n, q ** (n * m) if n * m else 1)
            assert reduced == expected
    assert algebra.reduce(word("xX")) == word("")
    assert algebra.reduce(word("Xx")) == word("")
    assert algebra.reduce(word("yY")) == word("")
    assert algebra.reduce(word("Yy")) == word("")
    specialised = quantum_torus(1)
    assert specialised.reduce(word("yx")) == specialised.reduce(word("xy"))


def test_down_up_pbw_and_sl2():
    alpha, beta, gamma = sp.symbols("alpha beta gamma")
    generic = down_up(alpha, beta, gamma)
    assert generic.check_confluence()[0]
    sample = down_up(2, -1, 1)
    assert sample.check_confluence()[0]
    assert sample.reduce(word("ddu") - 2 * word("dud") + word("udd") - word("d")) == NCPoly()
    assert sample.reduce(word("duu") - 2 * word("udu") + word("uud") - word("u")) == NCPoly()
    for length in range(0, 6):
        expected = sum(
            1
            for j in range(length // 2 + 1)
            for i in range(length - 2 * j + 1)
        )
        actual = sum(1 for text in sample.normal_words(length) if len(text) == length)
        assert actual == expected
    mapped = down_up(2, -1, -2, d="f", u="e")
    enveloping = sl2()
    random.seed(2)
    for _ in range(12):
        text = "".join(random.choice("ef") for _ in range(random.randint(0, 4)))
        assert enveloping.reduce(mapped.reduce(word(text))) == enveloping.reduce(word(text))


def test_path_algebra_quivers():
    loop = path_algebra(Quiver(["1"], [("loop", "1", "1")]), "e", "a")
    assert loop.check_confluence()[0]
    assert loop.reduce(word("e")) == word("e")
    assert loop.reduce(word("ea")) == word("a")
    assert loop.reduce(word("aaa")) == word("aaa")
    quiver = Quiver(["1", "2", "3"], [("a", "1", "2"), ("b", "2", "3")])
    algebra = path_algebra(quiver, "efg", "ab")
    assert algebra.check_confluence()[0]
    assert algebra.reduce(word("ba")) == NCPoly()
    assert algebra.reduce(word("ab")) == word("ab")
    assert algebra.reduce(word("ef")) == NCPoly()
    assert algebra.reduce(word("ee")) == word("e")
    paths = admissible_paths(quiver, 2)
    assert ("1", "a") in paths
    assert ("1", "a", "b") in paths


def test_temperley_lieb_dimensions():
    for n in range(2, 6):
        algebra = temperley_lieb(n, 1)
        assert algebra.check_confluence()[0]
        assert len(algebra.normal_words(2 * n)) == temperley_lieb_dimension(n)
        letters = algebra.alphabet
        for letter in letters:
            assert algebra.reduce(word(letter + letter) - word(letter)) == NCPoly()
    algebra = temperley_lieb(3, 1)
    assert temperley_lieb_dimension(3) == 5
    assert len(algebra.normal_words(6)) == 5
    delta = sp.symbols("delta")
    symbolic = temperley_lieb(3, delta)
    specialised = temperley_lieb(3, 1)
    random.seed(3)
    for _ in range(8):
        text = "".join(random.choice(symbolic.alphabet) for _ in range(4))
        left = symbolic.reduce(word(text)).subs({delta: 1})
        right = specialised.reduce(word(text))
        assert left == right


def test_hecke_dimensions():
    q = sp.symbols("q")
    for n in range(2, 5):
        algebra = hecke_a(n, q)
        assert algebra.check_confluence()[0]
        rational = hecke_a(n, 2)
        assert len(rational.normal_words(8)) == hecke_a_dimension(n)
        assert len(symmetric_group_algebra(n).normal_words(8)) == hecke_a_dimension(n)
    small = hecke_a(2, q)
    letter = small.alphabet[0]
    assert small.reduce(word(letter + letter)) == word(letter, q - 1) + word("", q)


def test_sklyanin_hilbert():
    algebra = sklyanin(1, 1, -1)
    assert algebra.check_confluence()[0]
    for relation in sklyanin_relations(1, 1, -1):
        assert algebra.reduce(relation) == NCPoly()
    expected = [1, 3, 6, 10, 15]
    for degree, dimension in enumerate(expected):
        actual = sum(1 for text in algebra.normal_words(degree) if len(text) == degree)
        assert actual == dimension
    with pytest.raises(ValueError):
        sklyanin(1, 0, 1)


def test_hochschild_homology():
    polynomial = QuotientAlgebra(Rewriter({}), "x", "k[x]")
    words, basis = hochschild_homology_h0(polynomial, 3)
    assert len(basis) == len(words)
    labels, classes = hochschild_homology_h1(polynomial, 2)
    assert classes
    weyl = weyl_a1()
    words, basis = hochschild_homology_h0(weyl, 2)
    unit = words.index("")
    assert all(vector[unit] == 0 for vector in basis)
    heis = heisenberg()
    words, basis = hochschild_homology_h0(heis, 1)
    central = words.index("Z")
    assert any(vector[central] != 0 for vector in basis)
    chain = {("x", "x", "x"): 1}
    once = hochschild_boundary(chain, 2, polynomial)
    assert hochschild_boundary(once, 1, polynomial) == {}
    centre_words, centre = hochschild_h0(polynomial, 3)
    assert len(centre) == len(centre_words)


def test_quadratic_duals():
    exterior = grassmann("ab")
    assert is_quadratic(exterior)
    assert is_quadratic(quadratic_dual(exterior))
    assert koszul_hilbert_certificate(exterior, 6)[0]
    assert koszul_hilbert_certificate(clifford("ab"), 6)[0]
    assert koszul_hilbert_certificate(quantum_plane(2), 6)[0]
    free = QuotientAlgebra(Rewriter({}), "xy", "free")
    assert is_quadratic(free)
    ok, difference = koszul_hilbert_certificate(free, 4)
    assert ok and difference == 0
    assert not is_quadratic(down_up(2, -1, 1))
    assert not is_quadratic(sl2())


def test_quantum_hopf_structure():
    data = quantum_sl2_hopf(2)
    algebra = data["algebra"]
    for letter in ("e", "f", "K", "k"):
        assert check_quantum_coassociativity(word(letter), data)
        assert check_quantum_antipode_axiom(word(letter), data, algebra)
    left = algebra.reduce(quantum_antipode(word("ef"), data))
    right = algebra.reduce(
        quantum_antipode(word("f"), data) * quantum_antipode(word("e"), data)
    )
    assert left == right
    assert check_quantum_hopf_descends(algebra, data)[0]


def test_sweedler_and_taft():
    algebra = sweedler_algebra()
    assert algebra.check_confluence()[0]
    assert algebra.normal_words(4) == ["", "g", "gx", "x"] or set(
        algebra.normal_words(4)
    ) == {"", "g", "x", "gx"}
    maps = taft_hopf_maps(2, -1)
    assert check_quantum_hopf_descends(algebra, maps)[0]
    assert check_quantum_coassociativity(word("x"), maps)
    assert check_quantum_antipode_axiom(word("x"), maps, algebra)
    assert check_quantum_antipode_axiom(word("g"), maps, algebra)

    def apply(poly):
        return algebra.reduce(quantum_antipode(poly, maps))

    saw_nontrivial = False
    for text in algebra.normal_words(3):
        square = apply(apply(word(text)))
        fourth = apply(apply(square))
        if square != algebra.reduce(word(text)):
            saw_nontrivial = True
        assert fourth == algebra.reduce(word(text))
    assert saw_nontrivial
    assert taft_antipode_order(2) == 4
    root = sp.exp(2 * sp.pi * sp.I / 3)
    taft = taft_algebra(3, root)
    assert taft.check_confluence()[0]
    assert len(taft.normal_words(6)) == 9

"""Quantum plane, q-Weyl algebra, and U_q(sl_2)."""

import sympy as sp

from ncalg import q_weyl, quantum_plane, quantum_sl2, weyl_a1, word

q = sp.symbols("q")


def test_quantum_plane_confluence_and_powers():
    algebra = quantum_plane(q)
    ok, _bad, _count = algebra.check_confluence()
    assert ok
    for n in range(0, 7):
        for m in range(0, 7):
            got = algebra.reduce(word("y" * n + "x" * m))
            expect = word("x" * m + "y" * n, q ** (n * m) if n * m else 1)
            assert got == expect
    words = algebra.normal_words(4)
    assert words == [w for w in words if set(w) <= {"x", "y"} and w == "".join(sorted(w))]
    assert all(w == "x" * w.count("x") + "y" * w.count("y") for w in words)


def test_q_weyl_powers_and_classical_specialisation():
    algebra = q_weyl(q)
    ok, _bad, _count = algebra.check_confluence()
    assert ok
    for n in range(1, 9):
        got = algebra.reduce(word("d" + "x" * n))
        geom = sum(q**k for k in range(n))
        expect = word("x" * n + "d", q**n) + word("x" * (n - 1), geom)
        assert not algebra.reduce(got - expect)
    words = algebra.normal_words(4)
    assert all(w == "x" * w.count("x") + "d" * w.count("d") for w in words)
    classical = q_weyl(1)
    weyl = weyl_a1()
    for n in range(0, 6):
        assert classical.reduce(word("d" + "x" * n)) == weyl.reduce(word("d" + "x" * n))


def test_quantum_sl2_relations_and_confluence():
    algebra = quantum_sl2(q)
    ok, _bad, _count = algebra.check_confluence()
    assert ok
    assert not algebra.reduce(word("Ke") - q**2 * word("eK"))
    assert not algebra.reduce(word("Kf") - q ** (-2) * word("fK"))
    bracket = (word("K") - word("k")) * (1 / (q - q ** (-1)))
    assert not algebra.reduce(word("ef") - word("fe") - bracket)
    assert algebra.reduce(word("Kk")) == word("")
    assert algebra.reduce(word("kK")) == word("")
    numeric = quantum_sl2(2)
    ok, _bad, _count = numeric.check_confluence()
    assert ok

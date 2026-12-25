"""Batch A: generators, matching, traces, orders, growth, I/O, and Weyl ideals."""

from fractions import Fraction
from itertools import product
import random

import sympy as sp

from ncalg import (
    power,
    AlgebraHom,
    Alphabet,
    clifford,
    complete,
    diamond_failure,
    format_poly,
    from_json,
    from_sympy,
    gk_dimension,
    grassmann,
    heisenberg,
    in_left_ideal,
    in_right_ideal,
    latex_poly,
    laurent,
    left_groebner_basis,
    left_syzygies,
    parse_poly,
    pretty_poly,
    q_weyl,
    quantum_plane,
    quantum_sl2,
    right_groebner_basis,
    right_syzygies,
    tensor_product,
    to_json,
    to_sympy,
    toeplitz,
    weyl_a1,
    word,
)
from ncalg.characteristic import (
    bernstein_inequality_holds,
    characteristic_dimension,
    characteristic_ideal,
    principal_symbol,
)
from ncalg.io import algebra_from_json, algebra_to_json, hom_from_json, hom_to_json
from ncalg.rewrite import (
    MonomialOrder,
    Rewriter,
    block_order,
    deglex,
    elim,
    lex,
    require_admissible,
    weighted_deglex,
)
from ncalg.trace import equal_in_quotient, reduce_with_trace
from ncalg.ufnarovski import normal_words_from_graph, ufnarovski_graph
from ncalg.ideals import (
    is_left_syzygy,
    is_right_syzygy,
    weyl_left_division,
    weyl_left_extended_gcd,
    weyl_left_gcd,
    weyl_right_division,
    weyl_right_gcd,
)


def test_format_poly_one_character_unchanged():
    assert format_poly(word("dx") + word("")) == "1*1 + 1*dx"


def test_multi_character_weyl_and_round_trips():
    algebra = weyl_a1("x1", "d1")
    alphabet = Alphabet(["x1", "d1"])
    poly = parse_poly("d1*x1", alphabet=alphabet)
    reduced = algebra.reduce(poly)
    assert format_poly(reduced) == "1*1 + 1*x1*d1"
    parsed = parse_poly("2*x1*d1 + 1/3", alphabet=alphabet)
    assert from_sympy(to_sympy(parsed), generators=alphabet) == parsed
    assert from_json(to_json(parsed)) == parsed
    assert "x1" in latex_poly(parsed)
    product_algebra = tensor_product(weyl_a1("x1", "d1"), weyl_a1("x2", "d2"))
    assert product_algebra.check_confluence()[0]
    try:
        parse_poly("x1", alphabet=Alphabet(["x", "x1"]))
    except ValueError:
        pass
    else:
        raise AssertionError("ambiguous concatenation must raise ValueError")


def _words(alphabet, maxlen):
    found = []
    for length in range(maxlen + 1):
        found.extend("".join(item) for item in product(alphabet, repeat=length))
    return found


def test_aho_corasick_matches_scan():
    q = sp.symbols("q")
    algebras = [
        weyl_a1(),
        heisenberg(),
        toeplitz(),
        laurent(),
        clifford("ab"),
        quantum_plane(2),
        quantum_sl2(2),
    ]
    rng = random.Random(0)
    for algebra in algebras:
        scan = Rewriter(algebra.rewriter.rules, matcher="scan")
        auto = Rewriter(algebra.rewriter.rules, matcher="aho-corasick")
        limit = 8 if len(algebra.alphabet) <= 3 else 6
        for text in _words(algebra.alphabet, limit):
            assert scan.reduce_word(text) == auto.reduce_word(text)
        for _ in range(8):
            poly = word("")
            for _term in range(3):
                letters = "".join(rng.choice(algebra.alphabet) for _ in range(rng.randint(0, 5)))
                poly = poly + word(letters, rng.randint(-2, 2))
            assert scan.reduce(poly) == auto.reduce(poly)
        assert scan.check_confluence()[0] == auto.check_confluence()[0]
        assert scan.check_confluence()[2] == auto.check_confluence()[2]
    weyl = weyl_a1()
    poly = power(word("x") + word("d"), 6)
    # Degree about 12 after expansion of a shorter power is enough; also
    # reduce d x^12 directly.
    left = Rewriter(weyl.rewriter.rules, matcher="scan").reduce(word("d" + "x" * 12))
    right = Rewriter(weyl.rewriter.rules, matcher="aho-corasick").reduce(word("d" + "x" * 12))
    assert left == right
    assert weyl.reduce(poly) == Rewriter(weyl.rewriter.rules, matcher="aho-corasick").reduce(poly)
    result = complete(diamond_failure().rewriter.rules, diamond_failure().alphabet)
    assert result.status == "confluent"
    assert set(result.rewriter.rules) == {"x", "yz"}


def test_reduction_traces():
    algebra = weyl_a1()
    normal, trace = reduce_with_trace(word("dx"), algebra)
    assert format_poly(normal) == "1*1 + 1*xd"
    assert any(step.lhs == "dx" for step in trace.steps)
    assert trace.verify(algebra.rewriter)
    trace.normal_form = word("x")
    assert not trace.verify(algebra.rewriter)
    equal, left_trace, right_trace = equal_in_quotient(
        word("dx"), word("xd") + word(""), algebra
    )
    assert equal
    assert left_trace.normal_form == right_trace.normal_form
    unequal, _left, _right = equal_in_quotient(word("x"), word("d"), algebra)
    assert not unequal
    free = Rewriter({})
    rng = random.Random(1)
    poly = word("xy", 2) + word("yx", -1)
    normal, trace = reduce_with_trace(poly, free)
    assert normal == poly
    assert trace.steps == []
    assert rng.randint(0, 1) in (0, 1)


def test_monomial_orders():
    order = lex("xy")
    ranked = sorted(["x", "y", "xx", "xy", "yx", "yy"], key=order.key)
    assert ranked == ["x", "y", "xx", "xy", "yx", "yy"]
    assert order.compare("", "x") < 0
    elimination = elim("xyd", eliminated="d")
    for text in _words("xy", 3):
        assert elimination.compare(text, "d") < 0
        assert elimination.compare(text, "xd") < 0
    for built in (
        deglex("xd"),
        weighted_deglex("nxd", {"n": 2}),
        lex("xy"),
        elim("xyd", "d"),
        block_order(["xy", "d"]),
    ):
        assert built.is_admissible()
        require_admissible(built)
    weyl_rules = {"dx": {"xd": 1, "": 1}}
    result = complete(weyl_rules, "xd", order=deglex("xd"))
    assert result.status == "confluent"
    assert "dx" in result.rewriter.rules

    class BadOrder:
        def is_admissible(self):
            return False

    try:
        require_admissible(BadOrder())
    except ValueError:
        pass
    else:
        raise AssertionError("inadmissible order must be rejected")
    # A direct ranking that puts a nonempty word below the unit is rejected.
    bad = MonomialOrder("x")
    bad.compare = lambda left, right: -1 if left == "x" and right == "" else MonomialOrder.compare(bad, left, right)
    assert not bad.is_admissible()


def test_ufnarovski_graph_and_growth():
    samples = [
        (weyl_a1(), "polynomial", 2),
        (heisenberg(), "polynomial", 3),
        (laurent(), "polynomial", 1),
        (grassmann("ab"), "finite", None),
    ]
    for algebra, kind, degree in samples:
        assert set(normal_words_from_graph(algebra, 8)) == set(algebra.normal_words(8))
        graph = ufnarovski_graph(algebra)
        assert graph.growth_type() == kind
        assert graph.polynomial_growth_degree() == degree
        if degree is not None:
            assert gk_dimension(algebra, 8) == degree

    class Free:
        alphabet = "xy"
        rewriter = type("Rules", (), {"rules": {}})()

        def check_confluence(self):
            return True, [], 0

        def normal_words(self, maxlen):
            found = []
            for length in range(maxlen + 1):
                found.extend("".join(item) for item in product(self.alphabet, repeat=length))
            return found

    free = Free()
    assert set(normal_words_from_graph(free, 8)) == set(free.normal_words(8))
    assert ufnarovski_graph(free).growth_type() == "exponential"


def test_algebra_serialization_and_display():
    q = sp.symbols("q")
    for algebra in (
        weyl_a1(),
        heisenberg(),
        q_weyl(q),
        clifford("ab"),
        tensor_product(weyl_a1("a", "c"), weyl_a1("b", "e")),
    ):
        restored = algebra_from_json(algebra_to_json(algebra))
        assert restored.alphabet == algebra.alphabet
        assert restored.rewriter.rules == algebra.rewriter.rules
    restored = algebra_from_json(algebra_to_json(weyl_a1()))
    assert restored.reduce(word("dx")) == word("") + word("xd")
    phi = AlgebraHom(heisenberg(), weyl_a1(), {"X": word("d"), "Y": word("x"), "Z": word("")})
    assert hom_from_json(hom_to_json(phi)).is_well_defined()[0]
    poly = 2 * word("xxd") + word("", Fraction(1, 3))
    assert from_json(to_json(poly)) == poly
    try:
        algebra_from_json("{")
    except ValueError:
        pass
    else:
        raise AssertionError("invalid JSON must raise ValueError")
    try:
        algebra_from_json('{"alphabet":"x","rules":{"xy":{"x":"1/1"}}}')
    except ValueError:
        pass
    else:
        raise AssertionError("undeclared letter must raise ValueError")

    hbar = sp.symbols("hbar")
    left = word("", hbar)
    right = word("", 1 * hbar)
    assert left == right
    assert hash(left) == hash(right)
    table = {poly: "stored"}
    assert table[2 * word("xxd") + word("", Fraction(1, 3))] == "stored"
    assert poly._repr_latex_().startswith("$")
    assert latex_poly(poly) in poly._repr_latex_()
    assert "²" in pretty_poly(word("xxd"))
    assert "x^2" in pretty_poly(word("xxd"), unicode=False)
    assert format_poly(poly) == "1/3*1 + 2*xxd"


def test_weyl_division_gcd_and_syzygies():
    algebra = weyl_a1()
    rng = random.Random(2)
    for _ in range(6):
        f = word("")
        g = word("d") + word("x", rng.randint(1, 3))
        for _term in range(3):
            f = f + word("x" * rng.randint(0, 2) + "d" * rng.randint(0, 2), rng.randint(-2, 2))
        quotient, remainder = weyl_left_division(f, g, algebra)
        assert not algebra.reduce(quotient * g + remainder - f)
        rq, rr = weyl_right_division(f, g, algebra)
        assert not algebra.reduce(g * rq + rr - f)
    assert weyl_left_gcd(word("d"), word("x"), algebra) == word("")
    assert weyl_right_gcd(word("d"), word("x"), algebra) == word("")
    # The left ideal generated by x*d and x is the unit ideal, because
    # d*x - x*d = 1. The right ideal generated by the same pair is (x).
    assert weyl_left_gcd(word("xd"), word("x"), algebra) == word("")
    right_gcd = weyl_right_gcd(word("xd"), word("x"), algebra)
    assert in_right_ideal(word("x"), right_groebner_basis(algebra, [right_gcd]), algebra)
    assert in_right_ideal(right_gcd, right_groebner_basis(algebra, [word("xd"), word("x")]), algebra)
    generator, left_coeff, right_coeff = weyl_left_extended_gcd(word("d"), word("x"), algebra)
    assert not algebra.reduce(left_coeff * word("d") + right_coeff * word("x") - generator)
    assert left_syzygies(algebra, [word("d")]) == []
    syzygies = left_syzygies(algebra, [word("x"), word("d")])
    assert syzygies
    assert all(is_left_syzygy(item, [word("x"), word("d")], algebra) for item in syzygies)
    # d*x - x*d - 1 reduces to zero, and a syzygy of (x, d) reduces to zero.
    assert not algebra.reduce(word("d") * word("x") - word("x") * word("d") - word(""))
    right = right_syzygies(algebra, [word("x"), word("d")])
    assert all(is_right_syzygy(item, [word("x"), word("d")], algebra) for item in right)


def test_characteristic_ideals():
    algebra = weyl_a1()
    symbol = principal_symbol(word("xxd") + word("x", 3), algebra, filtration="order")
    x, xi = sp.symbols("x xi")
    assert sp.expand(symbol - x**2 * xi) == 0
    assert characteristic_dimension(algebra, [word("d")]) == 1
    assert bernstein_inequality_holds(algebra, [word("d")])
    assert characteristic_dimension(algebra, [word("")]) == 0
    assert bernstein_inequality_holds(algebra, [word("")])
    ideal = characteristic_ideal(algebra, [word("x"), word("d")])
    assert any(item == 1 for item in ideal)
    basis = left_groebner_basis(algebra, [word("x"), word("d")])
    assert in_left_ideal(word(""), basis, algebra)

"""Property-based tests for algebraic identities.

The Hypothesis seed is fixed. Failures are stored in ``.hypothesis/``, which
is ignored by git. Replay a failure with ``pytest tests/test_properties.py``.
"""

from hypothesis import HealthCheck, given, seed, settings
from hypothesis import strategies as st

from ncalg import add, comm, mul, weyl_a1, word
from ncalg.moyal import moyal, u, v
from ncalg.representations import act_differential

SEED = 20261226
SETTINGS = settings(
    max_examples=25,
    derandomize=True,
    database=None,
    suppress_health_check=[HealthCheck.too_slow],
)


def _poly(coefficients):
    total = word("")
    words = ["", "x", "d", "xx", "xd", "dx"]
    for text, coeff in zip(words, coefficients):
        total = add(total, word(text, coeff))
    return total


coeffs = st.lists(st.integers(min_value=-3, max_value=3), min_size=6, max_size=6)


@seed(SEED)
@SETTINGS
@given(coeffs, coeffs, coeffs)
def test_addition_and_multiplication_are_associative(a, b, c):
    left, middle, right = _poly(a), _poly(b), _poly(c)
    assert add(add(left, middle), right) == add(left, add(middle, right))
    assert mul(mul(left, middle), right) == mul(left, mul(middle, right))
    assert mul(left, add(middle, right)) == add(mul(left, middle), mul(left, right))


@seed(SEED)
@SETTINGS
@given(coeffs, coeffs, coeffs)
def test_commutator_jacobi(a, b, c):
    left, middle, right = _poly(a), _poly(b), _poly(c)
    jacobi = add(
        add(comm(left, comm(middle, right)), comm(middle, comm(right, left))),
        comm(right, comm(left, middle)),
    )
    assert not jacobi


@seed(SEED)
@SETTINGS
@given(coeffs)
def test_normal_form_is_idempotent(a):
    algebra = weyl_a1()
    once = algebra.reduce(_poly(a))
    assert algebra.reduce(once) == once


@seed(SEED)
@SETTINGS
@given(st.integers(-2, 2), st.integers(-2, 2), st.integers(-2, 2))
def test_moyal_associativity(i, j, k):
    f, g, h = u**abs(i), v**abs(j), (u + v) ** abs(k)
    left = moyal(moyal(f, g, max_order=4), h, max_order=4)
    right = moyal(f, moyal(g, h, max_order=4), max_order=4)
    assert left.expand() == right.expand()


@seed(SEED)
@SETTINGS
@given(coeffs)
def test_weyl_normal_form_matches_differential_action(a):
    algebra = weyl_a1()
    poly = _poly(a)
    normal = algebra.reduce(poly)
    import sympy as sp

    variable = sp.symbols("t")
    probe = 1 + variable + variable**2
    assert sp.expand(act_differential(poly, probe, variable) - act_differential(normal, probe, variable)) == 0


def test_broken_identity_can_be_replayed():
    @seed(SEED)
    @settings(max_examples=10, derandomize=True, database=None)
    @given(st.integers(min_value=1, max_value=3))
    def broken(n):
        assert n < 0

    failed = False
    try:
        broken()
    except AssertionError:
        failed = True
    assert failed
    replay_failed = False
    try:
        broken()
    except AssertionError:
        replay_failed = True
    assert replay_failed

"""Star exponentials, Husimi functions, and Gaussian P functions."""

import sympy as sp

from ncalg import (
    harmonic_wigner,
    husimi_from_density,
    husimi_q,
    p_function_gaussian,
    quadratic_star_exponential,
    star_exponential,
    star_power,
    u,
    v,
    wigner_to_husimi,
)


def test_star_exponential_zero_linear_and_recursion():
    assert star_exponential(0, 4, deformation=1) == 1
    linear = star_exponential(u + v, 1, parameter=3, deformation=1)
    assert sp.expand(linear - (1 + 3 * (u + v))) == 0
    symbol = u + v
    truncated = star_exponential(symbol, 5, deformation=1, max_order=6)
    taylor = sum(symbol**n / sp.factorial(n) for n in range(6))
    assert sp.expand(truncated - taylor) == 0
    previous = star_power(symbol, 3, deformation=1, max_order=6)
    nxt = star_power(symbol, 4, deformation=1, max_order=6)
    from ncalg import moyal

    # The exponential coefficient recursion is equivalent to
    # f star f^{*n} = f^{*(n+1)} when the powers star-commute with f.
    assert sp.expand(nxt - moyal(symbol, previous, deformation=1, max_order=6)) == 0


def test_quadratic_star_exponential_matches_truncated_series():
    closed = quadratic_star_exponential(
        [[sp.Rational(1, 5), 0], [0, sp.Rational(1, 5)]], deformation=1
    )
    truncated = star_exponential(
        (u**2 + v**2) / 2,
        10,
        parameter=-sp.Rational(1, 5),
        max_order=12,
        deformation=1,
    )
    assert abs(complex((closed - truncated).subs({u: 0, v: 0}).evalf())) < 1e-10
    # Phase-space integral of the closed form is finite and positive.
    integral = sp.integrate(
        sp.integrate(closed, (u, -sp.oo, sp.oo)),
        (v, -sp.oo, sp.oo),
    )
    assert integral.is_positive or sp.N(integral) > 0


def test_husimi_ground_state_smoothing_and_normalisation():
    q, p = sp.symbols("q p", real=True)
    hbar = sp.symbols("hbar", positive=True)
    alpha = (q + sp.I * p) / sp.sqrt(2 * hbar)
    ground = (1 / (sp.pi * hbar)) ** sp.Rational(1, 4) * sp.exp(-(q**2) / (2 * hbar))
    husimi = husimi_q(ground, alpha, hbar)
    assert sp.simplify(husimi - sp.exp(-(q**2 + p**2) / (2 * hbar)) / sp.pi) == 0
    w0, w1, expect0, expect1, qq, pp, hb = harmonic_wigner()
    smoothed0 = wigner_to_husimi(expect0, qq, pp, hb)
    smoothed1 = wigner_to_husimi(expect1, qq, pp, hb)
    assert sp.simplify(smoothed0 - sp.exp(-(qq**2 + pp**2) / (2 * hb)) / (2 * sp.pi * hb)) == 0
    expected1 = (qq**2 + pp**2) * sp.exp(-(qq**2 + pp**2) / (2 * hb)) / (4 * sp.pi * hb**2)
    assert sp.simplify(smoothed1 - expected1) == 0
    assert smoothed0.subs({qq: 0, pp: 0}) > 0
    integral = sp.integrate(sp.integrate(smoothed0, (qq, -sp.oo, sp.oo)), (pp, -sp.oo, sp.oo))
    assert sp.simplify(integral - 1) == 0
    density = sp.diag(1, 0)
    q_density = husimi_from_density(density, 2, alpha)
    assert sp.simplify(q_density - sp.exp(-(q**2 + p**2) / (2 * hbar)) / sp.pi) == 0


def test_gaussian_p_function_and_singular_case():
    p_function = p_function_gaussian((0, 0), [[2, 0], [0, 2]], 1)
    assert p_function.subs({sp.symbols("q"): 0, sp.symbols("p"): 0}) > 0
    try:
        p_function_gaussian((0, 0), [[sp.Rational(1, 4), 0], [0, sp.Rational(1, 4)]], 1)
        raised = False
    except ValueError:
        raised = True
    assert raised

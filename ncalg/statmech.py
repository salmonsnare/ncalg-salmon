"""Statistical mechanics and stochastic mechanics.

Vacuum moments of the shift, the semicircle law, birth-death generators,
von Neumann and Umegaki entropy, Ohya mutual entropy, finite-dimensional KMS
states, the amplitude-damping generator, Wigner functions, and the free
Gaussian wave packet.
"""

from __future__ import annotations

import math

import numpy as np
import sympy as sp

from ncalg.representations import expm


def catalan(n):
    """Catalan number ``C_n = binom(2n, n) / (n + 1)``.

    Parameters
    ----------
    n : int
        Nonnegative index.

    Returns
    -------
    sympy.Integer
        Exact value. Even vacuum moments of ``S + S*`` equal these numbers.
    """
    return sp.binomial(2 * n, n) / (n + 1)


def catalan_int(n):
    """Catalan number as a Python int.

    Parameters
    ----------
    n : int
        Nonnegative index.

    Returns
    -------
    int
    """
    return math.comb(2 * n, n) // (n + 1)


def vacuum_moment(steps):
    """Amplitude of ``(S + S*)^{steps}`` on the vacuum.

    ``S`` raises the index and ``S*`` lowers it, killing 0. Even moments are
    Catalan numbers and odd moments vanish.

    Parameters
    ----------
    steps : int
        Number of steps.

    Returns
    -------
    sympy.Integer
        Amplitude at site 0.
    """
    state = {0: sp.Integer(1)}
    for _ in range(steps):
        nxt = {}
        for k, amp in state.items():
            nxt[k + 1] = nxt.get(k + 1, 0) + amp
            if k >= 1:
                nxt[k - 1] = nxt.get(k - 1, 0) + amp
        state = nxt
    return state.get(0, 0)


def semicircle_moment(n):
    """Moment ``integral_{-2}^{2} x^{2n} sqrt(4-x^2) dx / (2 pi)``.

    For the semicircle of radius 2 this equals the Catalan number ``C_n``.

    Parameters
    ----------
    n : int
        Half the moment order.

    Returns
    -------
    sympy.Expr
        Exact moment.
    """
    x = sp.symbols("x")
    moment = sp.integrate(x ** (2 * n) * sp.sqrt(4 - x**2), (x, -2, 2)) / (2 * sp.pi)
    return sp.simplify(moment)


def birth_death_matrices(dimension, lam=None, mu=None):
    """Doi–Peliti birth-death generator and the master-equation matrix.

    ``L = lam (a† - 1) a† a + mu (1 - a†) a`` with ``a |n> = n |n-1>`` and
    ``a† |n> = |n+1>``, truncated at ``dimension``. Away from the cutoff,
    ``L`` agrees with the master matrix.

    Parameters
    ----------
    dimension : int
        Matrix size.
    lam, mu : sympy expression, optional
        Rates. Default symbols ``lam`` and ``mu``, taken positive.

    Returns
    -------
    L, M : sympy.Matrix
        Generator and master matrix.
    lam, mu : sympy.Expr
        The rates actually used.
    """
    if lam is None or mu is None:
        lam, mu = sp.symbols("lam mu", positive=True)
    a = sp.zeros(dimension)
    ad = sp.zeros(dimension)
    for n in range(dimension):
        if n >= 1:
            a[n - 1, n] = n
        if n + 1 < dimension:
            ad[n + 1, n] = 1
    eye = sp.eye(dimension)
    generator = lam * (ad - eye) * ad * a + mu * (eye - ad) * a
    master = sp.zeros(dimension)
    for n in range(dimension):
        master[n, n] += -(lam + mu) * n
        if n >= 1:
            master[n, n - 1] += lam * (n - 1)
        if n + 1 < dimension:
            master[n, n + 1] += mu * (n + 1)
    return generator, master, lam, mu


def birth_death_on_monomial(n, variable, lam, mu):
    """``(lam x (x - 1) + mu (1 - x)) d/dx`` applied to ``x^n``.

    Parameters
    ----------
    n : int
        Degree. The result is 0 when ``n`` is 0.
    variable : sympy symbol
        Coordinate.
    lam, mu : sympy expression
        Rates.

    Returns
    -------
    sympy.Expr
    """
    if n == 0:
        return 0
    coef = lam * variable * (variable - 1) + mu * (1 - variable)
    return sp.expand(coef * n * variable ** (n - 1))


def birth_death_on_basis(n, lam, mu):
    """``L |n> = lam n (|n+1> - |n>) + mu n (|n-1> - |n>)`` as a polynomial.

    Parameters
    ----------
    n : int
        Number-basis index.
    lam, mu : sympy expression
        Rates.

    Returns
    -------
    dict of int to sympy.Expr
        ``degree -> coefficient``. Empty when ``n`` is 0.
    """
    if n == 0:
        return {}
    terms = {n + 1: lam * n, n: -lam * n - mu * n}
    terms[n - 1] = terms.get(n - 1, 0) + mu * n
    return terms


def von_neumann_diag(probabilities):
    """Entropy ``-sum p log p`` of a diagonal state.

    The logarithm is natural. A zero probability is skipped.

    Parameters
    ----------
    probabilities : sequence of sympy expression
        Nonnegative eigenvalues.

    Returns
    -------
    sympy.Expr
    """
    entropy = 0
    for p in probabilities:
        if p != 0:
            entropy -= p * sp.log(p)
    return sp.simplify(entropy)


def umegaki_diag(state, reference):
    """Umegaki relative entropy ``sum a log(a/b)`` of two diagonal states.

    On diagonal states this is the classical Kullback–Leibler divergence.

    Parameters
    ----------
    state, reference : sequence of sympy expression
        Eigenvalues, in the same basis.

    Returns
    -------
    sympy.Expr
    """
    total = 0
    for a, b in zip(state, reference):
        if a != 0:
            total += a * sp.log(a / b)
    return sp.simplify(total)


def binary_entropy(prob):
    """Binary entropy ``-p log p - (1-p) log(1-p)``, or 0 at an endpoint.

    Parameters
    ----------
    prob : sympy expression
        Probability in ``[0, 1]``.

    Returns
    -------
    sympy.Expr
    """
    if prob == 0 or prob == 1:
        return 0
    return sp.simplify(-prob * sp.log(prob) - (1 - prob) * sp.log(1 - prob))


def binary_symmetric_mutual(prob, flip):
    """Classical mutual information of a binary symmetric channel.

    Input bias ``prob``, flip probability ``flip``. The output bias is
    ``r = (1-flip) prob + flip (1-prob)``, and the mutual information is
    ``H(r) - H(flip)``.

    Parameters
    ----------
    prob, flip : sympy expression
        Input bias and crossover probability.

    Returns
    -------
    sympy.Expr
    """
    r = (1 - flip) * prob + flip * (1 - prob)
    return sp.simplify(binary_entropy(r) - binary_entropy(flip))


def ohya_binary(prob, flip):
    """Ohya mutual entropy of a diagonal state through a binary symmetric channel.

    When the spectral decomposition is the computational basis, this equals
    the classical mutual information.

    Parameters
    ----------
    prob, flip : sympy expression
        Input bias and crossover probability.

    Returns
    -------
    sympy.Expr
    """
    r = (1 - flip) * prob + flip * (1 - prob)

    def rel(out, ref):
        return out[0] * sp.log(out[0] / ref[0]) + out[1] * sp.log(out[1] / ref[1])

    return sp.simplify(
        prob * rel([(1 - flip), flip], [r, 1 - r]) + (1 - prob) * rel([flip, (1 - flip)], [r, 1 - r])
    )


def kms_difference(hamiltonian, left, right, beta):
    """``Tr(rho A alpha(B)) - Tr(rho B A)`` for the Gibbs state ``rho``.

    ``alpha(B) = exp(-beta H) B exp(beta H)``. The difference is zero when
    the KMS condition holds.

    Parameters
    ----------
    hamiltonian, left, right : sympy.Matrix
        Hamiltonian and the two observables.
    beta : sympy expression
        Inverse temperature.

    Returns
    -------
    sympy.Expr
    """
    rho = sp.simplify(sp.exp(-beta * hamiltonian) / sp.trace(sp.exp(-beta * hamiltonian)))
    evolved = sp.simplify(sp.exp(-beta * hamiltonian) * right * sp.exp(beta * hamiltonian))
    lhs = sp.simplify(sp.trace(rho * left * evolved))
    rhs = sp.simplify(sp.trace(rho * right * left))
    return sp.simplify(lhs - rhs)


def amplitude_damping_generator(density, gamma):
    """Lindblad generator of amplitude damping. The excited state is first.

    ``L(rho) = gamma (sm rho sm† - 1/2 {sm† sm, rho})`` with ``sm = |g><e|``.

    Parameters
    ----------
    density : sympy.Matrix
        2 by 2 density matrix. Index 0 is the excited state.
    gamma : sympy expression
        Decay rate.

    Returns
    -------
    sympy.Expr
    """
    sm = sp.Matrix([[0, 0], [1, 0]])
    number = sm.H * sm
    return sp.simplify(
        gamma * (sm * density * sm.H - sp.Rational(1, 2) * (number * density + density * number))
    )


def amplitude_damping_kraus_derivative(density, gamma):
    """Derivative at time 0 of the amplitude-damping channel, minus the generator.

    ``E0 = diag(exp(-gamma t/2), 1)`` and the jump contributes
    ``(1 - exp(-gamma t)) rho_{00} |g><g|``. The difference is zero when the
    derivative equals :func:`amplitude_damping_generator`.

    Parameters
    ----------
    density : sympy.Matrix
        State at which the derivative is taken.
    gamma : sympy expression
        Rate.

    Returns
    -------
    sympy.Matrix
    """
    t = sp.symbols("t", real=True)
    e0 = sp.Matrix([[sp.exp(-gamma * t / 2), 0], [0, 1]])
    pt = 1 - sp.exp(-gamma * t)
    jump = pt * density[0, 0] * sp.Matrix([[0, 0], [0, 1]])
    channel = sp.simplify(e0 * density * e0 + jump)
    deriv = sp.simplify(sp.diff(channel, t).subs(t, 0))
    return sp.simplify(deriv - amplitude_damping_generator(density, gamma))


def rotation_exponential(angle):
    """``exp(t [[0, -1], [1, 0]])`` minus the plane rotation by ``t``.

    Parameters
    ----------
    angle : sympy expression
        The scalar ``t``.

    Returns
    -------
    sympy.Matrix
        The zero matrix when the closed form holds.
    """
    generator = sp.Matrix([[0, -1], [1, 0]])
    closed = sp.Matrix([[sp.cos(angle), -sp.sin(angle)], [sp.sin(angle), sp.cos(angle)]])
    return sp.simplify(sp.exp(angle * generator).rewrite(sp.cos) - closed)


def wigner(psi, q, p, y, deformation):
    """Wigner function of a wavefunction of ``q``.

    ``W(q, p) = 1/(pi hbar) integral conjugate(psi(q+y)) psi(q-y)
    exp(2 I p y / hbar) dy``.

    Parameters
    ----------
    psi : sympy expression
        Wavefunction of ``q``.
    q, p, y : sympy symbol
        Position, momentum, and the integration variable.
    deformation : sympy expression
        Positive ``hbar``.

    Returns
    -------
    sympy.Expr
    """
    integrand = (
        sp.conjugate(psi.subs(q, q + y))
        * psi.subs(q, q - y)
        * sp.exp(2 * sp.I * p * y / deformation)
    )
    return sp.simplify(sp.integrate(sp.expand(integrand), (y, -sp.oo, sp.oo)) / (sp.pi * deformation))


def harmonic_wigner():
    """Wigner functions of the oscillator ground state and the first excited state.

    Returns
    -------
    W0, W1, W0_expect, W1_expect : sympy.Expr
        Computed transforms and the closed forms.
    q, p, hb : sympy.Symbol
        Position, momentum, and ``hbar``.
    """
    q, p, y = sp.symbols("q p y", real=True)
    hb = sp.symbols("hbar", positive=True)
    psi0 = (1 / (sp.pi * hb)) ** sp.Rational(1, 4) * sp.exp(-(q**2) / (2 * hb))
    psi1 = sp.sqrt(2 / hb) * q * psi0
    w0 = wigner(psi0, q, p, y, hb)
    w1 = wigner(psi1, q, p, y, hb)
    w0_expect = (1 / (sp.pi * hb)) * sp.exp(-(q**2 + p**2) / hb)
    w1_expect = (2 * (q**2 + p**2) - hb) * sp.exp(-(q**2 + p**2) / hb) / (sp.pi * hb**2)
    return w0, w1, w0_expect, w1_expect, q, p, hb


def free_gaussian():
    """Free Gaussian packet ``(a/pi)^{1/4} beta^{-1/2} exp(-x^2 / (2 beta))``.

    ``beta = a + I hbar t / m``.

    Returns
    -------
    psi : sympy.Expr
    m, a, t, x, hb : sympy.Symbol
    """
    m, a = sp.symbols("m a", positive=True)
    t, x = sp.symbols("t x", real=True)
    hb = sp.symbols("hbar", positive=True)
    beta = a + sp.I * hb * t / m
    psi = (a / sp.pi) ** sp.Rational(1, 4) * beta ** (-sp.Rational(1, 2)) * sp.exp(-(x**2) / (2 * beta))
    return psi, m, a, t, x, hb


def schrodinger_residual(t_value, x_value):
    """Absolute residual of the free Schrödinger equation at one point.

    Mass, ``hbar``, and the width are 1.

    Parameters
    ----------
    t_value, x_value : number
        Point ``(t, x)``.

    Returns
    -------
    float
    """
    psi, m, width, t, x, hb = free_gaussian()
    point = {m: 1, hb: 1, width: 1, t: t_value, x: x_value}
    left = sp.N((sp.I * hb * sp.diff(psi, t)).subs(point), 30)
    right = sp.N((-(hb**2) / (2 * m) * sp.diff(psi, x, 2)).subs(point), 30)
    return abs(left - right)


def nelson_residuals(t_value, x_value):
    """Residuals of the continuity equation and the quantum Hamilton–Jacobi equation.

    The phase is ``hbar * Im log psi`` and the quantum potential is
    ``-(hbar^2 / 2m) (sqrt(rho))'' / sqrt(rho)``. Mass, ``hbar``, and the
    width are 1.

    Parameters
    ----------
    t_value, x_value : number
        Point ``(t, x)``.

    Returns
    -------
    tuple of float
        ``(continuity residual, Hamilton–Jacobi residual)``.
    """
    psi, m, width, t, x, hb = free_gaussian()
    point = {m: 1, hb: 1, width: 1, t: t_value, x: x_value}

    def ev(expr):
        return complex(sp.N(expr.subs(point), 30))

    rho = sp.simplify(psi * sp.conjugate(psi))
    phase = hb * sp.im(sp.log(psi))
    velocity = sp.diff(phase, x) / m
    continuity = sp.diff(rho, t) + sp.diff(rho * velocity, x)
    sqrt_rho = sp.sqrt(rho)
    quantum_potential = -(hb**2) / (2 * m) * sp.diff(sqrt_rho, x, 2) / sqrt_rho
    jacobi = sp.diff(phase, t) + sp.diff(phase, x) ** 2 / (2 * m) + quantum_potential
    return abs(ev(continuity)), abs(ev(jacobi))


def ground_uncertainty(deformation=1.7):
    """``sqrt(<x^2><p^2>)`` for the oscillator ground state.

    The two-dimensional corner is exact because ``a|0> = 0``. The product
    equals ``hbar/2``.

    Parameters
    ----------
    deformation : float, optional
        ``hbar``. Default ``1.7``.

    Returns
    -------
    tuple of float
        ``(product of deviations, hbar/2)``.
    """
    lowering = np.zeros((2, 2), dtype=complex)
    lowering[0, 1] = 1.0
    raising = lowering.conj().T
    position = np.sqrt(deformation / 2) * (lowering + raising)
    momentum = -1j * np.sqrt(deformation / 2) * (lowering - raising)
    vacuum = np.array([1.0, 0.0], dtype=complex)
    dx2 = np.vdot(vacuum, position @ position @ vacuum).real
    dp2 = np.vdot(vacuum, momentum @ momentum @ vacuum).real
    return float(np.sqrt(dx2 * dp2)), float(deformation / 2)


def oscillator_kms(dimension, frequency, beta):
    """Truncated oscillator Gibbs state and the KMS identity for ``a`` and ``a†``.

    The Hamiltonian is diagonal with entries ``frequency * n``. Also returns
    the infinite-mode occupation ``1/(exp(beta * frequency) - 1)``.

    Parameters
    ----------
    dimension : int
        Number of levels kept, starting at 0.
    frequency, beta : float
        Oscillator frequency and inverse temperature.

    Returns
    -------
    lhs, rhs, nbar : float
        ``phi(a alpha(a†))``, ``phi(a† a)``, and the infinite-mode occupation.
    """
    energies = frequency * np.arange(dimension)
    weights = np.exp(-beta * energies)
    weights = weights / weights.sum()
    rho = np.diag(weights)
    lowering = np.diag(np.sqrt(np.arange(1, dimension)), 1)
    raising = lowering.T
    phase = np.diag(np.exp(-beta * energies))
    phase_up = np.diag(np.exp(beta * energies))
    evolved = phase @ raising @ phase_up
    lhs = np.trace(rho @ lowering @ evolved)
    rhs = np.trace(rho @ raising @ lowering)
    nbar = 1 / (np.exp(beta * frequency) - 1)
    return lhs, rhs, nbar


def amplitude_damping_choi(gamma, time):
    """Eigenvalues of the Choi matrix of amplitude damping.

    The excited state is the first basis vector. The jump probability is
    ``1 - exp(-gamma * time)``. Nonnegative eigenvalues mean the channel is
    completely positive.

    Parameters
    ----------
    gamma, time : float
        Rate and time.

    Returns
    -------
    numpy.ndarray
        Real eigenvalues, ascending.
    """
    prob = 1 - np.exp(-gamma * time)
    e0 = np.array([[np.exp(-gamma * time / 2), 0], [0, 1]], dtype=complex)
    e1 = np.array([[0, 0], [np.sqrt(prob), 0]], dtype=complex)

    def channel(rho):
        return e0 @ rho @ e0.conj().T + e1 @ rho @ e1.conj().T

    choi = np.zeros((4, 4), dtype=complex)
    for i in range(2):
        for j in range(2):
            matrix_unit = np.zeros((2, 2), dtype=complex)
            matrix_unit[i, j] = 1
            choi[2 * i : 2 * i + 2, 2 * j : 2 * j + 2] = channel(matrix_unit)
    return np.linalg.eigvalsh(choi)


def ohya_binary_matrix(prob, flip):
    """Ohya mutual entropy from diagonal matrices, and the classical value.

    Both matrices are diagonal, so the relative entropy is the
    Kullback–Leibler divergence of the diagonals.

    Parameters
    ----------
    prob, flip : float
        Input bias and crossover probability.

    Returns
    -------
    tuple of float
        ``(Ohya value, classical mutual information)``.
    """
    e0 = np.diag([1.0, 0.0])
    e1 = np.diag([0.0, 1.0])

    def channel(matrix):
        d0 = matrix[0, 0]
        d1 = matrix[1, 1]
        return np.diag([(1 - flip) * d0 + flip * d1, flip * d0 + (1 - flip) * d1])

    rho = np.diag([prob, 1 - prob])
    sigma_e = prob * np.kron(e0, channel(e0)) + (1 - prob) * np.kron(e1, channel(e1))
    sigma_0 = np.kron(rho, channel(rho))
    total = 0.0
    for a, b in zip(np.diag(sigma_e).real, np.diag(sigma_0).real):
        if a > 1e-15:
            total += a * np.log(a / b)
    r = (1 - flip) * prob + flip * (1 - prob)

    def h2(z):
        if z <= 0 or z >= 1:
            return 0.0
        return -z * np.log(z) - (1 - z) * np.log(1 - z)

    return total, h2(r) - h2(flip)


def lindblad_superoperator(hamiltonian, operators, rates):
    """Column-stacked Liouvillian of ``-i[H, rho] + sum rate_k L_k``.

    Vectorisation is Fortran order, so ``vec(A X B) = (B^T ⊗ A) vec(X)``.
    A negative rate is a control that leaves the completely positive cone.

    Parameters
    ----------
    hamiltonian : numpy.ndarray
        Hamiltonian.
    operators : sequence of numpy.ndarray
        Jump operators.
    rates : sequence of float
        Rates.

    Returns
    -------
    numpy.ndarray
        Superoperator. Shape ``(4, 4)`` when the matrices are 2 by 2.
    """
    dim = hamiltonian.shape[0]
    eye = np.eye(dim)
    superoperator = -1j * (np.kron(eye, hamiltonian) - np.kron(hamiltonian.T, eye))
    for jump, rate in zip(operators, rates):
        ld = jump.conj().T @ jump
        superoperator = superoperator + rate * (
            np.kron(jump.conj(), jump) - 0.5 * np.kron(eye, ld) - 0.5 * np.kron(ld.T, eye)
        )
    return superoperator


def choi_from_superoperator(superoperator, dim=2):
    """Choi matrix of a superoperator stored in Fortran vectorisation.

    Parameters
    ----------
    superoperator : numpy.ndarray
        Shape ``(dim**2, dim**2)``.
    dim : int, optional
        Matrix size. Default 2.

    Returns
    -------
    numpy.ndarray
    """
    choi = np.zeros((dim * dim, dim * dim), dtype=complex)
    for i in range(dim):
        for j in range(dim):
            matrix_unit = np.zeros((dim, dim), dtype=complex)
            matrix_unit[i, j] = 1
            image = (superoperator @ matrix_unit.reshape(-1, order="F")).reshape(dim, dim, order="F")
            choi += np.kron(matrix_unit, image)
    return choi


def gibbs_state(hamiltonian, beta):
    """Density matrix ``exp(-beta H) / Tr exp(-beta H)``.

    Parameters
    ----------
    hamiltonian : numpy.ndarray
        Hermitian Hamiltonian.
    beta : float
        Inverse temperature.

    Returns
    -------
    numpy.ndarray
    """
    rho = expm(-beta * np.asarray(hamiltonian, dtype=complex))
    return rho / np.trace(rho)


def modular_automorphism(hamiltonian, observable, beta):
    """``exp(-beta H) B exp(beta H)``.

    Parameters
    ----------
    hamiltonian, observable : numpy.ndarray
        Hamiltonian and observable.
    beta : float
        Inverse temperature.

    Returns
    -------
    numpy.ndarray
    """
    h = np.asarray(hamiltonian, dtype=complex)
    return expm(-beta * h) @ observable @ expm(beta * h)


def relative_entropy_matrices(state, reference):
    """Umegaki relative entropy ``Tr rho log rho - Tr rho log sigma``.

    ``reference`` is assumed positive definite.

    Parameters
    ----------
    state, reference : numpy.ndarray
        Density matrices.

    Returns
    -------
    float
    """
    wr, vr = np.linalg.eigh(state)
    ws, vs = np.linalg.eigh(reference)
    log_state = vr @ np.diag(np.where(wr > 1e-15, np.log(np.where(wr > 1e-15, wr, 1)), 0)) @ vr.conj().T
    log_ref = vs @ np.diag(np.log(ws)) @ vs.conj().T
    return float(np.real(np.trace(state @ log_state) - np.trace(state @ log_ref)))


def moyal_constant_term(f, g, deformation, left, right, max_order):
    """Constant term of a truncated Moyal product.

    Parameters
    ----------
    f, g : sympy expression
        Polynomials.
    deformation : sympy expression
        ``hbar``.
    left, right : sympy symbol
        Coordinates.
    max_order : int
        Highest bidifferential order.

    Returns
    -------
    sympy.Expr
    """
    alpha = -sp.I * deformation / 2
    beta = sp.I * deformation / 2
    acc = 0
    for n in range(max_order + 1):
        for k in range(n + 1):
            fd = sp.diff(f, left, n - k, right, k)
            gd = sp.diff(g, right, n - k, left, k)
            term = alpha ** (n - k) * beta**k * sp.binomial(n, k) / sp.factorial(n) * fd * gd
            acc += sp.simplify(term.subs({left: 0, right: 0}))
    return sp.expand(acc)


def _phase_alpha(q, p, deformation):
    return (q + sp.I * p) / sp.sqrt(2 * deformation)


def husimi_q(psi, alpha, deformation) -> sp.Expr:
    """Husimi function ``Q(alpha) = |<alpha|psi>|^2 / pi``.

    The convention is ``alpha = (q + I p) / sqrt(2 * deformation)``. For a
    wavefunction, the overlap is computed from the coherent-state kernel.

    Parameters
    ----------
    psi : sympy expression
        Wavefunction of the position variable ``q``, or a callable.
    alpha : sympy expression
        Coherent-state label.
    deformation : sympy expression
        ``hbar``.

    Returns
    -------
    sympy.Expr
    """
    wave = sp.sympify(psi)
    deformation = sp.sympify(deformation)
    # free_symbols is unordered, so the position cannot be "the first symbol".
    # The deformation parameter stays fixed; the remaining symbol is the
    # integration variable, preferring one named q.
    candidates = [
        symbol
        for symbol in wave.free_symbols
        if symbol != deformation and symbol not in deformation.free_symbols
    ]
    named = [symbol for symbol in candidates if symbol.name == "q"]
    if named:
        position = named[0]
    elif candidates:
        position = sorted(candidates, key=lambda symbol: symbol.name)[0]
    else:
        position = sp.symbols("q", real=True)
    dummy = sp.symbols("q_husimi", real=True)
    wave = wave.subs(position, dummy)
    # Coherent state with alpha = (q0 + I p0) / sqrt(2 hbar), mass and
    # frequency equal to 1. The label alpha is independent of the
    # integration variable.
    displacement = sp.sqrt(2 * deformation) * sp.re(alpha)
    momentum = sp.sqrt(2 * deformation) * sp.im(alpha)
    coherent = (
        (1 / (sp.pi * deformation)) ** sp.Rational(1, 4)
        * sp.exp(-((dummy - displacement) ** 2) / (2 * deformation))
        * sp.exp(sp.I * momentum * dummy / deformation)
    )
    overlap = sp.integrate(
        sp.conjugate(coherent) * wave, (dummy, -sp.oo, sp.oo)
    )
    return sp.simplify(overlap * sp.conjugate(overlap) / sp.pi)


def wigner_to_husimi(w, q, p, deformation) -> sp.Expr:
    """Smooth a Wigner function to a Husimi function.

    The smoothing is a Gaussian convolution with variance ``deformation / 2``
    in each of ``q`` and ``p``. The result is the Husimi density with respect
    to ``dq dp``. With ``alpha = (q + I p) / sqrt(2 * deformation)``, this
    density equals ``Q(alpha) / (2 * deformation)``.

    Parameters
    ----------
    w : sympy expression
        Wigner function of ``q`` and ``p``.
    q, p : sympy symbol
        Phase-space coordinates.
    deformation : sympy expression
        ``hbar``.

    Returns
    -------
    sympy.Expr
    """
    qs, ps = sp.symbols("qs ps", real=True)
    variance = deformation / 2
    kernel = sp.exp(-((q - qs) ** 2 + (p - ps) ** 2) / (2 * variance)) / (2 * sp.pi * variance)
    smoothed = sp.integrate(
        sp.integrate(w.subs({q: qs, p: ps}) * kernel, (qs, -sp.oo, sp.oo)),
        (ps, -sp.oo, sp.oo),
    )
    return sp.simplify(smoothed)


def husimi_from_density(rho, dimension, alpha) -> sp.Expr:
    """Husimi function of a truncated number-basis density matrix.

    ``Q(alpha) = <alpha| rho |alpha> / pi``, with the coherent state expanded
    in the number basis and truncated at ``dimension``.

    Parameters
    ----------
    rho : matrix
        Density matrix.
    dimension : int
        Truncation.
    alpha : sympy expression
        Coherent-state label.

    Returns
    -------
    sympy.Expr
    """
    coeffs = [
        sp.exp(-sp.Abs(alpha) ** 2 / 2) * alpha**n / sp.sqrt(sp.factorial(n))
        for n in range(dimension)
    ]
    total = 0
    matrix = sp.Matrix(rho)
    for i in range(dimension):
        for j in range(dimension):
            total += sp.conjugate(coeffs[i]) * matrix[i, j] * coeffs[j]
    return sp.simplify(total / sp.pi)


def p_function_gaussian(mean, covariance, deformation) -> sp.Expr:
    """Glauber–Sudarshan P function of a Gaussian state, when it is a function.

    The Wigner covariance is reduced by ``deformation / 2`` in each quadrature.
    If the resulting covariance is not positive definite, the P function is
    not an ordinary function and ``ValueError`` is raised.

    Parameters
    ----------
    mean : sequence
        Mean ``(q, p)``.
    covariance : sequence of sequence
        Wigner covariance matrix.
    deformation : sympy expression
        ``hbar``.

    Returns
    -------
    sympy.Expr
        P as a function of symbols ``q`` and ``p``.
    """
    q, p = sp.symbols("q p", real=True)
    cov = sp.Matrix(covariance)
    reduced = cov - sp.eye(2) * deformation / 2
    if reduced.det() <= 0 or reduced[0, 0] <= 0:
        raise ValueError("P function is not an ordinary function for this covariance")
    delta = sp.Matrix([q - mean[0], p - mean[1]])
    quadratic = (delta.T * reduced.inv() * delta)[0]
    norm = 2 * sp.pi * sp.sqrt(reduced.det())
    return sp.simplify(sp.exp(-quadratic / 2) / norm)


def _as_matrix(matrix):
    return np.array(matrix, dtype=complex)


class KrausChannel:
    """Quantum channel in Kraus form, or a linear map given by a callable.

    Parameters
    ----------
    operators : sequence of numpy.ndarray or callable
        Kraus operators ``E_k``. A callable is applied directly to a density
        matrix; complete positivity is then read from the Choi matrix.
    """

    def __init__(self, operators):
        if callable(operators):
            self.operators = None
            self._map = operators
            probe = operators(np.eye(2, dtype=complex))
            self.dimension = int(np.asarray(probe).shape[0])
        else:
            self.operators = [_as_matrix(operator) for operator in operators]
            if not self.operators:
                raise ValueError("KrausChannel needs at least one operator")
            self.dimension = self.operators[0].shape[0]
            self._map = None

    def __call__(self, rho):
        """Apply the channel, ``sum_k E_k rho E_k^dagger``.

        Parameters
        ----------
        rho : numpy.ndarray
            Density matrix.

        Returns
        -------
        numpy.ndarray
        """
        state = _as_matrix(rho)
        if self._map is not None:
            return _as_matrix(self._map(state))
        total = np.zeros_like(state)
        for operator in self.operators:
            total = total + operator @ state @ operator.conj().T
        return total

    def compose(self, other) -> "KrausChannel":
        """Return ``self ∘ other``, applying ``other`` first.

        Parameters
        ----------
        other : KrausChannel
            Channel applied first.

        Returns
        -------
        KrausChannel
        """
        if self.operators is not None and other.operators is not None:
            operators = [
                left @ right for left in self.operators for right in other.operators
            ]
            return KrausChannel(operators)
        return KrausChannel(lambda rho: self(other(rho)))

    def tensor(self, other) -> "KrausChannel":
        """Tensor product of two channels.

        Parameters
        ----------
        other : KrausChannel
            Second factor.

        Returns
        -------
        KrausChannel
        """
        if self.operators is None or other.operators is None:
            raise ValueError("tensor products need Kraus operators")
        operators = [
            np.kron(left, right) for left in self.operators for right in other.operators
        ]
        return KrausChannel(operators)

    def superoperator(self) -> np.ndarray:
        """Column-stacked superoperator in Fortran order.

        The convention matches :func:`lindblad_superoperator`:
        ``vec(E rho E^dagger) = (E.conj() tensor E) vec(rho)``.

        Returns
        -------
        numpy.ndarray
        """
        dim = self.dimension
        if self.operators is None:
            superoperator = np.zeros((dim * dim, dim * dim), dtype=complex)
            for column in range(dim * dim):
                unit = np.zeros(dim * dim, dtype=complex)
                unit[column] = 1
                image = self(unit.reshape(dim, dim, order="F"))
                superoperator[:, column] = image.reshape(-1, order="F")
            return superoperator
        superoperator = np.zeros((dim * dim, dim * dim), dtype=complex)
        for operator in self.operators:
            superoperator = superoperator + np.kron(operator.conj(), operator)
        return superoperator

    def choi(self) -> np.ndarray:
        """Choi matrix of the channel.

        Returns
        -------
        numpy.ndarray
        """
        return choi_from_superoperator(self.superoperator(), self.dimension)

    def is_trace_preserving(self, tol=1e-12) -> bool:
        """Return whether the channel preserves the trace.

        Parameters
        ----------
        tol : float, optional
            Numerical tolerance.

        Returns
        -------
        bool
        """
        if self.operators is not None:
            total = np.zeros((self.dimension, self.dimension), dtype=complex)
            for operator in self.operators:
                total = total + operator.conj().T @ operator
            return bool(np.allclose(total, np.eye(self.dimension), atol=tol))
        for index in range(self.dimension):
            unit = np.zeros((self.dimension, self.dimension), dtype=complex)
            unit[index, index] = 1
            if abs(np.trace(self(unit)) - 1) > tol:
                return False
        return True

    def is_completely_positive(self, tol=1e-12) -> bool:
        """Return whether the Choi matrix is positive semidefinite.

        Parameters
        ----------
        tol : float, optional
            Numerical tolerance.

        Returns
        -------
        bool
        """
        eigenvalues = np.linalg.eigvalsh(self.choi())
        return bool(np.min(eigenvalues.real) >= -tol)


def depolarizing_channel(prob, dimension=2) -> KrausChannel:
    """Depolarizing channel ``(1-p) rho + p I / dimension``.

    Parameters
    ----------
    prob : float
        Depolarizing probability in ``[0, 1]``.
    dimension : int, optional
        Hilbert-space dimension. Default 2.

    Returns
    -------
    KrausChannel
    """
    if not 0 <= prob <= 1:
        raise ValueError("depolarizing probability must lie in [0, 1]")
    operators = []
    # Kraus form: sqrt(1-p) I together with the completely depolarizing
    # operators sqrt(p)/dimension |i><j|.
    identity = np.eye(dimension, dtype=complex)
    if prob < 1:
        operators.append(np.sqrt(1 - prob) * identity)
    scale = np.sqrt(prob) / dimension
    if prob > 0:
        for i in range(dimension):
            for j in range(dimension):
                unit = np.zeros((dimension, dimension), dtype=complex)
                unit[i, j] = scale
                operators.append(unit)
    # The identity contribution above is not exactly the depolarizing channel.
    # Use the callable form, which implements the convex combination directly.
    def channel(rho):
        state = _as_matrix(rho)
        return (1 - prob) * state + prob * np.eye(dimension) * np.trace(state) / dimension

    del operators
    result = KrausChannel(channel)
    result.dimension = dimension
    return result


def dephasing_channel(prob) -> KrausChannel:
    """Qubit dephasing channel with Kraus operators ``sqrt(1-p) I`` and ``sqrt(p) Z``.

    Parameters
    ----------
    prob : float
        Dephasing probability in ``[0, 1]``.

    Returns
    -------
    KrausChannel
    """
    if not 0 <= prob <= 1:
        raise ValueError("dephasing probability must lie in [0, 1]")
    identity = np.eye(2, dtype=complex)
    pauli_z = np.array([[1, 0], [0, -1]], dtype=complex)
    return KrausChannel([np.sqrt(1 - prob) * identity, np.sqrt(prob) * pauli_z])


def amplitude_damping_channel(gamma, time) -> KrausChannel:
    """Amplitude-damping channel used by :func:`amplitude_damping_choi`.

    The excited state is the first basis vector. The jump probability is
    ``1 - exp(-gamma * time)``.

    Parameters
    ----------
    gamma, time : float
        Rate and time.

    Returns
    -------
    KrausChannel
    """
    prob = 1 - np.exp(-gamma * time)
    e0 = np.array([[np.exp(-gamma * time / 2), 0], [0, 1]], dtype=complex)
    e1 = np.array([[0, 0], [np.sqrt(prob), 0]], dtype=complex)
    return KrausChannel([e0, e1])


def partial_trace(rho, dims, keep) -> np.ndarray:
    """Partial trace of a multipartite state.

    Subsystem 0 is the leftmost Kronecker factor. ``keep`` lists the
    subsystem indices that remain, in increasing order.

    Parameters
    ----------
    rho : numpy.ndarray
        Density matrix of dimension ``prod(dims)``.
    dims : sequence of int
        Subsystem dimensions.
    keep : sequence of int
        Subsystems to keep.

    Returns
    -------
    numpy.ndarray
    """
    dims = list(dims)
    keep = list(keep)
    state = np.array(rho, dtype=complex).reshape(dims + dims)
    traced = [index for index in range(len(dims)) if index not in keep]
    # Trace matching bra and ket axes of each discarded subsystem, from the end.
    for index in sorted(traced, reverse=True):
        state = np.trace(state, axis1=index, axis2=index + len(dims))
        dims.pop(index)
    kept_dim = int(np.prod(dims)) if dims else 1
    return state.reshape(kept_dim, kept_dim)


def von_neumann_entropy(rho) -> float:
    """Von Neumann entropy ``-Tr rho log rho`` with the natural logarithm.

    Parameters
    ----------
    rho : numpy.ndarray
        Density matrix.

    Returns
    -------
    float
    """
    eigenvalues = np.linalg.eigvalsh(_as_matrix(rho)).real
    entropy = 0.0
    for value in eigenvalues:
        if value > 0:
            entropy -= float(value * np.log(value))
    return entropy


def quantum_mutual_information(rho, dims) -> float:
    """Quantum mutual information ``S(rho_A) + S(rho_B) - S(rho_AB)``.

    Parameters
    ----------
    rho : numpy.ndarray
        Bipartite state.
    dims : sequence of int
        ``(dim_A, dim_B)``.

    Returns
    -------
    float
    """
    rho_a = partial_trace(rho, dims, keep=[0])
    rho_b = partial_trace(rho, dims, keep=[1])
    return von_neumann_entropy(rho_a) + von_neumann_entropy(rho_b) - von_neumann_entropy(rho)


def partial_transpose(rho, dims, subsystem) -> np.ndarray:
    """Partial transpose on one subsystem.

    Parameters
    ----------
    rho : numpy.ndarray
        Multipartite state.
    dims : sequence of int
        Subsystem dimensions.
    subsystem : int
        Subsystem to transpose.

    Returns
    -------
    numpy.ndarray
    """
    dims = list(dims)
    state = np.array(rho, dtype=complex).reshape(dims + dims)
    axes = list(range(2 * len(dims)))
    axes[subsystem], axes[subsystem + len(dims)] = (
        axes[subsystem + len(dims)],
        axes[subsystem],
    )
    transposed = np.transpose(state, axes)
    total = int(np.prod(dims))
    return transposed.reshape(total, total)


def ppt_check(rho, dims, tol=1e-12):
    """Positive partial transpose test.

    Parameters
    ----------
    rho : numpy.ndarray
        Bipartite state.
    dims : sequence of int
        Subsystem dimensions.
    tol : float, optional
        Eigenvalue tolerance.

    Returns
    -------
    is_ppt : bool
        True when every eigenvalue of the partial transpose is at least ``-tol``.
    eigenvalues : numpy.ndarray
        Eigenvalues of the partial transpose on subsystem 1.
    """
    transposed = partial_transpose(rho, dims, subsystem=1)
    eigenvalues = np.linalg.eigvalsh(transposed).real
    return bool(np.min(eigenvalues) >= -tol), eigenvalues

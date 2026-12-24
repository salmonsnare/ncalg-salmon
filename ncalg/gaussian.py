"""Continuous Lyapunov and Riccati solvers for Gaussian states.

The runtime dependencies stay NumPy and SymPy. Linear solves and
eigen-decompositions use NumPy. The continuous Lyapunov equation is
``A V + V A^T + Q = 0``. The algebraic Riccati equation is solved from the
stable invariant subspace of the Hamiltonian matrix.
"""

from __future__ import annotations

import numpy as np


def _symplectic_form(modes):
    omega = np.zeros((2 * modes, 2 * modes))
    for index in range(modes):
        omega[index, modes + index] = 1
        omega[modes + index, index] = -1
    return omega


def solve_lyapunov(a, q) -> np.ndarray:
    """Solve the continuous Lyapunov equation ``A V + V A^T + Q = 0``.

    Parameters
    ----------
    a, q : array_like
        Drift matrix and inhomogeneity.

    Returns
    -------
    numpy.ndarray
        Solution ``V``.
    """
    drift = np.array(a, dtype=float)
    inhom = np.array(q, dtype=float)
    size = drift.shape[0]
    operator = np.kron(np.eye(size), drift) + np.kron(drift, np.eye(size))
    vector = np.linalg.solve(operator, -inhom.reshape(-1, order="F"))
    return vector.reshape(size, size, order="F")


def solve_riccati(a, b, q, r) -> np.ndarray:
    """Solve the continuous algebraic Riccati equation.

    The equation is ``A^T X + X A - X B R^{-1} B^T X + Q = 0``. The solution
    is read from the stable invariant subspace of the Hamiltonian matrix.

    Parameters
    ----------
    a, b, q, r : array_like
        System, input, state-cost, and control-cost matrices.

    Returns
    -------
    numpy.ndarray
        Stabilizing solution ``X``.
    """
    drift = np.array(a, dtype=float)
    control = np.array(b, dtype=float)
    state_cost = np.array(q, dtype=float)
    control_cost = np.array(r, dtype=float)
    size = drift.shape[0]
    gain = control @ np.linalg.inv(control_cost) @ control.T
    hamiltonian = np.block(
        [[drift, -gain], [-state_cost, -drift.T]]
    )
    values, vectors = np.linalg.eig(hamiltonian)
    stable = np.where(values.real < 0)[0]
    if len(stable) != size:
        raise ValueError("Hamiltonian matrix does not have a stable subspace of half dimension")
    basis = vectors[:, stable]
    upper = basis[:size, :]
    lower = basis[size:, :]
    solution = np.real(lower @ np.linalg.inv(upper))
    return 0.5 * (solution + solution.T)


def covariance_evolution(a, d, v0, times) -> list[np.ndarray]:
    """Evolve ``dV/dt = A V + V A^T + D``.

    The solution uses the Lyapunov steady state and the matrix exponential of
    the linear covariance generator.

    Parameters
    ----------
    a, d, v0 : array_like
        Drift, diffusion, and initial covariance.
    times : sequence of float
        Times at which the covariance is returned.

    Returns
    -------
    list of numpy.ndarray
    """
    drift = np.array(a, dtype=float)
    diffusion = np.array(d, dtype=float)
    initial = np.array(v0, dtype=float)
    size = drift.shape[0]
    try:
        steady = solve_lyapunov(drift, diffusion)
    except np.linalg.LinAlgError:
        steady = np.zeros_like(initial)
    operator = np.kron(np.eye(size), drift) + np.kron(drift, np.eye(size))
    delta = (initial - steady).reshape(-1, order="F")
    evolved = []
    for time in times:
        vector = _expm_action(operator * time, delta)
        covariance = steady + vector.reshape(size, size, order="F")
        evolved.append(np.real_if_close(covariance))
    return evolved


def _expm_action(matrix, vector):
    """Apply ``exp(matrix)`` to a vector by scaling and squaring."""
    scaled = np.array(matrix, dtype=complex)
    norm = np.linalg.norm(scaled, 1)
    steps = 0 if norm == 0 else max(0, int(np.ceil(np.log2(max(norm, 1e-16) / 0.5))))
    scaled = scaled / (2**steps)
    result = _taylor_action(scaled, vector)
    for _ in range(steps):
        result = _taylor_action(scaled, result)
        scaled = scaled * 2
    return result


def _taylor_action(matrix, vector):
    term = np.array(vector, dtype=complex)
    total = term.copy()
    for order in range(1, 60):
        term = matrix @ term / order
        total = total + term
        if np.linalg.norm(term) < 1e-18:
            break
    return total


def gaussian_steady_covariance(drift, diffusion) -> np.ndarray:
    """Steady covariance of ``dV/dt = A V + V A^T + D``.

    Parameters
    ----------
    drift, diffusion : array_like
        Drift and diffusion matrices.

    Returns
    -------
    numpy.ndarray
    """
    return solve_lyapunov(drift, diffusion)


def symplectic_eigenvalues(v, omega=None) -> np.ndarray:
    """Symplectic eigenvalues of a covariance matrix.

    They are the positive eigenvalues of ``i Omega V``. For the vacuum
    covariance ``(hbar / 2) I`` they equal ``hbar / 2``.

    Parameters
    ----------
    v : array_like
        Covariance matrix.
    omega : array_like, optional
        Symplectic form. Default is the standard block form.

    Returns
    -------
    numpy.ndarray
    """
    covariance = np.array(v, dtype=float)
    modes = covariance.shape[0] // 2
    form = _symplectic_form(modes) if omega is None else np.array(omega, dtype=float)
    values = np.linalg.eigvals(1j * form @ covariance)
    positive = np.sort(np.abs(values.real))
    # Eigenvalues come in pairs; keep one from each pair.
    return positive[modes:]


def is_physical_covariance(v, hbar=1.0, omega=None, tol=1e-12) -> bool:
    """Return whether ``V + (i hbar / 2) Omega`` is positive semidefinite.

    Parameters
    ----------
    v : array_like
        Covariance matrix.
    hbar : float, optional
        Deformation parameter. Default 1.
    omega : array_like, optional
        Symplectic form.
    tol : float, optional
        Eigenvalue tolerance.

    Returns
    -------
    bool
    """
    covariance = np.array(v, dtype=complex)
    modes = covariance.shape[0] // 2
    form = _symplectic_form(modes) if omega is None else np.array(omega, dtype=complex)
    matrix = covariance + 0.5j * hbar * form
    eigenvalues = np.linalg.eigvalsh(matrix)
    return bool(np.min(eigenvalues.real) >= -tol)

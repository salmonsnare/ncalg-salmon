"""Physical validity checks for density matrices and open systems."""

from __future__ import annotations

import numpy as np

from ncalg.representations import expm
from ncalg.statmech import KrausChannel


def check_density_matrix(rho, tol=1e-12):
    """Check Hermiticity, positivity, and trace one.

    Parameters
    ----------
    rho : array
        Candidate density matrix.
    tol : float, optional
        Numerical tolerance.

    Returns
    -------
    dict
        ``ok`` and the failed condition, if any.
    """
    matrix = np.asarray(rho, dtype=complex)
    hermitian = bool(np.allclose(matrix, matrix.conj().T, atol=tol))
    eigenvalues = np.linalg.eigvalsh((matrix + matrix.conj().T) / 2)
    smallest = float(np.min(eigenvalues.real))
    trace = complex(np.trace(matrix))
    report = {
        "hermitian": hermitian,
        "smallest_eigenvalue": smallest,
        "trace": trace,
        "ok": True,
        "failed": None,
    }
    if not hermitian:
        report["ok"] = False
        report["failed"] = "hermiticity"
    elif smallest < -tol:
        report["ok"] = False
        report["failed"] = "positivity"
    elif abs(trace - 1) > tol:
        report["ok"] = False
        report["failed"] = "trace"
    return report


def check_channel(channel, tol=1e-12):
    """Check Kraus completeness and Choi positivity.

    Parameters
    ----------
    channel : KrausChannel
        Channel.
    tol : float, optional
        Tolerance.

    Returns
    -------
    dict
    """
    trace_preserving = channel.is_trace_preserving(tol=tol)
    completely_positive = channel.is_completely_positive(tol=tol)
    failed = None
    if not trace_preserving:
        failed = "completeness"
    elif not completely_positive:
        failed = "choi"
    return {
        "ok": failed is None,
        "failed": failed,
        "trace_preserving": trace_preserving,
        "completely_positive": completely_positive,
    }


def _gksl_rhs(rho, hamiltonian, operators, rates):
    commutator = hamiltonian @ rho - rho @ hamiltonian
    rhs = -1j * commutator
    for operator, rate in zip(operators, rates):
        jump = operator @ rho @ operator.conj().T
        anticommutator = operator.conj().T @ operator
        rhs = rhs + rate * (jump - 0.5 * (anticommutator @ rho + rho @ anticommutator))
    return rhs


def evolve_gksl(rho, hamiltonian, operators, rates, time, steps=40, tol=1e-12):
    """Evolve a density matrix by a GKSL generator and check the result.

    The integrator is classical Runge–Kutta with a fixed step. A non-physical
    input is rejected before evolution.

    Parameters
    ----------
    rho : array
        Initial density matrix.
    hamiltonian : array
        Hamiltonian.
    operators : sequence of array
        Jump operators.
    rates : sequence of float
        Rates.
    time : float
        Evolution time.
    steps : int, optional
        Number of steps.
    tol : float, optional
        Validity tolerance.

    Returns
    -------
    rho : numpy.ndarray
        Evolved state.
    report : dict
        Density-matrix report of the evolved state.
    """
    initial = check_density_matrix(rho, tol=tol)
    if not initial["ok"]:
        raise ValueError(f"initial state is not physical: {initial['failed']}")
    state = np.asarray(rho, dtype=complex)
    hamiltonian = np.asarray(hamiltonian, dtype=complex)
    step = time / steps
    for _ in range(steps):
        k1 = _gksl_rhs(state, hamiltonian, operators, rates)
        k2 = _gksl_rhs(state + 0.5 * step * k1, hamiltonian, operators, rates)
        k3 = _gksl_rhs(state + 0.5 * step * k2, hamiltonian, operators, rates)
        k4 = _gksl_rhs(state + step * k3, hamiltonian, operators, rates)
        state = state + (step / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
    report = check_density_matrix(state, tol=tol)
    return state, report

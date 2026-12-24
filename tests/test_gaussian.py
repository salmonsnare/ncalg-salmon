"""Lyapunov and Riccati solvers, covariance evolution, and physical covariances."""

import numpy as np

from ncalg import (
    covariance_evolution,
    gaussian_steady_covariance,
    is_physical_covariance,
    oscillator_kms,
    solve_lyapunov,
    solve_riccati,
    symplectic_eigenvalues,
)


def test_lyapunov_residual_for_stable_drift():
    drift = np.array([[-1.0, 0.25], [0.0, -0.4]])
    inhom = np.array([[1.0, 0.1], [0.1, 0.5]])
    solution = solve_lyapunov(drift, inhom)
    residual = drift @ solution + solution @ drift.T + inhom
    assert np.linalg.norm(residual) < 1e-10


def test_damped_oscillator_steady_covariance_matches_thermal_variance():
    frequency = 1.3
    beta = 0.8
    gamma = 0.5
    _lhs, _rhs, nbar = oscillator_kms(40, frequency, beta)
    drift = np.array([[-gamma / 2, frequency], [-frequency, -gamma / 2]])
    diffusion = gamma * (nbar + 0.5) * np.eye(2)
    steady = gaussian_steady_covariance(drift, diffusion)
    assert np.allclose(steady, (nbar + 0.5) * np.eye(2), atol=1e-8)
    assert is_physical_covariance(steady)


def test_vacuum_covariance_and_uncertainty_bound():
    vacuum = 0.5 * np.eye(2)
    assert np.allclose(symplectic_eigenvalues(vacuum), [0.5])
    assert is_physical_covariance(vacuum)
    assert not is_physical_covariance(0.1 * np.eye(2))


def test_covariance_evolution_matches_direct_integration():
    drift = np.array([[-0.6, 1.0], [-1.0, -0.6]])
    diffusion = 0.4 * np.eye(2)
    initial = np.eye(2)
    times = [0.0, 0.15, 0.4]
    evolved = covariance_evolution(drift, diffusion, initial, times)
    step = 1e-4
    state = initial.copy()
    direct = [state.copy()]
    time = 0.0
    targets = times[1:]
    index = 0
    while index < len(targets):
        state = state + step * (drift @ state + state @ drift.T + diffusion)
        time += step
        if time + 1e-12 >= targets[index]:
            direct.append(state.copy())
            index += 1
    for computed, reference in zip(evolved, direct):
        assert np.allclose(computed, reference, atol=2e-3)


def test_riccati_residual():
    drift = np.array([[0.0, 1.0], [-2.0, -3.0]])
    control = np.array([[0.0], [1.0]])
    state_cost = np.eye(2)
    control_cost = np.array([[1.0]])
    solution = solve_riccati(drift, control, state_cost, control_cost)
    residual = (
        drift.T @ solution
        + solution @ drift
        - solution @ control @ np.linalg.inv(control_cost) @ control.T @ solution
        + state_cost
    )
    assert np.linalg.norm(residual) < 1e-10
    closed = drift - control @ np.linalg.inv(control_cost) @ control.T @ solution
    assert np.all(np.linalg.eigvals(closed).real < 0)

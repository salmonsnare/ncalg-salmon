"""Representations, channels, entanglement, and Gaussian solvers."""

import numpy as np

from ncalg import (
    amplitude_damping_channel,
    clebsch_gordan_decomposition,
    dephasing_channel,
    gaussian_steady_covariance,
    is_physical_covariance,
    partial_trace,
    ppt_check,
    quantum_mutual_information,
    sl2_irrep,
    solve_lyapunov,
    symplectic_eigenvalues,
)

# docs:example sl2-channel
raising, lowering, cartan = sl2_irrep(2)
assert raising.shape == (2, 2)
assert clebsch_gordan_decomposition(2, 2) == [1, 3]
channel = amplitude_damping_channel(0.8, 0.5)
assert channel.is_trace_preserving() and channel.is_completely_positive()
assert dephasing_channel(0.3).is_completely_positive()
# docs:end sl2-channel

# docs:example bell
vector = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
bell = np.outer(vector, vector.conj())
assert np.allclose(partial_trace(bell, (2, 2), [0]), 0.5 * np.eye(2))
assert abs(quantum_mutual_information(bell, (2, 2)) - 2 * np.log(2)) < 1e-12
assert not ppt_check(bell, (2, 2))[0]
# docs:end bell

# docs:example gaussian
drift = np.array([[-1.0, 0.2], [0.0, -0.5]])
solution = solve_lyapunov(drift, np.eye(2))
assert np.linalg.norm(drift @ solution + solution @ drift.T + np.eye(2)) < 1e-10
vacuum = 0.5 * np.eye(2)
assert np.allclose(symplectic_eigenvalues(vacuum), [0.5])
assert is_physical_covariance(vacuum)
frequency, gamma, nbar = 1.3, 0.5, 0.4
steady = gaussian_steady_covariance(
    np.array([[-gamma / 2, frequency], [-frequency, -gamma / 2]]),
    gamma * (nbar + 0.5) * np.eye(2),
)
assert np.allclose(steady, (nbar + 0.5) * np.eye(2), atol=1e-8)
# docs:end gaussian

"""Partial traces, mutual information, and the PPT entanglement test."""

import numpy as np

from ncalg import (
    partial_trace,
    partial_transpose,
    ppt_check,
    quantum_mutual_information,
    von_neumann_diag,
    von_neumann_entropy,
)


def _bell():
    vector = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    return np.outer(vector, vector.conj())


def test_product_state_partial_traces_and_mutual_information():
    left = np.diag([0.7, 0.3])
    right = np.diag([0.2, 0.8])
    state = np.kron(left, right)
    assert np.allclose(partial_trace(state, (2, 2), [0]), left)
    assert np.allclose(partial_trace(state, (2, 2), [1]), right)
    assert abs(quantum_mutual_information(state, (2, 2))) < 1e-12
    transposed = partial_transpose(state, (2, 2), 1)
    assert np.min(np.linalg.eigvalsh(transposed).real) >= -1e-12


def test_bell_state_entropy_mutual_information_and_ppt():
    state = _bell()
    reduced = partial_trace(state, (2, 2), [0])
    assert np.allclose(reduced, 0.5 * np.eye(2))
    assert np.allclose(partial_trace(state, (2, 2), [1]), 0.5 * np.eye(2))
    assert abs(quantum_mutual_information(state, (2, 2)) - 2 * np.log(2)) < 1e-12
    is_ppt, eigenvalues = ppt_check(state, (2, 2))
    assert not is_ppt
    assert np.min(eigenvalues) < 0


def test_von_neumann_entropy_matches_diagonal_entropy():
    probabilities = [0.2, 0.3, 0.5]
    state = np.diag(probabilities)
    assert abs(von_neumann_entropy(state) - float(von_neumann_diag(probabilities))) < 1e-12


def test_partial_transpose_is_an_involution():
    state = _bell()
    twice = partial_transpose(partial_transpose(state, (2, 2), 0), (2, 2), 0)
    assert np.allclose(twice, state)

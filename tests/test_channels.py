"""Kraus channels, composition, Choi matrices, and complete positivity."""

import numpy as np

from ncalg import (
    KrausChannel,
    amplitude_damping_channel,
    amplitude_damping_choi,
    dephasing_channel,
    depolarizing_channel,
)


def test_amplitude_damping_choi_eigenvalues_match():
    channel = amplitude_damping_channel(0.8, 0.5)
    computed = np.sort(np.linalg.eigvalsh(channel.choi()).real)
    expected = amplitude_damping_choi(0.8, 0.5)
    assert np.allclose(computed, expected)
    assert channel.is_trace_preserving()
    assert channel.is_completely_positive()


def test_composed_channel_superoperator_and_choi():
    first = dephasing_channel(0.25)
    second = amplitude_damping_channel(0.4, 0.7)
    composed = second.compose(first)
    assert np.allclose(composed.superoperator(), second.superoperator() @ first.superoperator())
    state = np.array([[0.6, 0.2], [0.2, 0.4]], dtype=complex)
    assert np.allclose(composed(state), second(first(state)))
    choi = composed.choi()
    assert np.allclose(choi, choi.conj().T)


def test_depolarizing_and_dephasing_are_cptp():
    for prob in (0.0, 0.3, 1.0):
        depolarizing = depolarizing_channel(prob)
        dephasing = dephasing_channel(prob)
        assert depolarizing.is_trace_preserving()
        assert depolarizing.is_completely_positive()
        assert dephasing.is_trace_preserving()
        assert dephasing.is_completely_positive()
    tensor = dephasing_channel(0.2).tensor(dephasing_channel(0.4))
    assert tensor.dimension == 4
    assert tensor.is_trace_preserving()
    assert tensor.is_completely_positive()


def test_transpose_map_is_trace_preserving_but_not_completely_positive():
    transpose = KrausChannel(lambda rho: np.asarray(rho).T)
    assert transpose.is_trace_preserving()
    assert not transpose.is_completely_positive()

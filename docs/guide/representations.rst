Representations, channels, and Gaussian states
==============================================

The differential representation sends ``x`` to multiplication by the
variable and ``d`` to differentiation. It is faithful on the Weyl algebra:
a nonzero normal-ordered polynomial acts as a nonzero operator. Truncating
the oscillator basis gives matrices, and the same matrices can be used to
evaluate a polynomial after generators have been replaced by arrays.

A Weyl polynomial acts on functions by multiplication and differentiation.
:func:`~ncalg.representations.act_differential_nd` does the same in several
variables. On a truncated Fock space the same polynomial becomes a matrix
through :func:`~ncalg.representations.fock_matrix`.
:func:`~ncalg.representations.evaluate_matrices` substitutes matrices for
generators.

The irreducible representation of ``sl(2)`` of dimension ``2j+1`` has
``[H, E] = 2E``, ``[H, F] = -2F``, and ``[E, F] = H``. The tensor product of
two spin-1/2 representations decomposes as spin 0 plus spin 1, recorded as
dimensions ``[1, 3]``.

.. literalinclude:: ../examples/representations.py
   :language: python
   :start-after: # docs:example sl2-channel
   :end-before: # docs:end sl2-channel

Quantum channels
----------------

A channel in Kraus form is

.. math::

   \mathcal{E}(\rho) = \sum_k E_k \rho E_k^\dagger.

It is trace preserving when ``sum E_k^dagger E_k = I``, and completely
positive when the Choi matrix is positive semidefinite. Amplitude damping,
dephasing, and depolarizing channels are built in. The transpose map is
trace preserving and not completely positive.

Partial traces and entanglement
-------------------------------

Subsystem 0 is the leftmost Kronecker factor. For a Bell state each reduced
state is maximally mixed, the mutual information is ``2 log 2`` with the
natural logarithm, and the partial transpose has a negative eigenvalue.
That is the Peres–Horodecki criterion.

.. literalinclude:: ../examples/representations.py
   :language: python
   :start-after: # docs:example bell
   :end-before: # docs:end bell

Gaussian covariances
--------------------

A steady covariance of ``dV/dt = A V + V A^T + D`` solves the continuous
Lyapunov equation ``A V + V A^T + D = 0``. A damped oscillator with thermal
noise has steady covariance ``(nbar + 1/2) I``. The vacuum covariance
``I/2`` has symplectic eigenvalue ``1/2`` and satisfies
``V + (i/2) Omega >= 0``. A covariance below that bound does not.

.. literalinclude:: ../examples/representations.py
   :language: python
   :start-after: # docs:example gaussian
   :end-before: # docs:end gaussian

See :doc:`../api/representations`, :doc:`../api/statmech`, and
:doc:`../api/gaussian`.

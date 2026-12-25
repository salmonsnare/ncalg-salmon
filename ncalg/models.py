"""Matrix representations used to check quotient identities."""

from __future__ import annotations

import numpy as np
import sympy as sp

from ncalg.poly import NCPoly
from ncalg.representations import evaluate_matrices, fock_matrix, sl2_irrep


class MatrixRepresentation:
    """Named matrix model of an algebra.

    Parameters
    ----------
    name : str
        Representation name.
    images : dict of str to matrix
        Matrix of each generator.
    truncated : bool, optional
        True when the model is a truncation.
    """

    def __init__(self, name: str, images: dict, truncated: bool = False):
        self.name = name
        self.images = images
        self.truncated = truncated

    def evaluate(self, poly):
        """Evaluate a polynomial in this representation.

        Parameters
        ----------
        poly : NCPoly or dict
            Polynomial.

        Returns
        -------
        matrix
        """
        backend = "sympy" if any(isinstance(matrix, sp.MatrixBase) for matrix in self.images.values()) else "numpy"
        return evaluate_matrices(poly, self.images, backend=backend)


def _is_zero_matrix(matrix, tol):
    if isinstance(matrix, sp.MatrixBase):
        return all(sp.simplify(entry) == 0 for entry in matrix)
    array = np.array(matrix)
    return bool(np.allclose(array, 0, atol=tol))


def check_identity(poly, representations, algebra=None, tol=1e-12):
    """Check a polynomial identity in matrix representations.

    The routine reports that the identity holds in the supplied
    representations. It does not claim that those representations are
    faithful. A Fock model is labelled as truncated.

    Parameters
    ----------
    poly : NCPoly or dict
        Proposed identity.
    representations : sequence of MatrixRepresentation
        Models.
    algebra : QuotientAlgebra, optional
        When given, the polynomial is reduced before evaluation.
    tol : float, optional
        Numerical tolerance.

    Returns
    -------
    ok : bool
    witnesses : list of tuple
        Pairs ``(name, matrix)`` for representations where the identity fails.
    """
    value = algebra.reduce(poly) if algebra is not None else poly
    witnesses = []
    for representation in representations:
        matrix = representation.evaluate(value)
        checked = matrix
        if representation.truncated and getattr(matrix, "shape", (0,))[0] > 1:
            # The last basis vector is the documented cutoff. Identities are
            # checked on the preceding principal block.
            size = matrix.shape[0] - 1
            checked = matrix[:size, :size]
        if not _is_zero_matrix(checked, tol):
            witnesses.append((representation.name, matrix))
    return (not witnesses), witnesses


def standard_representations(algebra):
    """Built-in models for Weyl, ``sl_2``, Clifford, and quantum ``sl_2``.

    The Weyl model is a Fock truncation and is labelled as truncated.
    Identities that touch the cutoff vector may fail in that model even
    when they hold in the algebra.

    Parameters
    ----------
    algebra : QuotientAlgebra
        Quotient.

    Returns
    -------
    list of MatrixRepresentation
    """
    name = algebra.name or ""
    letters = algebra.alphabet
    if name in {"A1", "A_1", "weyl"} or set(letters) == {"d", "x"}:
        dimension = 6
        images = {
            "x": fock_matrix(NCPoly({"x": 1}), dimension, exact=True),
            "d": fock_matrix(NCPoly({"d": 1}), dimension, exact=True),
        }
        return [MatrixRepresentation("fock-truncation", images, truncated=True)]
    if name in {"U(sl2)", "U(sl_2)"} or set(letters) == {"e", "f", "h"}:
        raising, lowering, cartan = sl2_irrep(3, exact=True)
        return [MatrixRepresentation("sl2-irrep-3", {"e": raising, "f": lowering, "h": cartan})]
    if "clifford" in name.lower() or name.startswith("Cl"):
        from ncalg.category import pauli_matrices

        if len(letters) >= 2:
            first, second = pauli_matrices()
            return [MatrixRepresentation("pauli", {letters[0]: first, letters[1]: second})]
    if name == "Uq(sl2)" or set(letters) >= {"e", "f", "K"}:
        from ncalg.representations import quantum_sl2_irrep

        raising, lowering, cartan, inverse = quantum_sl2_irrep(2, 2, exact=True)
        images = {"e": raising, "f": lowering, "K": cartan}
        if "k" in letters:
            images["k"] = inverse
        return [MatrixRepresentation("quantum-sl2-2", images)]
    raise ValueError(f"no standard representation for algebra {name!r}")

"""Gallery: sl(2) matrices and a Gaussian covariance check."""

import numpy as np

from ncalg import is_physical_covariance, sl2_irrep, symplectic_eigenvalues

raising, lowering, cartan = sl2_irrep(2)
assert raising * lowering - lowering * raising == cartan
assert np.allclose(symplectic_eigenvalues(0.5 * np.eye(2)), [0.5])
assert is_physical_covariance(0.5 * np.eye(2))
print("pass representations")

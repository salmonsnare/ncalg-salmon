"""Representations used to cross-check normal forms.

Differential operators realise the Weyl algebra. The unilateral shift realises
the Toeplitz algebra. Truncated matrices realise the same relations away from
a cutoff.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import sympy as sp

from ncalg.poly import NCPoly, _as_coeff, _is_zero, reverse, scale, word


def act_differential(poly, expr, variable, multiply="x", differentiate="d"):
    """Apply a Weyl polynomial to a function. The rightmost letter acts first.

    ``multiply`` multiplies by ``variable`` and ``differentiate`` applies
    ``d/d(variable)``. The representation is ``x -> x``, ``d -> d/dx``. It
    does not use the rewriting rules, so it checks a normal form independently.

    Parameters
    ----------
    poly : NCPoly or dict
        Polynomial in the letters ``multiply`` and ``differentiate``.
    expr : sympy expression
        Function the operator acts on.
    variable : sympy symbol
        Independent variable.
    multiply : str, optional
        Letter that multiplies by ``variable``. Default ``"x"``.
    differentiate : str, optional
        Letter that differentiates. Default ``"d"``.

    Returns
    -------
    sympy.Expr
        Expanded result.
    """
    terms = poly.terms if isinstance(poly, NCPoly) else poly
    total = 0
    for text, coeff in terms.items():
        image = expr
        for ch in reversed(text):
            if ch == multiply:
                image = variable * image
            elif ch == differentiate:
                image = sp.diff(image, variable)
            else:
                raise ValueError(f"letter {ch!r} is not {multiply!r} or {differentiate!r}")
        if isinstance(coeff, Fraction):
            coeff = sp.Rational(coeff.numerator, coeff.denominator)
        elif not isinstance(coeff, sp.Basic):
            coeff = sp.sympify(coeff)
        total += coeff * image
    return sp.expand(total)


def formal_adjoint(poly, multiply="x", differentiate="d", graded=False) -> NCPoly:
    """Formal adjoint of a differential operator.

    The default convention is the adjoint for the ``L^2(R)`` pairing
    ``∫ (P f) g = ∫ f (P* g)``: multiplication by the coordinate is
    self-adjoint, and differentiation is skew-adjoint. Each word is
    reversed, and the coefficient is multiplied by ``(-1)`` for every
    occurrence of ``differentiate``. Other letters are treated as
    self-adjoint. The result is not reduced.

    When ``graded=True``, the same anti-automorphism is applied on each
    word. On the free algebra this agrees with the ungraded adjoint; the
    flag records that the operator is read through the filtration by
    order, whose leading term is the graded adjoint.

    Parameters
    ----------
    poly : NCPoly or dict
        Polynomial in the letters ``multiply`` and ``differentiate``.
    multiply : str, optional
        Letter that multiplies by the coordinate. Default ``"x"``.
    differentiate : str, optional
        Letter that differentiates. Default ``"d"``.
    graded : bool, optional
        When False (default), the ``L^2(R)`` adjoint. When True, the same
        reversal and signs, applied as the graded adjoint of each word.

    Returns
    -------
    NCPoly
        Formal adjoint. ``formal_adjoint`` is an involution, reverses
        products, and sends ``d`` to ``-d``.

    Examples
    --------
    >>> from ncalg import formal_adjoint, word
    >>> formal_adjoint(word("d"))
    -1*d
    >>> formal_adjoint(word("dx"))
    -1*xd
    """
    if graded not in (True, False):
        raise TypeError("graded must be a bool")
    terms = poly.terms if isinstance(poly, NCPoly) else poly
    reversed_poly = reverse(terms)
    out = NCPoly()
    for text, coeff in reversed_poly.terms.items():
        sign = -1 if text.count(differentiate) % 2 else 1
        out._add_term(text, scale(word("", coeff), sign).terms[""])
    return out


def differential_monomial_rank(max_index=5, max_power=12, coeff_degree=19):
    """Rank of ``{x^i d^j : i, j <= max_index}`` on ``1, x, ..., x^{max_power}``.

    Parameters
    ----------
    max_index : int, optional
        Largest ``i`` and ``j``. Default 5 (36 operators).
    max_power : int, optional
        Largest monomial the operators are applied to. Default 12.
    coeff_degree : int, optional
        Highest power of ``x`` whose coefficient is kept. Default 19.

    Returns
    -------
    tuple of int
        ``(rank, number of operators)``.
    """
    variable = sp.symbols("x")
    rows = []
    count = 0
    for i in range(max_index + 1):
        for j in range(max_index + 1):
            count += 1
            row = []
            for m in range(max_power + 1):
                image = sp.diff(variable**m, variable, j) if j else variable**m
                image = sp.expand(variable**i * image)
                row.extend(image.coeff(variable, k) for k in range(coeff_degree + 1))
            rows.append(row)
    return int(sp.Matrix(rows).rank()), count


def apply_shift_word(text, state, forward):
    """Apply one word to a finitely supported vector. The rightmost letter acts first.

    ``forward`` sends ``e_n`` to ``e_{n+1}``. Every other letter is the
    backward shift: it kills ``e_0`` and sends ``e_{n+1}`` to ``e_n``.
    Coefficients keep the type of ``state`` (integers stay integers).

    With ``forward="y"`` one has ``x y = 1`` and ``y x`` kills ``e_0``.
    With ``forward="x"`` the relation is reversed.

    Parameters
    ----------
    text : str
        Word in the shift letters.
    state : dict of int to number
        Finitely supported vector, ``index -> coefficient``.
    forward : str
        The letter that raises the index.

    Returns
    -------
    dict of int to number
        Image, with zero coefficients omitted.
    """
    vec = dict(state)
    for ch in reversed(text):
        new = {}
        for n, c in vec.items():
            if ch == forward:
                new[n + 1] = new.get(n + 1, 0) + c
            elif n > 0:
                new[n - 1] = new.get(n - 1, 0) + c
        vec = new
    return vec


def apply_shift(poly, state, forward):
    """Apply a polynomial via :func:`apply_shift_word`.

    Parameters
    ----------
    poly : NCPoly or dict
        Polynomial in the shift letters.
    state : dict of int to number
        Input vector.
    forward : str
        Letter that raises the index.

    Returns
    -------
    dict of int to number
    """
    terms = poly.terms if isinstance(poly, NCPoly) else poly
    acc = {}
    for text, coeff in terms.items():
        for n, value in apply_shift_word(text, state, forward).items():
            acc[n] = acc.get(n, 0) + coeff * value
    return {n: value for n, value in acc.items() if not _is_zero(_as_coeff(value))}


def shift_corner(text, size=5, forward="y"):
    """Upper-left ``size`` by ``size`` corner of a shift word.

    Rows are output indices and columns are input indices, on
    ``e_0, ..., e_{size-1}``. Components that leave the corner are dropped.

    Parameters
    ----------
    text : str
        Word.
    size : int, optional
        Corner size. Default 5.
    forward : str, optional
        Letter that raises the index. Default ``"y"``.

    Returns
    -------
    list of list of int
    """
    rows = [[0] * size for _ in range(size)]
    for col in range(size):
        image = apply_shift_word(text, {col: 1}, forward)
        for row, coeff in image.items():
            if row < size:
                rows[row][col] += coeff
    return rows


def shift_monomial_rank(max_length=6, probe=9, window=19):
    """Rank of ``{y^i x^j : i + j <= max_length}`` as shift operators.

    ``y`` raises the index and ``x`` lowers it. ``max_length=6`` gives 28
    monomials.

    Parameters
    ----------
    max_length : int, optional
        Maximum ``i + j``. Default 6.
    probe : int, optional
        Inputs ``e_0`` through ``e_probe``. Default 9.
    window : int, optional
        Output coordinates ``0`` through ``window``. Default 19.

    Returns
    -------
    tuple of int
        ``(rank, number of monomials)``.
    """
    rows = []
    for i in range(max_length + 1):
        for j in range(max_length + 1 - i):
            row = []
            for k in range(probe + 1):
                image = apply_shift_word("y" * i + "x" * j, {k: Fraction(1)}, "y")
                row.extend(image.get(n, 0) for n in range(window + 1))
            rows.append(row)
    return int(sp.Matrix(rows).rank()), len(rows)


def matrix_rank(rows):
    """Rank of a rational matrix given by rows.

    Parameters
    ----------
    rows : sequence of sequence of rational
        Matrix rows.

    Returns
    -------
    int
    """
    return int(sp.Matrix(rows).rank())


def laurent_symbol(poly, positive="x", negative="y"):
    """Image in ``k[t, t^{-1}]``, as exponent to coefficient.

    ``positive`` contributes ``+1`` and ``negative`` contributes ``-1``.
    The idempotent ``1 - y x`` maps to zero.

    Parameters
    ----------
    poly : NCPoly or dict
        Polynomial.
    positive, negative : str, optional
        Letters of degree ``+1`` and ``-1``.

    Returns
    -------
    dict of int to coefficient
        Nonzero Fourier coefficients. Rational values stay rational;
        symbolic coefficients are allowed.
    """
    terms = poly.terms if isinstance(poly, NCPoly) else poly
    acc = {}
    for text, coeff in terms.items():
        exponent = text.count(positive) - text.count(negative)
        acc[exponent] = acc.get(exponent, 0) + coeff
    return {k: v for k, v in acc.items() if not _is_zero(_as_coeff(v))}


def so3_generators():
    """Standard basis of ``so(3)`` with ``[x, y] = z``.

    Entries are Python integers, so the commutator is exact.

    Returns
    -------
    tuple of numpy.ndarray
        ``(x, y, z)``, each of shape ``(3, 3)``.
    """
    x = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 0]], dtype=object)
    y = np.array([[0, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=object)
    z = np.array([[0, 0, 1], [0, 0, 0], [-1, 0, 0]], dtype=object)
    return x, y, z


def oscillator_ladders(dimension, weighted=True):
    """Lowering and raising matrices on the truncated number basis ``0 .. dimension-1``.

    Parameters
    ----------
    dimension : int
        Matrix size.
    weighted : bool, optional
        When True (default), ``a`` lowers with the factor ``sqrt(n)``.
        When False, ``a`` lowers with the factor ``n`` and ``a†`` raises by 1
        (Doi–Peliti).

    Returns
    -------
    tuple of numpy.ndarray
        ``(a, a_dagger)``. Their commutator is the identity except on the
        last basis vector.
    """
    a = np.zeros((dimension, dimension), dtype=float)
    ad = np.zeros((dimension, dimension), dtype=float)
    for n in range(dimension):
        if n >= 1:
            a[n - 1, n] = np.sqrt(n) if weighted else float(n)
        if n + 1 < dimension:
            ad[n + 1, n] = np.sqrt(n + 1) if weighted else 1.0
    return a, ad


def expm(matrix):
    """Matrix exponential by scaling and squaring with a Taylor polynomial.

    Parameters
    ----------
    matrix : array_like
        Square matrix.

    Returns
    -------
    numpy.ndarray
        ``exp(matrix)``. Real when the imaginary part is rounding error and
        the input was real.
    """
    source = np.array(matrix, dtype=np.complex128)
    dim = source.shape[0]
    norm = np.linalg.norm(source, 1)
    steps = 0 if norm == 0 else max(0, int(np.ceil(np.log2(norm / 0.5))))
    scaled = source / (2**steps)
    eye = np.eye(dim, dtype=np.complex128)
    term = eye.copy()
    out = eye.copy()
    for k in range(1, 40):
        term = term @ scaled / k
        out = out + term
        if np.linalg.norm(term, 1) < 1e-18:
            break
    for _ in range(steps):
        out = out @ out
    if not np.iscomplexobj(np.asarray(matrix)) and np.allclose(out.imag, 0, atol=1e-10):
        return out.real
    return out


def act_differential_nd(poly, expr, variables, multiply, differentiate) -> sp.Expr:
    """Apply a multi-variable differential operator. The rightmost letter acts first.

    Parameters
    ----------
    poly : NCPoly or dict
        Polynomial.
    expr : sympy expression
        Function.
    variables : sequence of sympy symbol
        Independent variables.
    multiply : dict of str to int
        Letter to variable index for multiplication.
    differentiate : dict of str to int
        Letter to variable index for differentiation.

    Returns
    -------
    sympy.Expr
    """
    terms = poly.terms if isinstance(poly, NCPoly) else poly
    total = 0
    for text, coeff in terms.items():
        image = expr
        for ch in reversed(text):
            if ch in multiply:
                image = variables[multiply[ch]] * image
            elif ch in differentiate:
                image = sp.diff(image, variables[differentiate[ch]])
            else:
                raise ValueError(f"letter {ch!r} has no differential action")
        value = coeff
        if isinstance(value, Fraction):
            value = sp.Rational(value.numerator, value.denominator)
        elif not isinstance(value, sp.Basic):
            value = sp.sympify(value)
        total += value * image
    return sp.expand(total)


def _fock_letter_matrix(letter, dimension, annihilator, creator, weighted, exact):
    if exact:
        matrix = sp.zeros(dimension)
    else:
        matrix = np.zeros((dimension, dimension), dtype=object if exact else float)
    for n in range(dimension):
        if letter == creator and n + 1 < dimension:
            value = sp.sqrt(n + 1) if weighted else 1
            if exact:
                matrix[n + 1, n] = value
            else:
                matrix[n + 1, n] = float(value) if weighted else 1.0
        elif letter == annihilator and n >= 1:
            value = sp.sqrt(n) if weighted else n
            if exact:
                matrix[n - 1, n] = value
            else:
                matrix[n - 1, n] = float(sp.sqrt(n)) if weighted else float(n)
        elif letter not in (creator, annihilator):
            raise ValueError(f"letter {letter!r} is not {creator!r} or {annihilator!r}")
    return matrix


def fock_matrix(
    poly,
    dimension,
    annihilator="d",
    creator="x",
    weighted=False,
    exact=True,
):
    """Matrix of a polynomial on the truncated number basis.

    With ``weighted=False``, the creator raises the index by 1 and the
    annihilator lowers it with factor ``n``. With ``weighted=True``, the
    factors are square roots, matching :func:`oscillator_ladders`. Identities
    that involve the top basis vector may fail in the truncation.

    Parameters
    ----------
    poly : NCPoly or dict
        Polynomial.
    dimension : int
        Matrix size.
    annihilator, creator : str, optional
        Letters. Defaults ``"d"`` and ``"x"``.
    weighted : bool, optional
        Square-root factors when true.
    exact : bool, optional
        Return a SymPy matrix when true.

    Returns
    -------
    sympy.Matrix or numpy.ndarray
    """
    terms = poly.terms if isinstance(poly, NCPoly) else poly
    if exact:
        total = sp.zeros(dimension)
    else:
        total = np.zeros((dimension, dimension), dtype=complex)
    cache = {
        creator: _fock_letter_matrix(creator, dimension, annihilator, creator, weighted, exact),
        annihilator: _fock_letter_matrix(
            annihilator, dimension, annihilator, creator, weighted, exact
        ),
    }
    for text, coeff in terms.items():
        if exact:
            image = sp.eye(dimension)
        else:
            image = np.eye(dimension, dtype=complex)
        for ch in text:
            if ch not in cache:
                raise ValueError(f"letter {ch!r} is not {creator!r} or {annihilator!r}")
            image = image * cache[ch] if exact else image @ cache[ch]
        value = coeff
        if isinstance(value, Fraction):
            value = sp.Rational(value.numerator, value.denominator) if exact else float(value)
        total += value * image
    return total


def fock_action(
    poly,
    state,
    annihilator="d",
    creator="x",
    weighted=False,
):
    """Apply a Fock operator to a finitely supported state.

    Parameters
    ----------
    poly : NCPoly or dict
        Polynomial.
    state : dict of int to rational
        Number-basis coefficients.
    annihilator, creator : str, optional
        Letters.
    weighted : bool, optional
        Square-root factors when true.

    Returns
    -------
    dict of int to rational
    """
    dimension = max(state, default=-1) + 2
    matrix = fock_matrix(poly, max(dimension, 1), annihilator, creator, weighted, exact=True)
    out = {}
    for index, value in state.items():
        for row in range(matrix.rows):
            entry = matrix[row, index] if index < matrix.cols else 0
            if entry:
                out[row] = out.get(row, 0) + entry * value
    return {index: value for index, value in out.items() if value != 0}


def _coeff_number(coeff, backend):
    if isinstance(coeff, Fraction):
        if backend == "sympy":
            return sp.Rational(coeff.numerator, coeff.denominator)
        return float(coeff)
    if backend == "sympy":
        return sp.sympify(coeff)
    return complex(coeff)


def evaluate_matrices(poly, images, identity=None, backend="numpy"):
    """Evaluate a polynomial after substituting matrices for letters.

    The rightmost letter acts first, so the matrix of a word is the product
    of the letter matrices in word order. The SymPy backend keeps exact
    entries.

    Parameters
    ----------
    poly : NCPoly or dict
        Polynomial.
    images : dict of str to matrix
        Matrix of each letter.
    identity : matrix, optional
        Identity matrix. Built from the first image when omitted.
    backend : str, optional
        ``"numpy"`` or ``"sympy"``.

    Returns
    -------
    matrix
    """
    if backend not in {"numpy", "sympy"}:
        raise ValueError("backend must be 'numpy' or 'sympy'")
    terms = poly.terms if isinstance(poly, NCPoly) else poly
    if identity is None:
        sample = next(iter(images.values()))
        size = sample.shape[0]
        identity = sp.eye(size) if backend == "sympy" else np.eye(size, dtype=complex)
    total = identity * 0
    for text, coeff in terms.items():
        image = identity
        for ch in text:
            if ch not in images:
                raise ValueError(f"letter {ch!r} has no matrix image")
            image = image * images[ch] if backend == "sympy" else image @ images[ch]
        total = total + _coeff_number(coeff, backend) * image
    return total


def evaluate_operators(poly, images, argument):
    """Evaluate a polynomial of operators on an argument.

    Operators are composed right to left, matching :func:`act_differential`.

    Parameters
    ----------
    poly : NCPoly or dict
        Polynomial.
    images : dict of str to callable
        Action of each letter.
    argument :
        Input of the operators.

    Returns
    -------
    value
        Sum of the evaluated terms.
    """
    terms = poly.terms if isinstance(poly, NCPoly) else poly
    total = 0
    for text, coeff in terms.items():
        image = argument
        for ch in reversed(text):
            if ch not in images:
                raise ValueError(f"letter {ch!r} has no operator image")
            image = images[ch](image)
        total = total + coeff * image
    return total


def sl2_irrep(dimension, exact=True):
    """Irreducible ``sl(2)`` matrices ``(E, F, H)`` of size ``dimension``.

    The basis is ``|j, m>`` with ``dimension = 2j + 1`` and
    ``m = j, j-1, ..., -j``. The relations are ``[H, E] = 2E``,
    ``[H, F] = -2F``, and ``[E, F] = H``.

    Parameters
    ----------
    dimension : int
        Representation dimension.
    exact : bool, optional
        SymPy matrices when true, otherwise NumPy arrays.

    Returns
    -------
    tuple
        ``(E, F, H)``.
    """
    if dimension < 1:
        raise ValueError("dimension must be positive")
    j = sp.Rational(dimension - 1, 2)
    if exact:
        raising = sp.zeros(dimension)
        lowering = sp.zeros(dimension)
        cartan = sp.zeros(dimension)
    else:
        raising = np.zeros((dimension, dimension), dtype=float)
        lowering = np.zeros((dimension, dimension), dtype=float)
        cartan = np.zeros((dimension, dimension), dtype=float)
    for index in range(dimension):
        m = j - index
        cartan_value = 2 * m
        if exact:
            cartan[index, index] = cartan_value
        else:
            cartan[index, index] = float(cartan_value)
        if index > 0:
            value = sp.sqrt((j - m) * (j + m + 1))
            # E raises m, which moves to the previous basis index.
            if exact:
                raising[index - 1, index] = value
            else:
                raising[index - 1, index] = float(value)
        if index + 1 < dimension:
            value = sp.sqrt((j + m) * (j - m + 1))
            if exact:
                lowering[index + 1, index] = value
            else:
                lowering[index + 1, index] = float(value)
    return raising, lowering, cartan


def casimir_matrix(e, f, h):
    """Casimir matrix ``H^2 + 2 H + 4 F E``.

    On the irreducible representation of dimension ``n`` this equals
    ``(n^2 - 1) I``.

    Parameters
    ----------
    e, f, h : matrix
        Representation matrices.

    Returns
    -------
    matrix
    """
    return h * h + 2 * h + 4 * f * e


def tensor_product_matrices(a, b):
    """Kronecker product of two matrices.

    Parameters
    ----------
    a, b : matrix
        SymPy or NumPy matrices.

    Returns
    -------
    matrix
    """
    if isinstance(a, sp.MatrixBase) or isinstance(b, sp.MatrixBase):
        return sp.kronecker_product(sp.Matrix(a), sp.Matrix(b))
    return np.kron(a, b)


def clebsch_gordan_decomposition(dim_a, dim_b) -> list[int]:
    """Dimensions of the irreps in a tensor product of ``sl(2)`` irreps.

    The dimensions run from ``|dim_a - dim_b| + 1`` to ``dim_a + dim_b - 1``
    in steps of 2.

    Parameters
    ----------
    dim_a, dim_b : int
        Factor dimensions.

    Returns
    -------
    list of int
    """
    start = abs(dim_a - dim_b) + 1
    stop = dim_a + dim_b - 1
    return list(range(start, stop + 1, 2))

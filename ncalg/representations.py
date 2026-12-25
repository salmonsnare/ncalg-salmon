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


def evaluate_matrices(poly, images, identity=None, backend: str = "numpy"):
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


def _as_spin(value, name):
    spin = sp.Rational(value)
    if spin < 0 or (2 * spin) != int(2 * spin):
        raise ValueError(f"{name} must be a nonnegative integer or half-integer")
    return spin


def clebsch_gordan(j1, j2, j, m1, m2, m, exact=True):
    """Clebsch–Gordan coefficient ``<j1 m1, j2 m2 | j m>``.

    The Condon–Shortley phase convention is used. Spins may be integers or
    half-integers. The coefficient is zero when ``m != m1 + m2``. A failure
    of the triangle condition or of a magnetic bound raises ``ValueError``.

    Parameters
    ----------
    j1, j2, j, m1, m2, m : rational
        Angular momenta and magnetic numbers.
    exact : bool, optional
        Return a SymPy value when true, otherwise a float.

    Returns
    -------
    coefficient
    """
    from sympy.physics.wigner import clebsch_gordan as wigner_cg

    j1 = _as_spin(j1, "j1")
    j2 = _as_spin(j2, "j2")
    j = _as_spin(j, "j")
    m1, m2, m = sp.Rational(m1), sp.Rational(m2), sp.Rational(m)
    if abs(m1) > j1 or abs(m2) > j2 or abs(m) > j:
        raise ValueError("magnetic number outside its spin range")
    if (j1 - m1) != int(j1 - m1) or (j2 - m2) != int(j2 - m2) or (j - m) != int(j - m):
        raise ValueError("magnetic number is incompatible with its spin")
    if j < abs(j1 - j2) or j > j1 + j2 or (j1 + j2 + j) != int(j1 + j2 + j):
        raise ValueError("spins violate the triangle condition")
    if m != m1 + m2:
        value = sp.Integer(0)
    else:
        value = sp.simplify(wigner_cg(j1, j2, j, m1, m2, m))
    return value if exact else float(value)


def clebsch_gordan_intertwiner(dim_a, dim_b, dim_target, exact=True):
    """Intertwiner onto the summand of dimension ``dim_target``.

    Columns are the coupled basis ``|j m>`` with ``m = j, j-1, ..., -j``,
    matching :func:`sl2_irrep`. Rows follow the Kronecker product basis of
    the two factors, with the first factor as the outer index. The matrix
    ``C`` satisfies ``rho_tensor(X) C = C rho_target(X)``.

    Parameters
    ----------
    dim_a, dim_b, dim_target : int
        Factor and target dimensions.
    exact : bool, optional
        SymPy matrix when true.

    Returns
    -------
    matrix
    """
    if dim_target not in clebsch_gordan_decomposition(dim_a, dim_b):
        raise ValueError("target dimension is not a summand of the tensor product")
    j1 = sp.Rational(dim_a - 1, 2)
    j2 = sp.Rational(dim_b - 1, 2)
    j = sp.Rational(dim_target - 1, 2)
    rows = dim_a * dim_b
    columns = dim_target
    matrix = sp.zeros(rows, columns)
    for column in range(columns):
        m = j - column
        for left in range(dim_a):
            m1 = j1 - left
            for right in range(dim_b):
                m2 = j2 - right
                matrix[left * dim_b + right, column] = clebsch_gordan(
                    j1, j2, j, m1, m2, m, exact=True
                )
    if exact:
        return matrix
    return np.array(matrix.tolist(), dtype=float)


def decompose_tensor_product(dim_a, dim_b, exact=True):
    """Intertwiners for every summand of a tensor product.

    Parameters
    ----------
    dim_a, dim_b : int
        Factor dimensions.
    exact : bool, optional
        SymPy matrices when true.

    Returns
    -------
    list of tuple
        Pairs ``(dimension, intertwiner)``.
    """
    return [
        (dimension, clebsch_gordan_intertwiner(dim_a, dim_b, dimension, exact=exact))
        for dimension in clebsch_gordan_decomposition(dim_a, dim_b)
    ]


def sl2_verma(weight, dimension, exact=True):
    """Truncated Verma module matrices ``(E, F, H)``.

    The basis is ``v, f v, ..., f^{dimension-1} v``. The last lowering step
    is truncated: ``F`` sends the last basis vector to zero. Raising and the
    Cartan action follow ``H f^k v = (weight - 2 k) f^k v`` and
    ``E f^k v = k (weight - k + 1) f^{k-1} v``.

    Parameters
    ----------
    weight : rational
        Highest weight.
    dimension : int
        Truncation length.
    exact : bool, optional
        SymPy matrices when true.

    Returns
    -------
    tuple
        ``(E, F, H)``.
    """
    if dimension < 1:
        raise ValueError("dimension must be positive")
    weight = sp.sympify(weight)
    if exact:
        raising = sp.zeros(dimension)
        lowering = sp.zeros(dimension)
        cartan = sp.zeros(dimension)
    else:
        raising = np.zeros((dimension, dimension), dtype=float)
        lowering = np.zeros((dimension, dimension), dtype=float)
        cartan = np.zeros((dimension, dimension), dtype=float)
    for index in range(dimension):
        value = weight - 2 * index
        cartan[index, index] = value if exact else float(value)
        if index + 1 < dimension:
            lowering[index + 1, index] = 1 if exact else 1.0
        if index > 0:
            coeff = index * (weight - index + 1)
            raising[index - 1, index] = coeff if exact else float(coeff)
    return raising, lowering, cartan


def sl2_finite_quotient_weight(dimension):
    """Highest weight ``dimension - 1`` of the irreducible module.

    Parameters
    ----------
    dimension : int
        Representation dimension.

    Returns
    -------
    int
    """
    if dimension < 1:
        raise ValueError("dimension must be positive")
    return dimension - 1


def sl2_verma_action(poly, weight, dimension, e="e", f="f", h="h"):
    """Evaluate an ``sl_2`` polynomial on a truncated Verma module.

    Parameters
    ----------
    poly : NCPoly or dict
        Polynomial.
    weight : rational
        Highest weight.
    dimension : int
        Truncation length.
    e, f, h : str
        Generator letters.

    Returns
    -------
    sympy.Matrix
    """
    raising, lowering, cartan = sl2_verma(weight, dimension, exact=True)
    return evaluate_matrices(
        poly, {e: raising, f: lowering, h: cartan}, backend="sympy"
    )


def clifford_spin_dimension(n):
    """Spinor dimension ``2 ** (n // 2)``.

    Parameters
    ----------
    n : int
        Number of Clifford generators.

    Returns
    -------
    int
    """
    if n < 1:
        raise ValueError("n must be positive")
    return 2 ** (n // 2)


def _diagonal_form(n, form):
    if form is None:
        return [1] * n
    if isinstance(form, dict):
        raise ValueError("clifford_gamma supports a diagonal form only")
    values = list(form)
    if len(values) != n:
        raise ValueError("diagonal form must have one entry per generator")
    return values


def clifford_gamma(n, form=None, exact=True):
    """Gamma matrices for the Clifford algebra of a diagonal form.

    The default form is Euclidean, ``g(e_i, e_i) = 1``. Matrices are built
    from the Pauli matrices by the recursion that tensors each previous
    generator with ``s1`` and appends the chirality matrix. For ``n = 2``
    the matrices are the Pauli matrices ``s1`` and ``s2``. A non-unit
    diagonal entry ``g`` rescales the corresponding matrix by ``sqrt(g)``.

    Parameters
    ----------
    n : int
        Number of generators.
    form : sequence, optional
        Diagonal quadratic form. The default is Euclidean.
    exact : bool, optional
        SymPy matrices when true.

    Returns
    -------
    list of matrix
    """
    diagonal = _diagonal_form(n, form)
    s1, s2 = __import__("ncalg.category", fromlist=["pauli_matrices"]).pauli_matrices()
    s3 = sp.Matrix([[1, 0], [0, -1]])
    gammas = []
    if n == 1:
        gammas = [sp.Matrix([[1]])]
    else:
        pairs = n // 2
        for index in range(pairs):
            block = []
            for previous in range(index):
                block.append(s3)
            block.append(s1 if True else s1)
            # Build by successive Kronecker products.
            left = sp.eye(1)
            factors_left = index
            factors_right = pairs - index - 1
            matrix_first = sp.eye(1)
            for _ in range(factors_left):
                matrix_first = sp.kronecker_product(matrix_first, s3)
            matrix_first = sp.kronecker_product(matrix_first, s1)
            for _ in range(factors_right):
                matrix_first = sp.kronecker_product(matrix_first, sp.eye(2))
            matrix_second = sp.eye(1)
            for _ in range(factors_left):
                matrix_second = sp.kronecker_product(matrix_second, s3)
            matrix_second = sp.kronecker_product(matrix_second, s2)
            for _ in range(factors_right):
                matrix_second = sp.kronecker_product(matrix_second, sp.eye(2))
            gammas.extend([matrix_first, matrix_second])
        if n % 2:
            chirality = sp.eye(1)
            for _ in range(pairs):
                chirality = sp.kronecker_product(chirality, s3)
            gammas.append(chirality)
    scaled = []
    for matrix, value in zip(gammas, diagonal):
        factor = sp.sqrt(value)
        scaled.append(matrix * factor)
    if exact:
        return scaled
    return [np.array(matrix.tolist(), dtype=complex) for matrix in scaled]


def clifford_spin_matrix(poly, n=None, letters=None, form=None, exact=True):
    """Evaluate a Clifford polynomial in the spin representation.

    Parameters
    ----------
    poly : NCPoly or dict
        Polynomial.
    n : int, optional
        Number of generators. Inferred from ``letters`` when omitted.
    letters : str, optional
        Generator letters. Default ``a``, ``b``, ``c``, ...
    form : sequence, optional
        Diagonal form.
    exact : bool, optional
        SymPy matrix when true.

    Returns
    -------
    matrix
    """
    if letters is None:
        if n is None:
            raise ValueError("clifford_spin_matrix needs n or letters")
        letters = "".join(chr(ord("a") + i) for i in range(n))
    if n is None:
        n = len(letters)
    gammas = clifford_gamma(n, form=form, exact=True)
    images = dict(zip(letters, gammas))
    matrix = evaluate_matrices(poly, images, backend="sympy")
    if exact:
        return matrix
    return np.array(matrix.tolist(), dtype=complex)


def q_integer(n, q):
    """Quantum integer ``(q^n - q^{-n}) / (q - q^{-1})``.

    Parameters
    ----------
    n : int
        Index.
    q : coefficient
        Parameter with ``q^2 != 1``.

    Returns
    -------
    coefficient
    """
    q = sp.sympify(q)
    if q**2 == 1:
        raise ValueError("q^2 must not equal 1")
    return sp.simplify((q**n - q ** (-n)) / (q - q ** (-1)))


def quantum_sl2_irrep(dimension, q, exact=True):
    """Irreducible ``U_q(sl_2)`` matrices ``(E, F, K, Kinv)``.

    The basis is ordered from the highest weight downward. ``K`` is diagonal
    with entries ``q^{dimension-1}, q^{dimension-3}, ..., q^{1-dimension}``.
    ``F`` lowers the basis index by one, and ``E`` raises it with coefficient
    ``[i]_q [dimension - i]_q``. As ``q`` tends to 1, ``E`` and ``F`` tend to
    the classical matrices only after the square-root normalisation of
    :func:`sl2_irrep`; for dimension 2 the matrices already agree.

    Parameters
    ----------
    dimension : int
        Module dimension.
    q : coefficient
        Parameter with ``q^2 != 1``.
    exact : bool, optional
        SymPy matrices when true.

    Returns
    -------
    tuple
        ``(E, F, K, Kinv)``.
    """
    if dimension < 1:
        raise ValueError("dimension must be positive")
    q = sp.sympify(q)
    if q**2 == 1:
        raise ValueError("q^2 must not equal 1")
    raising = sp.zeros(dimension)
    lowering = sp.zeros(dimension)
    cartan = sp.zeros(dimension)
    inverse = sp.zeros(dimension)
    for index in range(dimension):
        weight = q ** (dimension - 1 - 2 * index)
        cartan[index, index] = weight
        inverse[index, index] = 1 / weight
        if index + 1 < dimension:
            lowering[index + 1, index] = 1
        if index > 0:
            raising[index - 1, index] = q_integer(index, q) * q_integer(
                dimension - index, q
            )
    matrices = (raising, lowering, cartan, inverse)
    if exact:
        return matrices
    return tuple(np.array(matrix.tolist(), dtype=complex) for matrix in matrices)


def quantum_casimir_matrix(e, f, k, ki, q):
    """Quantum Casimir matrix of ``U_q(sl_2)``.

    The matrix is ``F E + (q K + q^{-1} K^{-1}) / (q - q^{-1})^2``.

    Parameters
    ----------
    e, f, k, ki : matrix
        Representation matrices.
    q : coefficient
        Parameter.

    Returns
    -------
    matrix
    """
    q = sp.sympify(q)
    scale = (q - 1 / q) ** 2
    return f * e + (q * k + (1 / q) * ki) / scale


def _as_sympy_matrix(matrix):
    if isinstance(matrix, sp.MatrixBase):
        return sp.Matrix(matrix)
    return sp.Matrix(np.array(matrix).tolist())


def weight_spaces(cartan, basis_matrices=None, tol=1e-12):
    """Eigenspaces of a diagonalisable Cartan matrix.

    Parameters
    ----------
    cartan : matrix
        SymPy or NumPy matrix.
    basis_matrices : optional
        Unused. Accepted so callers can pass a representation basis.
    tol : float, optional
        Numerical tolerance for NumPy eigenvalues.

    Returns
    -------
    dict
        Mapping from eigenvalue to a list of basis vectors.
    """
    del basis_matrices
    matrix = _as_sympy_matrix(cartan)
    if not matrix.is_diagonalizable():
        raise ValueError("Cartan matrix is not diagonalisable")
    spaces = {}
    for eigenvalue, _multiplicity, vectors in matrix.eigenvects():
        key = sp.simplify(eigenvalue)
        spaces[key] = [sp.Matrix(vector) for vector in vectors]
    del tol
    return spaces


def weight_multiplicities(cartan):
    """Multiplicities of the eigenvalues of a Cartan matrix.

    Parameters
    ----------
    cartan : matrix
        Diagonalisable matrix.

    Returns
    -------
    dict
    """
    return {weight: len(vectors) for weight, vectors in weight_spaces(cartan).items()}


def character(cartan, variable=None):
    """Character ``sum multiplicity(mu) * variable**mu``.

    Integer weights use the variable directly. A half-integer weight is
    written with the doubled exponent, so the documented convention for a
    half-integer spectrum is ``variable**(2 mu)``.

    Parameters
    ----------
    cartan : matrix
        Diagonalisable Cartan matrix.
    variable : sympy symbol, optional
        Character variable. Default ``z``.

    Returns
    -------
    sympy.Expr
    """
    symbol = sp.symbols("z") if variable is None else variable
    multiplicities = weight_multiplicities(cartan)
    half = any(sp.Rational(weight).q == 2 for weight in multiplicities if weight.is_rational)
    total = 0
    for weight, multiplicity in multiplicities.items():
        exponent = 2 * weight if half else weight
        total += multiplicity * symbol**exponent
    return sp.simplify(total)

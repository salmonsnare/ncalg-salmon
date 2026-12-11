"""Free associative algebra: noncommutative polynomials on a finite alphabet.

Words are Python strings. Each generator is one character. The empty word is
the unit. Coefficients are rational numbers.
"""

from __future__ import annotations

from fractions import Fraction


def _fraction(c):
    if isinstance(c, Fraction):
        return c
    return Fraction(c)


class NCPoly:
    """Polynomial in the free associative algebra.

    A term is a word (a string of generators) with a rational coefficient.
    The empty word ``""`` denotes the unit. The same representation is used
    for normal forms in the Weyl, Heisenberg, Toeplitz, and contact Weyl
    algebras.

    Parameters
    ----------
    terms : mapping of str to rational, optional
        Dictionary ``word -> coefficient``. Coefficients equal to zero are
        omitted.

    Examples
    --------
    >>> from ncalg import word
    >>> word("dx") + word("")
    1*1 + 1*dx
    """

    def __init__(self, terms=None):
        self.terms = {}
        if terms:
            data = terms.terms if isinstance(terms, NCPoly) else terms
            for w, c in data.items():
                self._add_term(w, c)

    def _add_term(self, word, coeff):
        coeff = _fraction(coeff)
        total = self.terms.get(word, Fraction(0)) + coeff
        if total == 0:
            self.terms.pop(word, None)
        else:
            self.terms[word] = total

    def __eq__(self, other):
        if isinstance(other, NCPoly):
            return self.terms == other.terms
        if isinstance(other, dict):
            if set(self.terms) != set(other):
                return False
            return all(self.terms[w] == other[w] for w in self.terms)
        return NotImplemented

    def __bool__(self):
        return bool(self.terms)

    def __iter__(self):
        return iter(self.terms)

    def __len__(self):
        return len(self.terms)

    def __getitem__(self, word):
        return self.terms[word]

    def __contains__(self, word):
        return word in self.terms

    def get(self, word, default=0):
        """Return the coefficient of ``word``, or ``default`` if it is absent.

        Parameters
        ----------
        word : str
            Word whose coefficient is requested.
        default : rational, optional
            Value returned when ``word`` is not a term. Default is 0.

        Returns
        -------
        rational
        """
        return self.terms.get(word, default)

    def items(self):
        """Return ``(word, coefficient)`` pairs.

        Returns
        -------
        dict_items
        """
        return self.terms.items()

    def keys(self):
        """Return the words with a nonzero coefficient.

        Returns
        -------
        dict_keys
        """
        return self.terms.keys()

    def values(self):
        """Return the nonzero coefficients.

        Returns
        -------
        dict_values
        """
        return self.terms.values()

    def __add__(self, other):
        return add(self, other)

    def __radd__(self, other):
        return add(other, self)

    def __sub__(self, other):
        return add(self, other, -1)

    def __neg__(self):
        return scale(self, -1)

    def __mul__(self, other):
        if isinstance(other, (NCPoly, dict)):
            return mul(self, other)
        return scale(self, other)

    def __rmul__(self, other):
        if isinstance(other, (NCPoly, dict)):
            return mul(other, self)
        return scale(self, other)

    def __repr__(self):
        return format_poly(self)

    def __str__(self):
        return format_poly(self)


def word(text="", coeff=1):
    """Monomial ``coeff`` times the word ``text``.

    Parameters
    ----------
    text : str, optional
        Word. The empty string is the unit. Each character is one generator.
    coeff : rational, optional
        Coefficient. Default is 1.

    Returns
    -------
    NCPoly
    """
    return NCPoly({text: coeff})


def add(left, right, coeff=1):
    """Return ``left + coeff * right``.

    Parameters
    ----------
    left, right : NCPoly or dict
        Polynomials.
    coeff : rational, optional
        Scalar multiplier of ``right``. Default is 1.

    Returns
    -------
    NCPoly
    """
    out = NCPoly(left)
    terms = right.terms if isinstance(right, NCPoly) else right
    for w, a in terms.items():
        out._add_term(w, coeff * a)
    return out


def mul(left, right):
    """Concatenate words. The product is bilinear and noncommutative.

    Parameters
    ----------
    left, right : NCPoly or dict
        Polynomials in the free algebra.

    Returns
    -------
    NCPoly
    """
    lt = left.terms if isinstance(left, NCPoly) else left
    rt = right.terms if isinstance(right, NCPoly) else right
    out = NCPoly()
    for w1, a in lt.items():
        for w2, b in rt.items():
            out._add_term(w1 + w2, a * b)
    return out


def scale(poly, coeff):
    """Return ``coeff * poly``.

    Parameters
    ----------
    poly : NCPoly or dict
        Polynomial.
    coeff : rational
        Scalar.

    Returns
    -------
    NCPoly
    """
    terms = poly.terms if isinstance(poly, NCPoly) else poly
    out = NCPoly()
    for w, a in terms.items():
        out._add_term(w, coeff * a)
    return out


def comm(left, right):
    """Commutator ``left * right - right * left``.

    In an associative algebra the commutator satisfies the Jacobi identity.
    Reduction in a quotient is applied by the caller.

    Parameters
    ----------
    left, right : NCPoly or dict
        Polynomials.

    Returns
    -------
    NCPoly
    """
    return add(mul(left, right), mul(right, left), -1)


def power(poly, exponent, reducer=None):
    """Return ``poly`` to the ``exponent``, reducing after each multiplication.

    Parameters
    ----------
    poly : NCPoly or dict
        Base.
    exponent : int
        Nonnegative integer power.
    reducer : object, optional
        Object with a ``reduce`` method, such as a :class:`~ncalg.rewrite.Rewriter`
        or a quotient algebra. When omitted, the power is taken in the free algebra.

    Returns
    -------
    NCPoly
    """
    out = word("")
    for _ in range(exponent):
        out = mul(out, poly)
        if reducer is not None:
            out = reducer.reduce(out)
    return out


def substitute(poly, images):
    """Apply a monoid homomorphism on letters.

    Each generator is replaced by a word. One use is the map from the
    Heisenberg enveloping algebra to the Weyl algebra given by ``X -> d``,
    ``Y -> x``, and ``Z -> 1``.

    Parameters
    ----------
    poly : NCPoly or dict
        Polynomial.
    images : dict of str to str
        Image of each letter.

    Returns
    -------
    NCPoly
    """
    terms = poly.terms if isinstance(poly, NCPoly) else poly
    out = NCPoly()
    for w, c in terms.items():
        out._add_term("".join(images[ch] for ch in w), c)
    return out


def degree(poly):
    """Maximum word length, or ``-1`` for the zero polynomial.

    Word length is the filtration degree used for the associated graded
    algebras of the Weyl and Toeplitz algebras.

    Parameters
    ----------
    poly : NCPoly or dict
        Polynomial.

    Returns
    -------
    int
    """
    terms = poly.terms if isinstance(poly, NCPoly) else poly
    return max((len(w) for w in terms), default=-1)


def leading(poly):
    """Terms whose word length equals :func:`degree`.

    Parameters
    ----------
    poly : NCPoly or dict
        Polynomial.

    Returns
    -------
    NCPoly
        Leading part. Zero when ``poly`` is zero.
    """
    terms = poly.terms if isinstance(poly, NCPoly) else poly
    deg = degree(poly)
    return NCPoly({w: c for w, c in terms.items() if len(w) == deg})


def format_poly(poly):
    """Format a polynomial as ``coeff*word``, unit written ``1``.

    Terms are ordered by increasing word length, then lexicographically.
    A negative coefficient is printed inside its term, so the separator is
    always `` + ``.

    Parameters
    ----------
    poly : NCPoly or dict
        Polynomial.

    Returns
    -------
    str
        ``"0"`` when the polynomial is zero.
    """
    terms = poly.terms if isinstance(poly, NCPoly) else poly
    if not terms:
        return "0"
    parts = []
    for w in sorted(terms, key=lambda s: (len(s), s)):
        parts.append(f"{terms[w]}*{w or '1'}")
    return " + ".join(parts)


def rand_poly(alphabet, maxlen, nterms, rng, cmax=3):
    """Random noncommutative polynomial.

    Parameters
    ----------
    alphabet : str
        Generators. ``rng.choice`` reads one character at a time.
    maxlen : int
        Maximum word length, inclusive.
    nterms : int
        Number of random terms added. Cancellation may leave fewer.
    rng : random.Random
        Random generator. A fixed seed reproduces a sample.
    cmax : int, optional
        Coefficients are drawn from ``-cmax`` through ``cmax``. Zeros are
        skipped. Default is 3.

    Returns
    -------
    NCPoly
    """
    out = NCPoly()
    for _ in range(nterms):
        length = rng.randint(0, maxlen)
        text = "".join(rng.choice(alphabet) for _ in range(length))
        coeff = rng.randint(-cmax, cmax)
        if coeff:
            out = add(out, word(text, coeff))
    return out


def extend_derivation(poly, on_letters):
    """Extend a derivation from generators to a polynomial by the Leibniz rule.

    If ``D`` is given on letters, then ``D(ab) = D(a)b + a D(b)`` and
    ``D(1) = 0``. The contact-Weyl derivation with ``D(nu) = 2 nu^2``,
    ``D(x) = nu x``, and ``D(d) = nu d`` is this extension.

    Parameters
    ----------
    poly : NCPoly or dict
        Polynomial the derivation acts on.
    on_letters : dict of str to NCPoly or dict
        Image of each generator.

    Returns
    -------
    NCPoly
        The derivation applied to ``poly``, before any quotient reduction.
    """
    images = {ch: NCPoly(val) for ch, val in on_letters.items()}

    def on_word(text):
        acc = NCPoly()
        for i, ch in enumerate(text):
            acc = add(acc, mul(mul(word(text[:i]), images[ch]), word(text[i + 1 :])))
        return acc

    terms = poly.terms if isinstance(poly, NCPoly) else poly
    acc = NCPoly()
    for text, coeff in terms.items():
        acc = add(acc, on_word(text), coeff)
    return acc


def weighted_degree(text, weights):
    """Weighted length of a word.

    For the contact grading, ``deg(nu) = 2`` and ``deg(x) = deg(d) = 1``,
    and ``[tau, P] = nu * deg(P) * P`` on normal monomials.

    Parameters
    ----------
    text : str
        Word.
    weights : dict of str to int
        Weight of each letter. Missing letters have weight 0.

    Returns
    -------
    int
    """
    return sum(weights.get(ch, 0) for ch in text)


def stirling_second_kind(n, k):
    """Stirling number of the second kind ``S(n, k)``.

    In the Weyl algebra, ``(x d)^n = sum_k S(n, k) x^k d^k``.

    Parameters
    ----------
    n, k : int
        Nonnegative integers.

    Returns
    -------
    int
    """
    if k < 0 or n < 0 or k > n:
        return 0
    total = 0
    for j in range(k + 1):
        total += (-1) ** (k - j) * _binom(k, j) * j**n
    return total // _factorial(k)


def _binom(n, k):
    import math

    return math.comb(n, k)


def _factorial(n):
    import math

    return math.factorial(n)

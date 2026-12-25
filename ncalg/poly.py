"""Free associative algebra: noncommutative polynomials on a finite alphabet.

Words are Python strings. Each generator is one character. The empty word is
the unit. Coefficients may be rational numbers or SymPy expressions.

Exact rational coefficients are stored as :class:`fractions.Fraction`.
Symbolic coefficients are stored as cancelled SymPy expressions. A coefficient
is treated as zero, and the corresponding term is omitted, when
``sympy.cancel(sympy.expand(c)) == 0``. Identities that this does not detect,
such as ``sin(x)**2 + cos(x)**2 - 1``, are kept.
"""

from __future__ import annotations

from fractions import Fraction

import sympy as sp


def _from_rational_sympy(value):
    return Fraction(int(value.p), int(value.q))


def _as_coeff(c):
    """Convert ``c`` to a stored coefficient.

    ``int``, ``Fraction``, and ``sympy.Rational`` become ``Fraction``.
    Other SymPy expressions are expanded. A value that expands to zero
    becomes ``Fraction(0)``; callers omit that term.
    """
    if isinstance(c, Fraction):
        return c
    if isinstance(c, int):
        return Fraction(c)
    if isinstance(c, sp.Rational):
        return _from_rational_sympy(c)
    if isinstance(c, sp.Basic):
        expanded = sp.expand(c)
        if expanded == 0:
            return Fraction(0)
        cancelled = sp.cancel(expanded)
        if cancelled == 0:
            return Fraction(0)
        if cancelled.is_Rational:
            return _from_rational_sympy(cancelled)
        return cancelled
    try:
        return Fraction(c)
    except (TypeError, ValueError):
        pass
    try:
        return _as_coeff(sp.sympify(c))
    except (sp.SympifyError, TypeError, ValueError) as exc:
        raise TypeError(
            "coefficients must be int, Fraction, sympy.Rational, or a SymPy "
            f"expression; got {type(c).__name__}: {c!r}"
        ) from exc


def _is_zero(c):
    """Return whether ``c`` is zero under the package convention.

    Rational values use equality with zero. Other values are zero when
    ``sympy.expand(c) == 0``.
    """
    if isinstance(c, Fraction) or isinstance(c, int):
        return c == 0
    return sp.cancel(sp.expand(c)) == 0


def _to_sympy(c):
    if isinstance(c, Fraction):
        return sp.Rational(c.numerator, c.denominator)
    return c


def _add_coeff(left, right):
    if isinstance(left, Fraction) and isinstance(right, Fraction):
        return left + right
    return _as_coeff(_to_sympy(left) + _to_sympy(right))


def _mul_coeff(left, right):
    if isinstance(left, Fraction) and isinstance(right, Fraction):
        return left * right
    return _as_coeff(_to_sympy(left) * _to_sympy(right))


def _format_coeff(coeff):
    text = str(coeff)
    if isinstance(coeff, (Fraction, int)):
        return text
    if getattr(coeff, "is_Add", False) or " + " in text or " - " in text:
        return f"({text})"
    return text


def _hash_coeff(coeff):
    if isinstance(coeff, Fraction):
        return (coeff.numerator, coeff.denominator)
    if isinstance(coeff, int):
        return (coeff, 1)
    return ("sympy", sp.srepr(sp.expand(coeff)))


def _subs_mapping(mapping):
    converted = {}
    for key, value in mapping.items():
        converted[sp.symbols(key) if isinstance(key, str) else key] = value
    return converted


class NCPoly:
    """Polynomial in the free associative algebra.

    A term is a word (a string of generators) with a coefficient. Coefficients
    may be ``int``, ``Fraction``, ``sympy.Rational``, or a SymPy expression.
    Exact rationals are stored as ``Fraction``. The empty word ``""`` denotes
    the unit. The same representation is used for normal forms in the Weyl,
    Heisenberg, Toeplitz, and contact Weyl algebras.

    A coefficient is treated as zero when ``sympy.expand(c) == 0``, and that
    term is omitted from :attr:`terms`.

    Parameters
    ----------
    terms : mapping of str to coefficient, optional
        Dictionary ``word -> coefficient``. Coefficients that simplify to
        zero under the convention above are omitted.

    Examples
    --------
    >>> from ncalg import word
    >>> word("dx") + word("")
    1*1 + 1*dx
    """

    def __init__(self, terms=None, alphabet=None):
        self.terms = {}
        self.alphabet = alphabet
        if isinstance(terms, NCPoly) and alphabet is None:
            self.alphabet = terms.alphabet
        if terms:
            data = terms.terms if isinstance(terms, NCPoly) else terms
            for w, c in data.items():
                self._add_term(w, c)

    def _add_term(self, word, coeff):
        coeff = _as_coeff(coeff)
        total = _add_coeff(self.terms.get(word, Fraction(0)), coeff)
        if _is_zero(total):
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

    def __hash__(self):
        """Hash the canonical term dictionary.

        Equal polynomials have equal hashes. Rational coefficients are
        hashed as numerator-denominator pairs. Symbolic coefficients are
        hashed through ``sympy.srepr`` of the expanded expression, so
        ``hbar`` and ``1*hbar`` agree after storage.
        """
        items = []
        for text, coeff in self.terms.items():
            items.append((text, _hash_coeff(coeff)))
        names = None if self.alphabet is None else tuple(self.alphabet.names)
        return hash((names, frozenset(items)))

    def _repr_latex_(self):
        """LaTeX representation for Jupyter rich display.

        Returns
        -------
        str
            ``latex_poly`` wrapped in ``$...$``.
        """
        from ncalg.io import latex_poly

        return f"${latex_poly(self)}$"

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
        default : coefficient, optional
            Value returned when ``word`` is not a term. Default is 0.

        Returns
        -------
        coefficient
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
        try:
            return scale(self, other)
        except TypeError:
            return NotImplemented

    def __rmul__(self, other):
        if isinstance(other, (NCPoly, dict)):
            return mul(other, self)
        try:
            return scale(self, other)
        except TypeError:
            return NotImplemented

    def __repr__(self):
        return format_poly(self)

    def __str__(self):
        return format_poly(self)

    def subs(self, mapping):
        """Specialize symbolic coefficients and drop terms that become zero.

        Parameters
        ----------
        mapping : dict
            Substitution of parameters, as accepted by ``sympy.Expr.subs``.
            String keys are treated as symbol names.

        Returns
        -------
        NCPoly
            Polynomial with substituted coefficients. Exact rational results
            are stored as ``Fraction``. Terms whose coefficients satisfy
            ``sympy.expand(c) == 0`` after substitution are omitted.

        Examples
        --------
        >>> import sympy as sp
        >>> from ncalg import word
        >>> hbar = sp.symbols("hbar")
        >>> word("", hbar).subs({hbar: 1})
        1*1
        """
        return substitute_coefficients(self, mapping)


def word(text: str = "", coeff=1, alphabet=None) -> NCPoly:
    """Monomial ``coeff`` times the word ``text``.

    Parameters
    ----------
    text : str, optional
        Word. The empty string is the unit. Each character is one generator
        unless ``alphabet`` names multi-character generators.
    coeff : coefficient, optional
        Coefficient: ``int``, ``Fraction``, ``sympy.Rational``, or a SymPy
        expression. Default is 1.
    alphabet : Alphabet or sequence of str, optional
        Display alphabet. Multi-character names are interned before storage.

    Returns
    -------
    NCPoly
    """
    from ncalg.alphabet import coerce_alphabet

    alphabet = coerce_alphabet(alphabet)
    if alphabet is None or alphabet.one_character:
        return NCPoly({text: coeff}, alphabet=alphabet)
    if text and all(ch in alphabet._to_display for ch in text):
        encoded = text
    else:
        encoded = alphabet.encode_word(text) if text else ""
    return NCPoly({encoded: coeff}, alphabet=alphabet)


def add(left, right, coeff=1):
    """Return ``left + coeff * right``.

    Parameters
    ----------
    left, right : NCPoly or dict
        Polynomials.
    coeff : coefficient, optional
        Scalar multiplier of ``right``. Default is 1.

    Returns
    -------
    NCPoly
    """
    out = NCPoly(left)
    if out.alphabet is None and isinstance(right, NCPoly):
        out.alphabet = right.alphabet
    terms = right.terms if isinstance(right, NCPoly) else right
    for w, a in terms.items():
        out._add_term(w, _mul_coeff(_as_coeff(coeff), _as_coeff(a)))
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
    if isinstance(left, NCPoly) and left.alphabet is not None:
        out.alphabet = left.alphabet
    elif isinstance(right, NCPoly):
        out.alphabet = right.alphabet
    for w1, a in lt.items():
        for w2, b in rt.items():
            out._add_term(w1 + w2, _mul_coeff(_as_coeff(a), _as_coeff(b)))
    return out


def scale(poly, coeff):
    """Return ``coeff * poly``.

    Parameters
    ----------
    poly : NCPoly or dict
        Polynomial.
    coeff : coefficient
        Scalar: ``int``, ``Fraction``, ``sympy.Rational``, or a SymPy
        expression.

    Returns
    -------
    NCPoly
    """
    terms = poly.terms if isinstance(poly, NCPoly) else poly
    out = NCPoly()
    if isinstance(poly, NCPoly):
        out.alphabet = poly.alphabet
    for w, a in terms.items():
        out._add_term(w, _mul_coeff(_as_coeff(coeff), _as_coeff(a)))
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


def substitute_coefficients(poly, mapping):
    """Specialize symbolic coefficients of a polynomial.

    Parameters
    ----------
    poly : NCPoly or dict
        Polynomial.
    mapping : dict
        Substitution of parameters, as accepted by ``sympy.Expr.subs``.
        String keys are treated as symbol names.

    Returns
    -------
    NCPoly
        Polynomial with substituted coefficients. See :meth:`NCPoly.subs`.
    """
    terms = poly.terms if isinstance(poly, NCPoly) else poly
    replacements = _subs_mapping(mapping)
    out = NCPoly()
    for w, c in terms.items():
        coeff = _as_coeff(c)
        value = coeff if isinstance(coeff, Fraction) else coeff.subs(replacements)
        out._add_term(w, value)
    return out


def _letter_image(letter, images):
    """Return the image of ``letter`` as an :class:`NCPoly`.

    Missing letters are left unchanged. String images are words, including
    the empty word for the unit.
    """
    if letter not in images:
        return word(letter)
    image = images[letter]
    if isinstance(image, str):
        return word(image)
    return NCPoly(image)


def substitute(poly, images):
    """Apply an algebra homomorphism on generators.

    Each generator is replaced by a word or by a polynomial. Letters missing
    from ``images`` are left unchanged. One use is the map from the
    Heisenberg enveloping algebra to the Weyl algebra given by ``X -> d``,
    ``Y -> x``, and ``Z -> 1``. Images that are sums, such as ``x -> x + d``,
    are multiplied letter by letter in word order. The result is not reduced;
    callers reduce in the target quotient.

    Parameters
    ----------
    poly : NCPoly or dict
        Polynomial.
    images : dict of str to str or NCPoly
        Image of each letter. A string is a word; the empty string is the
        unit. An :class:`NCPoly` image may be a sum or a scalar multiple.

    Returns
    -------
    NCPoly
        Substituted polynomial in the free algebra.

    Examples
    --------
    >>> from ncalg import substitute, word
    >>> substitute(word("xx"), {"x": word("x") + word("d")})
    1*xx + 1*xd + 1*dx + 1*dd
    """
    terms = poly.terms if isinstance(poly, NCPoly) else poly
    if images and all(isinstance(image, str) for image in images.values()):
        out = NCPoly()
        for text, coeff in terms.items():
            out._add_term("".join(images.get(ch, ch) for ch in text), coeff)
        return out
    out = NCPoly()
    for text, coeff in terms.items():
        image = word("")
        for ch in text:
            image = mul(image, _letter_image(ch, images))
        out = add(out, image, coeff)
    return out


def substitute_letters(poly, images):
    """Alias of :func:`substitute` with the general polynomial images.

    Parameters
    ----------
    poly : NCPoly or dict
        Polynomial.
    images : dict of str to str or NCPoly
        Image of each letter.

    Returns
    -------
    NCPoly
    """
    return substitute(poly, images)


def reverse(poly):
    """Reverse every word. Anti-automorphism of the free algebra.

    Coefficients are unchanged, including symbolic coefficients. The empty
    word is fixed. The identities ``reverse(reverse(p)) == p`` and
    ``reverse(p * q) == reverse(q) * reverse(p)`` hold.

    Parameters
    ----------
    poly : NCPoly or dict
        Polynomial.

    Returns
    -------
    NCPoly

    Examples
    --------
    >>> from ncalg import reverse, word
    >>> reverse(word("dx") + word(""))
    1*1 + 1*xd
    """
    terms = poly.terms if isinstance(poly, NCPoly) else poly
    out = NCPoly()
    if isinstance(poly, NCPoly):
        out.alphabet = poly.alphabet
    for text, coeff in terms.items():
        out._add_term(text[::-1], coeff)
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


_SUPERSCRIPT = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


def pretty_poly(poly, unicode=True) -> str:
    """Pretty-print a polynomial.

    Unicode output uses superscript exponents. The ASCII fallback writes
    ``x^2``. This printer does not replace :func:`format_poly`.

    Parameters
    ----------
    poly : NCPoly or dict
        Polynomial.
    unicode : bool, optional
        When true, use superscript digits. Default true.

    Returns
    -------
    str
    """
    terms = poly.terms if isinstance(poly, NCPoly) else poly
    alphabet = poly.alphabet if isinstance(poly, NCPoly) else None
    if not terms:
        return "0"
    parts = []
    for text in sorted(terms, key=lambda item: (len(item), item)):
        letters = list(text)
        if alphabet is not None and not alphabet.one_character:
            letters = [alphabet.display_name(ch) for ch in text]
        word_parts = []
        i = 0
        while i < len(letters):
            j = i + 1
            while j < len(letters) and letters[j] == letters[i]:
                j += 1
            exponent = j - i
            name = letters[i]
            if exponent == 1:
                word_parts.append(name)
            elif unicode:
                word_parts.append(name + str(exponent).translate(_SUPERSCRIPT))
            else:
                word_parts.append(f"{name}^{exponent}")
            i = j
        body = "·".join(word_parts) if unicode and word_parts else " ".join(word_parts)
        if not text:
            body = "1"
        coeff = terms[text]
        parts.append(f"{_format_coeff(coeff)}*{body}")
    return " + ".join(parts)


def format_poly(poly):
    """Format a polynomial as ``coeff*word``, unit written ``1``.

    Terms are ordered by increasing word length, then lexicographically.
    A negative coefficient is printed inside its term, so the separator is
    always `` + ``. Rational coefficients keep the historical form, for
    example ``1*1 + 1*xd``. A symbolic coefficient that is a sum is wrapped
    in parentheses.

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
    alphabet = poly.alphabet if isinstance(poly, NCPoly) else None
    if not terms:
        return "0"
    parts = []
    for w in sorted(terms, key=lambda s: (len(s), s)):
        shown = w
        if alphabet is not None and not alphabet.one_character:
            shown = alphabet.decode_word(w)
        parts.append(f"{_format_coeff(terms[w])}*{shown or '1'}")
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


def parity(text, odd_letters):
    """Number of odd letters in a word, modulo 2.

    Parameters
    ----------
    text : str
        Word.
    odd_letters : str or collection of str
        Generators of odd parity. Letters not listed are even.

    Returns
    -------
    int
        ``0`` if the word is even, ``1`` if it is odd.
    """
    odd = set(odd_letters)
    return sum(1 for ch in text if ch in odd) % 2


def supercommutator(left, right, odd_letters):
    """Graded commutator ``a b - (-1)^{|a||b|} b a``.

    The bracket is computed on words and extended bilinearly. When both
    arguments are even it agrees with :func:`comm`. Two odd elements give
    the anticommutator. The result is not reduced.

    Parameters
    ----------
    left, right : NCPoly or dict
        Polynomials.
    odd_letters : str or collection of str
        Generators of odd parity.

    Returns
    -------
    NCPoly
    """
    lt = left.terms if isinstance(left, NCPoly) else left
    rt = right.terms if isinstance(right, NCPoly) else right
    out = NCPoly()
    for w1, a in lt.items():
        for w2, b in rt.items():
            sign = -1 if parity(w1, odd_letters) and parity(w2, odd_letters) else 1
            coeff = _mul_coeff(_as_coeff(a), _as_coeff(b))
            out._add_term(w1 + w2, coeff)
            out._add_term(w2 + w1, _mul_coeff(coeff, -sign))
    return out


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

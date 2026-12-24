"""LaTeX output, SymPy conversion, JSON serialization, and a polynomial parser.

Words remain strings of one-character generators. Rational coefficients stay
exact. Symbolic coefficients are SymPy expressions, stored with ``srepr`` in
JSON so that a round trip recovers the same expanded coefficient.
"""

from __future__ import annotations

import json
from fractions import Fraction

import sympy as sp

from ncalg.poly import NCPoly, _as_coeff, _is_zero, _to_sympy, add, mul, power, word


def _poly_terms(poly):
    return poly.terms if isinstance(poly, NCPoly) else poly


def _sorted_words(terms):
    return sorted(terms, key=lambda text: (len(text), text))


def _latex_coeff(coeff):
    if isinstance(coeff, Fraction):
        if coeff.denominator == 1:
            return str(coeff.numerator)
        sign = "-" if coeff < 0 else ""
        return rf"{sign}\frac{{{abs(coeff.numerator)}}}{{{coeff.denominator}}}"
    if isinstance(coeff, int):
        return str(coeff)
    return sp.latex(coeff)


def _latex_word(text, generator_names):
    if not text:
        return "1"
    parts = []
    i = 0
    while i < len(text):
        ch = text[i]
        j = i + 1
        while j < len(text) and text[j] == ch:
            j += 1
        name = generator_names.get(ch, ch) if generator_names else ch
        exponent = j - i
        if exponent == 1:
            parts.append(name)
        else:
            parts.append(rf"{name}^{{{exponent}}}")
        i = j
    return " ".join(parts)


def latex_poly(poly, generator_names=None) -> str:
    """Format a polynomial as LaTeX.

    Terms are ordered by increasing word length, then lexicographically.
    Repeated letters are written with exponents, rational coefficients as
    fractions, the unit as ``1``, and the zero polynomial as ``0``. A
    coefficient ``1`` is omitted on a non-unit term, and ``-1`` is written
    as a leading minus.

    Parameters
    ----------
    poly : NCPoly or dict
        Polynomial.
    generator_names : dict of str to str, optional
        LaTeX name of each generator. Missing letters are printed as
        themselves.

    Returns
    -------
    str

    Examples
    --------
    >>> from ncalg import latex_poly, word
    >>> from fractions import Fraction
    >>> latex_poly(2 * word("xxd") + word("", Fraction(1, 3)))
    '2 x^{2} d + \\\\frac{1}{3}'
    """
    terms = _poly_terms(poly)
    if not terms:
        return "0"
    chunks = []
    for index, text in enumerate(_sorted_words(terms)):
        coeff = terms[text]
        word_tex = _latex_word(text, generator_names)
        if isinstance(coeff, (Fraction, int)) and coeff < 0:
            sign = "-" if index == 0 else " - "
            abs_coeff = -coeff
        else:
            sign = "" if index == 0 else " + "
            abs_coeff = coeff
        if text == "":
            body = "1" if abs_coeff == 1 else _latex_coeff(abs_coeff)
        elif abs_coeff == 1:
            body = word_tex
        elif abs_coeff == -1:
            body = word_tex
            sign = "-" if index == 0 else " - "
        else:
            coeff_tex = _latex_coeff(abs_coeff)
            if isinstance(abs_coeff, sp.Basic) and (
                getattr(abs_coeff, "is_Add", False)
                or " + " in str(abs_coeff)
                or " - " in str(abs_coeff)
            ):
                coeff_tex = rf"\left({sp.latex(abs_coeff)}\right)"
            body = rf"{coeff_tex} {word_tex}"
        chunks.append(sign + body)
    return "".join(chunks)


def _letter_symbols(poly, symbols):
    letters = sorted({ch for text in _poly_terms(poly) for ch in text})
    if symbols is None:
        return {ch: sp.symbols(ch, commutative=False) for ch in letters}
    if isinstance(symbols, dict):
        mapping = {}
        for ch in letters:
            if ch in symbols:
                mapping[ch] = symbols[ch]
            elif sp.Symbol(ch) in symbols:
                mapping[ch] = symbols[sp.Symbol(ch)]
            else:
                mapping[ch] = sp.symbols(ch, commutative=False)
        return mapping
    mapping = {}
    for ch, symbol in zip(letters, symbols):
        mapping[ch] = symbol
    for ch in letters:
        mapping.setdefault(ch, sp.symbols(ch, commutative=False))
    return mapping


def to_sympy(poly, symbols=None) -> sp.Expr:
    """Convert a polynomial to a SymPy expression with noncommutative symbols.

    Generators become symbols with ``commutative=False``. Factor order is
    preserved: ``to_sympy(word("dx"))`` is ``d*x``, with ``d`` on the left.

    Parameters
    ----------
    poly : NCPoly or dict
        Polynomial.
    symbols : dict or sequence, optional
        Mapping from generator letters to SymPy symbols, or a sequence of
        symbols in alphabetical order of the letters that appear. Default
        creates a noncommutative symbol for each letter.

    Returns
    -------
    sympy.Expr
        ``0`` for the zero polynomial.
    """
    terms = _poly_terms(poly)
    if not terms:
        return sp.Integer(0)
    mapping = _letter_symbols(poly, symbols)
    acc = sp.Integer(0)
    for text in _sorted_words(terms):
        term = _to_sympy(terms[text])
        for ch in text:
            term = term * mapping[ch]
        acc = acc + term
    return acc


def _generator_map(generators, expr):
    nc_symbols = [s for s in expr.free_symbols if s.is_commutative is False]
    if generators is None:
        mapping = {}
        for symbol in nc_symbols:
            name = str(symbol)
            if len(name) != 1:
                raise ValueError(
                    "from_sympy needs one-character generator names, or an "
                    f"explicit generators map; got symbol {name!r}"
                )
            mapping[symbol] = name
        return mapping
    if isinstance(generators, dict):
        mapping = {}
        for key, value in generators.items():
            symbol = key if isinstance(key, sp.Symbol) else sp.symbols(str(key), commutative=False)
            mapping[symbol] = value
        return mapping
    names = list(generators)
    mapping = {}
    ordered = sorted(nc_symbols, key=lambda s: str(s))
    if len(names) == 1 and isinstance(generators, str):
        names = list(generators)
    for symbol, name in zip(ordered, names):
        mapping[symbol] = name
    return mapping


def from_sympy(expr, generators=None) -> NCPoly:
    """Expand a noncommutative SymPy expression into an :class:`~ncalg.poly.NCPoly`.

    Noncommutative symbols are generators. Commutative symbols and numbers
    become coefficients. The expression is expanded first, so
    ``from_sympy(to_sympy(p)) == p``.

    Parameters
    ----------
    expr : sympy expression
        Noncommutative polynomial expression.
    generators : dict or str, optional
        Map from SymPy symbols (or their names) to one-character generators,
        or a string of generator letters. Default uses each noncommutative
        symbol's name, which must then be a single character.

    Returns
    -------
    NCPoly
    """
    expr = sp.expand(sp.sympify(expr))
    mapping = _generator_map(generators, expr)

    def convert(node):
        node = sp.expand(node)
        if node == 0:
            return NCPoly()
        if node.is_commutative:
            return word("", node)
        if isinstance(node, sp.Add):
            acc = NCPoly()
            for arg in node.args:
                acc = add(acc, convert(arg))
            return acc
        if isinstance(node, sp.Mul):
            commutative, noncommutative = node.args_cnc()
            coeff = sp.Mul(*commutative) if commutative else sp.Integer(1)
            acc = word("", coeff)
            for factor in noncommutative:
                acc = mul(acc, convert(factor))
            return acc
        if isinstance(node, sp.Pow):
            base, exponent = node.args
            if exponent.is_Integer and int(exponent) >= 0:
                return power(convert(base), int(exponent))
            raise ValueError(
                f"from_sympy expects a nonnegative integer power; got {node!r}"
            )
        if isinstance(node, sp.Symbol):
            if node not in mapping:
                raise ValueError(f"no generator letter for symbol {node!r}")
            letter = mapping[node]
            if len(letter) != 1:
                raise ValueError(
                    f"generator letters must be one character; got {letter!r}"
                )
            return word(letter)
        raise ValueError(f"cannot convert SymPy node {node!r} to NCPoly")

    return convert(expr)


def _coeff_to_json(coeff):
    coeff = _as_coeff(coeff)
    if isinstance(coeff, Fraction):
        return f"{coeff.numerator}/{coeff.denominator}"
    return sp.srepr(coeff)


def _coeff_from_json(text):
    if not isinstance(text, str):
        raise ValueError(f"JSON coefficients must be strings; got {text!r}")
    if "/" in text or text.lstrip("-").isdigit():
        try:
            return Fraction(text)
        except ValueError:
            pass
    try:
        value = sp.sympify(text)
    except (sp.SympifyError, TypeError, ValueError) as exc:
        raise ValueError(f"cannot decode coefficient {text!r}") from exc
    return _as_coeff(value)


def to_json(poly) -> str:
    """Serialize a polynomial as JSON.

    Words are stored as strings. Rational coefficients are stored as
    ``"p/q"``. Symbolic coefficients are stored as ``sympy.srepr``.

    Parameters
    ----------
    poly : NCPoly or dict
        Polynomial.

    Returns
    -------
    str
        JSON object mapping each word to its coefficient string.
    """
    terms = _poly_terms(poly)
    payload = {text: _coeff_to_json(terms[text]) for text in _sorted_words(terms)}
    return json.dumps(payload, ensure_ascii=True, separators=(",", ":"))


def from_json(text) -> NCPoly:
    """Deserialize a polynomial written by :func:`to_json`.

    Parameters
    ----------
    text : str
        JSON object mapping words to coefficient strings.

    Returns
    -------
    NCPoly
    """
    payload = json.loads(text)
    if not isinstance(payload, dict):
        raise ValueError("JSON polynomial must be an object of word to coefficient")
    terms = {}
    for key, value in payload.items():
        if not isinstance(key, str):
            raise ValueError(f"JSON words must be strings; got {key!r}")
        coeff = _coeff_from_json(value)
        if not _is_zero(coeff):
            terms[key] = coeff
    return NCPoly(terms)


class _ParseError(ValueError):
    pass


class _Parser:
    def __init__(self, text, alphabet=None, symbols=None):
        self.text = text
        self.n = len(text)
        self.i = 0
        self.alphabet = None if alphabet is None else list(alphabet)
        self.alphabet_set = None if self.alphabet is None else set(self.alphabet)
        self.symbols = set(symbols or [])
        self.symbol_objects = {name: sp.symbols(name) for name in self.symbols}

    def error(self, message):
        raise _ParseError(f"{message} at position {self.i}")

    def skip(self):
        while self.i < self.n and self.text[self.i].isspace():
            self.i += 1

    def peek(self):
        self.skip()
        if self.i >= self.n:
            return ""
        return self.text[self.i]

    def parse(self):
        self.skip()
        if self.i >= self.n:
            self.error("empty expression")
        if self.text[self.i :].strip() == "0":
            self.i = self.n
            return NCPoly()
        poly = self.parse_sum()
        self.skip()
        if self.i < self.n:
            self.error("unexpected input")
        return poly

    def parse_sum(self):
        left = self.parse_product()
        while True:
            op = self.peek()
            if op not in ("+", "-"):
                return left
            self.i += 1
            right = self.parse_product()
            left = add(left, right, -1 if op == "-" else 1)

    def _starts_factor(self):
        ch = self.peek()
        if not ch:
            return False
        return ch.isalnum() or ch in "(_"

    def parse_product(self):
        left = self.parse_unary()
        while True:
            self.skip()
            if self.i < self.n and self.text[self.i] == "*":
                star_at = self.i
                self.i += 1
                if not self._starts_factor() and self.peek() not in ("+", "-"):
                    self.i = star_at
                    self.error("expected a factor after '*'")
                right = self.parse_unary()
                left = mul(left, right)
                continue
            if self.i < self.n and self.text[self.i] == "/":
                self.i += 1
                denom = self.parse_unary()
                if denom.terms.keys() != {""}:
                    self.error("division is allowed only by a scalar")
                coeff = denom.terms[""]
                if _is_zero(coeff):
                    self.error("division by zero")
                if isinstance(coeff, Fraction):
                    left = mul(left, word("", Fraction(1) / coeff))
                else:
                    left = mul(left, word("", 1 / _to_sympy(coeff)))
                continue
            if self._starts_factor():
                right = self.parse_unary()
                left = mul(left, right)
                continue
            return left

    def parse_unary(self):
        op = self.peek()
        if op == "+":
            self.i += 1
            return self.parse_unary()
        if op == "-":
            self.i += 1
            return -self.parse_unary()
        return self.parse_power()

    def parse_power(self):
        base = self.parse_atom()
        if self.peek() != "^":
            return base
        self.i += 1
        self.skip()
        sign = 1
        if self.peek() == "+":
            self.i += 1
        elif self.peek() == "-":
            self.i += 1
            sign = -1
        self.skip()
        if self.i >= self.n or not self.text[self.i].isdigit():
            self.error("expected an integer exponent")
        start = self.i
        while self.i < self.n and self.text[self.i].isdigit():
            self.i += 1
        exponent = sign * int(self.text[start : self.i])
        if exponent < 0:
            self.error("exponent must be nonnegative")
        return power(base, exponent)

    def parse_atom(self):
        ch = self.peek()
        if not ch:
            self.error("expected a factor")
        if ch == "(":
            self.i += 1
            inner = self.parse_sum()
            if self.peek() != ")":
                self.error("expected ')'")
            self.i += 1
            return inner
        if ch.isdigit():
            return self.parse_number()
        if ch.isalpha() or ch == "_":
            return self.parse_identifier()
        self.error(f"unexpected character {ch!r}")

    def parse_number(self):
        start = self.i
        while self.i < self.n and self.text[self.i].isdigit():
            self.i += 1
        numerator = int(self.text[start : self.i])
        self.skip()
        if self.i < self.n and self.text[self.i] == "/":
            slash = self.i
            self.i += 1
            self.skip()
            if self.i >= self.n or not self.text[self.i].isdigit():
                self.i = slash
                return word("", numerator)
            dstart = self.i
            while self.i < self.n and self.text[self.i].isdigit():
                self.i += 1
            denominator = int(self.text[dstart : self.i])
            if denominator == 0:
                self.error("division by zero")
            return word("", Fraction(numerator, denominator))
        return word("", numerator)

    def parse_identifier(self):
        start = self.i
        while self.i < self.n and (self.text[self.i].isalnum() or self.text[self.i] == "_"):
            self.i += 1
        name = self.text[start : self.i]
        if name in self.symbols:
            return word("", self.symbol_objects[name])
        if self.alphabet is None:
            if not all(ch.isalpha() or ch == "_" for ch in name):
                self.i = start
                self.error(f"invalid generator word {name!r}")
            return word(name)
        # Split a concatenation of alphabet names, longest match first.
        letters = sorted(self.alphabet, key=len, reverse=True)
        pieces = []
        rest = name
        while rest:
            match = next((letter for letter in letters if rest.startswith(letter)), None)
            if match is None:
                self.i = start
                self.error(f"unknown generator or symbol {name!r}")
            pieces.append(match)
            rest = rest[len(match) :]
        if any(len(piece) != 1 for piece in pieces):
            self.i = start
            self.error(
                "generators must be one character; "
                f"got {pieces!r} from {name!r}"
            )
        return word("".join(pieces))


def parse_poly(text, alphabet=None, symbols=None) -> NCPoly:
    """Parse a noncommutative polynomial expression.

    The grammar accepts sums of products, parentheses, nonnegative integer
    powers, rational coefficients ``p/q``, implicit multiplication such as
    ``2 x d``, and coefficient symbols listed in ``symbols``. Each character
    is one generator unless ``alphabet`` is given. The unit may be written
    ``1``. The output of :func:`~ncalg.poly.format_poly` is accepted, so
    ``parse_poly(format_poly(p)) == p`` for polynomials with rational
    coefficients. Symbolic coefficients printed by ``format_poly`` need the
    parameter names in ``symbols``.

    Parameters
    ----------
    text : str
        Expression to parse.
    alphabet : str or sequence of str, optional
        Allowed generators. Default: every letter is a generator.
    symbols : sequence of str, optional
        Names of coefficient symbols. Each name becomes a SymPy symbol.

    Returns
    -------
    NCPoly

    Raises
    ------
    ValueError
        If ``text`` is invalid. The message includes the position of the
        error.

    Examples
    --------
    >>> from ncalg import parse_poly, word, power
    >>> parse_poly("d*x") == word("dx")
    True
    >>> parse_poly("(x + d)^3") == power(word("x") + word("d"), 3)
    True
    """
    if not isinstance(text, str):
        raise ValueError("parse_poly expects a string")
    parser = _Parser(text, alphabet=alphabet, symbols=symbols)
    try:
        return parser.parse()
    except _ParseError:
        raise
    except ValueError as exc:
        raise ValueError(f"{exc} at position {parser.i}") from exc

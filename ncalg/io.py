"""LaTeX output, SymPy conversion, JSON serialization, and a polynomial parser.

Words remain strings of one-character generators. Rational coefficients stay
exact. Symbolic coefficients are SymPy expressions, stored with ``srepr`` in
JSON so that a round trip recovers the same expanded coefficient.
"""

from __future__ import annotations

import json
from fractions import Fraction

import sympy as sp

from typing import TYPE_CHECKING

from ncalg.poly import NCPoly, _as_coeff, _is_zero, _to_sympy, add, mul, power, word

if TYPE_CHECKING:
    from ncalg.rewrite import QuotientAlgebra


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


def _latex_word(text, generator_names, alphabet=None):
    if not text:
        return "1"
    letters = list(text)
    if alphabet is not None and not alphabet.one_character:
        letters = [alphabet.display_name(ch) for ch in text]
    parts = []
    i = 0
    while i < len(letters):
        ch = letters[i]
        j = i + 1
        while j < len(letters) and letters[j] == ch:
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
    alphabet = poly.alphabet if isinstance(poly, NCPoly) else None
    if not terms:
        return "0"
    chunks = []
    for index, text in enumerate(_sorted_words(terms)):
        coeff = terms[text]
        word_tex = _latex_word(text, generator_names, alphabet)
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
    alphabet = poly.alphabet if isinstance(poly, NCPoly) else None
    raw_letters = sorted({ch for text in _poly_terms(poly) for ch in text})
    if alphabet is not None and not alphabet.one_character:
        letters = raw_letters
        display = {ch: alphabet.display_name(ch) for ch in letters}
    else:
        letters = raw_letters
        display = {ch: ch for ch in letters}
    if symbols is None:
        return {ch: sp.symbols(display[ch], commutative=False) for ch in letters}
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
            if not name:
                raise ValueError(f"from_sympy got an empty symbol name: {symbol!r}")
            mapping[symbol] = name
        return mapping
    from ncalg.alphabet import Alphabet

    if isinstance(generators, Alphabet):
        generators = {name: name for name in generators.names}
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
    display_names = [mapping[symbol] for symbol in mapping]
    shared = None
    if any(len(name) != 1 for name in display_names):
        from ncalg.alphabet import Alphabet

        shared = Alphabet(sorted(set(display_names), key=display_names.index))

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
            if not isinstance(letter, str) or not letter:
                raise ValueError(f"generator names must be nonempty strings; got {letter!r}")
            if shared is None:
                return word(letter)
            return word(shared.intern_name(letter), alphabet=shared)
        raise ValueError(f"cannot convert SymPy node {node!r} to NCPoly")

    result = convert(expr)
    if shared is not None:
        result.alphabet = shared
    return result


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
    alphabet = poly.alphabet if isinstance(poly, NCPoly) else None
    if alphabet is not None and not alphabet.one_character:
        payload = {
            "alphabet": list(alphabet.names),
            "terms": {
                alphabet.decode_word(text): _coeff_to_json(terms[text])
                for text in _sorted_words(terms)
            },
        }
        return json.dumps(payload, ensure_ascii=True, separators=(",", ":"))
    payload = {text: _coeff_to_json(terms[text]) for text in _sorted_words(terms)}
    return json.dumps(payload, ensure_ascii=True, separators=(",", ":"))


def _order_to_json(order):
    if order is None:
        return None
    payload = {
        "kind": getattr(order, "kind", "deglex"),
        "alphabet": order.alphabet,
        "weights": dict(order.weights),
    }
    if getattr(order, "blocks", None):
        payload["blocks"] = list(order.blocks)
    if getattr(order, "eliminated", None):
        payload["eliminated"] = sorted(order.eliminated)
    return payload


def _order_from_json(payload, alphabet):
    from ncalg.rewrite import MonomialOrder, block_order, deglex, elim, lex, weighted_deglex

    if not payload:
        return deglex(alphabet)
    kind = payload.get("kind", "deglex")
    if kind == "lex":
        return lex(alphabet)
    if kind == "elim":
        return elim(alphabet, payload.get("eliminated", ""))
    if kind == "block":
        return block_order(payload.get("blocks", [alphabet]))
    weights = payload.get("weights")
    if weights and any(int(value) != 1 for value in weights.values()):
        return weighted_deglex(alphabet, weights)
    return MonomialOrder(alphabet, weights)


def _coeff_map_to_json(terms):
    return {text: _coeff_to_json(terms[text]) for text in sorted(terms, key=lambda item: (len(item), item))}


def algebra_to_json(algebra, order=None) -> str:
    """Serialize a quotient algebra.

    Parameters
    ----------
    algebra : QuotientAlgebra
        Algebra to store.
    order : MonomialOrder, optional
        Order recorded with the presentation. Default is degree-lexicographic
        order of the internal alphabet.

    Returns
    -------
    str
        JSON text.
    """
    display = getattr(algebra, "display_alphabet", None)
    payload = {
        "name": algebra.name,
        "alphabet": algebra.alphabet,
        "display_alphabet": None if display is None else list(display.names),
        "rules": {
            lhs: _coeff_map_to_json(rhs) for lhs, rhs in algebra.rewriter.rules.items()
        },
        "order": _order_to_json(order),
    }
    return json.dumps(payload, ensure_ascii=True, separators=(",", ":"))


def algebra_from_json(text) -> "QuotientAlgebra":
    """Deserialize a quotient algebra written by :func:`algebra_to_json`.

    Parameters
    ----------
    text : str
        JSON text.

    Returns
    -------
    QuotientAlgebra
    """
    from ncalg.alphabet import Alphabet
    from ncalg.rewrite import QuotientAlgebra, Rewriter

    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid algebra JSON: {exc}") from exc
    if not isinstance(payload, dict) or "alphabet" not in payload or "rules" not in payload:
        raise ValueError("algebra JSON must contain alphabet and rules")
    alphabet = payload["alphabet"]
    rules = {}
    for lhs, rhs in payload["rules"].items():
        if any(ch not in alphabet for ch in lhs):
            raise ValueError(f"rule left-hand side uses an undeclared letter: {lhs!r}")
        converted = {}
        for word_text, coeff in rhs.items():
            if any(ch not in alphabet for ch in word_text):
                raise ValueError(
                    f"rule right-hand side uses an undeclared letter: {word_text!r}"
                )
            converted[word_text] = _coeff_from_json(coeff)
        rules[lhs] = converted
    display = payload.get("display_alphabet")
    display_alphabet = Alphabet(display) if display else None
    return QuotientAlgebra(
        Rewriter(rules), alphabet, payload.get("name", ""), display_alphabet
    )


def rewriter_to_json(rewriter, alphabet) -> str:
    """Serialize a rewriting system.

    Parameters
    ----------
    rewriter : Rewriter
        System to store.
    alphabet : str
        Internal alphabet.

    Returns
    -------
    str
    """
    payload = {
        "alphabet": alphabet,
        "matcher": getattr(rewriter, "matcher", "scan"),
        "rules": {
            lhs: _coeff_map_to_json(rhs) for lhs, rhs in rewriter.rules.items()
        },
    }
    return json.dumps(payload, ensure_ascii=True, separators=(",", ":"))


def rewriter_from_json(text):
    """Deserialize a rewriting system.

    Parameters
    ----------
    text : str
        JSON text.

    Returns
    -------
    rewriter : Rewriter
    alphabet : str
    """
    from ncalg.rewrite import Rewriter

    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid rewriter JSON: {exc}") from exc
    algebra = algebra_from_json(
        json.dumps(
            {
                "alphabet": payload.get("alphabet"),
                "rules": payload.get("rules"),
                "name": "",
            }
        )
    )
    matcher = payload.get("matcher", "scan")
    return Rewriter(algebra.rewriter.rules, matcher=matcher), algebra.alphabet


def hom_to_json(hom) -> str:
    """Serialize an algebra homomorphism.

    Parameters
    ----------
    hom : AlgebraHom
        Homomorphism.

    Returns
    -------
    str
    """
    payload = {
        "source": json.loads(algebra_to_json(hom.source)),
        "target": json.loads(algebra_to_json(hom.target)),
        "images": {
            letter: _coeff_map_to_json(poly.terms) for letter, poly in hom.images.items()
        },
    }
    return json.dumps(payload, ensure_ascii=True, separators=(",", ":"))


def hom_from_json(text):
    """Deserialize a homomorphism written by :func:`hom_to_json`.

    Parameters
    ----------
    text : str
        JSON text.

    Returns
    -------
    AlgebraHom
    """
    from ncalg.morphisms import AlgebraHom
    from ncalg.poly import NCPoly

    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid homomorphism JSON: {exc}") from exc
    source = algebra_from_json(json.dumps(payload["source"]))
    target = algebra_from_json(json.dumps(payload["target"]))
    images = {}
    for letter, terms in payload["images"].items():
        images[letter] = NCPoly(
            {word_text: _coeff_from_json(coeff) for word_text, coeff in terms.items()}
        )
    return AlgebraHom(source, target, images)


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
    alphabet = None
    raw_terms = payload
    if "alphabet" in payload and "terms" in payload:
        from ncalg.alphabet import Alphabet

        alphabet = Alphabet(payload["alphabet"])
        raw_terms = payload["terms"]
        if not isinstance(raw_terms, dict):
            raise ValueError("JSON polynomial terms must be an object")
    terms = {}
    for key, value in raw_terms.items():
        if not isinstance(key, str):
            raise ValueError(f"JSON words must be strings; got {key!r}")
        coeff = _coeff_from_json(value)
        if not _is_zero(coeff):
            stored = key
            if alphabet is not None and not alphabet.one_character:
                pieces = key.split("*") if key else []
                stored = "".join(alphabet.intern_name(piece) for piece in pieces)
            terms[stored] = coeff
    return NCPoly(terms, alphabet=alphabet)


class _ParseError(ValueError):
    pass


class _Parser:
    def __init__(self, text, alphabet=None, symbols=None):
        from ncalg.alphabet import coerce_alphabet

        self.text = text
        self.n = len(text)
        self.i = 0
        self.alphabet_obj = coerce_alphabet(alphabet)
        self.alphabet = None if self.alphabet_obj is None else list(self.alphabet_obj.names)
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
        from ncalg.alphabet import tokenize_word

        try:
            pieces = tokenize_word(name, self.alphabet)
        except ValueError as exc:
            self.i = start
            self.error(str(exc))
        encoded = "".join(self.alphabet_obj.intern_name(piece) for piece in pieces)
        poly = word(encoded)
        if self.alphabet_obj is not None and not self.alphabet_obj.one_character:
            poly.alphabet = self.alphabet_obj
        return poly


def parse_poly(text: str, alphabet: str | None = None, symbols: list[str] | None = None) -> NCPoly:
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

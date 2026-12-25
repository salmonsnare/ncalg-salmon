"""Polynomial, I/O, substitution, and opposite-algebra examples."""

from fractions import Fraction

import sympy as sp

from ncalg import (
    Alphabet,
    format_poly,
    from_json,
    from_sympy,
    latex_poly,
    parse_poly,
    pretty_poly,
    reverse,
    substitute,
    to_json,
    to_sympy,
    weyl_a1,
    word,
)

# docs:example parse-and-latex
poly = parse_poly("2*x^2*d + 1/3")
assert poly == 2 * word("xxd") + word("", Fraction(1, 3))
assert latex_poly(poly) == r"\frac{1}{3} + 2 x^{2} d"
assert format_poly(poly) == "1/3*1 + 2*xxd"
# docs:end parse-and-latex

# docs:example sympy-json
expr = to_sympy(word("dx"))
assert from_sympy(expr) == word("dx")
assert from_json(to_json(poly)) == poly
# docs:end sympy-json

# docs:example substitute-reverse
hbar = sp.symbols("hbar")
image = substitute(word("dx"), {"d": word("d") + word("", hbar), "x": word("x")})
assert image == word("dx") + word("x", hbar)
assert reverse(word("dx")) == word("xd")
assert weyl_a1().reduce(word("dx") - word("xd")) == word("")
# docs:end substitute-reverse

# docs:example multi-character
alphabet = Alphabet(["x1", "d1"])
named = weyl_a1("x1", "d1")
reduced = named.reduce(parse_poly("d1*x1", alphabet=alphabet))
assert format_poly(reduced) == "1*1 + 1*x1*d1"
assert "²" in pretty_poly(word("xxd"))
# docs:end multi-character

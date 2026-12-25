"""Gallery: JSON and LaTeX round trips."""

from fractions import Fraction

from ncalg import from_json, latex_poly, parse_poly, to_json, word

poly = parse_poly("2*x^2*d + 1/3")
assert from_json(to_json(poly)) == poly
assert r"\frac{1}{3}" in latex_poly(poly)
assert poly == 2 * word("xxd") + word("", Fraction(1, 3))
print("pass io")

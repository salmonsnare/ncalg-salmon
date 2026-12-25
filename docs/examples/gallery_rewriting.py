"""Gallery: reduction in the Weyl algebra."""

from ncalg import format_poly, weyl_a1, word

algebra = weyl_a1()
normal = algebra.reduce(word("dx"))
assert format_poly(normal) == "1*1 + 1*xd"
print("pass rewriting")

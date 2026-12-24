"""Quickstart examples for the Sphinx documentation."""

from ncalg import comm, format_poly, heisenberg, weyl_a1, word

# docs:example weyl
A = weyl_a1()
assert format_poly(A.reduce(word("dx"))) == "1*1 + 1*xd"
assert format_poly(A.reduce(comm(word("d"), word("xx")))) == "2*x"
# docs:end weyl

# docs:example heisenberg
H = heisenberg()
assert format_poly(H.reduce(comm(word("X"), word("Y")))) == "1*Z"
# docs:end heisenberg

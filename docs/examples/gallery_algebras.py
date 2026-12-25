"""Gallery: a built-in algebra constructor."""

from ncalg import quantum_torus, word

torus = quantum_torus(2)
assert torus.reduce(word("yx")) == word("xy", 2)
print("pass algebras")

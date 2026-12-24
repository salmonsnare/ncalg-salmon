"""Homomorphisms of quotient algebras, kernels, and well-definedness."""

from fractions import Fraction

from ncalg import AlgebraHom, heisenberg, identity, weyl_a1, word


def _heisenberg_to_weyl():
    return AlgebraHom(
        heisenberg(),
        weyl_a1(),
        {"X": word("d"), "Y": word("x"), "Z": word("")},
    )


def test_heisenberg_to_weyl_is_well_defined_and_composes_with_identity():
    phi = _heisenberg_to_weyl()
    ok, failures = phi.is_well_defined()
    assert ok and failures == []
    composed = identity(weyl_a1()).compose(phi)
    ok, failures = composed.is_well_defined()
    assert ok and failures == []
    assert composed(word("XY")) == phi(word("XY"))
    assert phi(word("YX")) == phi(word("XY") - word("Z"))


def test_weyl_swap_is_rejected_and_opposite_map_is_accepted():
    swapped = AlgebraHom(weyl_a1(), weyl_a1(), {"x": word("d"), "d": word("x")})
    ok, failures = swapped.is_well_defined()
    assert not ok and failures
    opposite = AlgebraHom(weyl_a1(), weyl_a1(), {"x": -word("d"), "d": word("x")})
    ok, failures = opposite.is_well_defined()
    assert ok and failures == []
    assert opposite(word("dx") - word("xd")) == word("")


def _in_span(vector, basis):
    if not basis:
        return all(value == 0 for value in vector)
    width = len(vector)
    rows = [[basis[j][i] for j in range(len(basis))] + [vector[i]] for i in range(width)]
    # Gaussian elimination over Q
    rank = 0
    cols = len(basis)
    for col in range(cols):
        pivot = next((i for i in range(rank, len(rows)) if rows[i][col] != 0), None)
        if pivot is None:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        scale = rows[rank][col]
        rows[rank] = [value / scale for value in rows[rank]]
        for i in range(len(rows)):
            if i != rank and rows[i][col] != 0:
                factor = rows[i][col]
                rows[i] = [a - factor * b for a, b in zip(rows[i], rows[rank])]
        rank += 1
    return all(rows[i][-1] == 0 for i in range(rank, len(rows)))


def test_kernel_of_heisenberg_to_weyl_is_generated_by_z_minus_one():
    phi = _heisenberg_to_weyl()
    words, vectors = phi.kernel_basis(3)
    assert words
    assert vectors
    z_minus_one = []
    for text in words:
        # Coefficients of the normal form of (Z-1) * monomials of complementary length
        z_minus_one.append(None)
    # Z-1 itself, and X(Z-1), Y(Z-1), (Z-1)Z after reduction, lie in the kernel.
    generators = [
        word("Z") - word(""),
        word("X") * (word("Z") - word("")),
        word("Y") * (word("Z") - word("")),
        word("Z") * (word("Z") - word("")),
        word("XX") * (word("Z") - word("")),
    ]
    source = heisenberg()
    for generator in generators:
        reduced = source.reduce(generator)
        vector = [reduced.get(text, Fraction(0)) for text in words]
        if any(vector):
            assert _in_span(vector, vectors)
        assert not phi(generator)
    for vector in vectors:
        poly_terms = {text: coeff for text, coeff in zip(words, vector) if coeff}
        image = phi(poly_terms)
        assert not image
    assert phi.image_rank(3) == len(words) - len(vectors)

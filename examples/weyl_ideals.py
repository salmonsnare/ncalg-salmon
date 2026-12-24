"""Left and right ideals in the first Weyl algebra."""

from ncalg import (
    in_left_ideal,
    in_right_ideal,
    left_groebner_basis,
    right_groebner_basis,
    weyl_a1,
    word,
)


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)


algebra = weyl_a1()
left = left_groebner_basis(algebra, [word("x"), word("d")])
check("left ideal (x, d) contains 1", in_left_ideal(word(""), left, algebra))
only_d = left_groebner_basis(algebra, [word("d")])
check("left ideal (d) does not contain 1", not in_left_ideal(word(""), only_d, algebra))
check("left ideal (d) does not contain x", not in_left_ideal(word("x"), only_d, algebra))
right = right_groebner_basis(algebra, [word("x"), word("d")])
check("right ideal (x, d) contains 1", in_right_ideal(word(""), right, algebra))

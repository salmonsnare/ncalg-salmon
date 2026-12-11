"""Calculus operators, Pauli matrices, the Casimir, and a derivation that does not preserve the Weyl relation."""
import sympy as sp
from ncalg.category import (
    exponential_monomial, pauli_matrices, pauli_basis_rank,
    casimir_commutator, derivation_obstruction, hbar_leibniz_square, central_charge,
)
x = sp.symbols('x'); I = sp.I
ok = True
def check(name, c):
    global ok
    print(('PASS ' if c else 'FAIL ') + name); ok = ok and bool(c)
tests = [sp.Integer(1), x, x**2/2, x**3 + 2*x, x**5 - x**2 + 7]
D = lambda p: sp.diff(p, x)
J = lambda p: sp.integrate(p, (x, 0, x))
dl = lambda p: sp.Integer(p.subs(x, 0))
check('C1 u*v=1', all(sp.simplify(D(J(p)) - p) == 0 for p in tests))
check('C1 v*u=1-δ', all(sp.simplify(J(D(p)) - (p - dl(p))) == 0 for p in tests))
check('C1 u*δ=0, δ*v=0', all(D(dl(p)) == 0 and dl(J(p)) == 0 for p in tests))
# C2: e_n = x^n/n!
e = lambda n: exponential_monomial(n, x)
check('C2 d/dx e_n = e_{n-1}, ∫ e_n = e_{n+1}', all(sp.simplify(D(e(n)) - (e(n-1) if n > 0 else 0)) == 0 and sp.simplify(J(e(n)) - e(n+1)) == 0 for n in range(0, 8)))
s1, s2 = pauli_matrices()
check('C3 Pauli relations and basis of M(2;C)', s1**2 == sp.eye(2) and s2**2 == sp.eye(2) and s1*s2 == -s2*s1 and pauli_basis_rank() == 4)
# d^2 x^2 with [d, x] = hbar, written in the normal order x^i d^j.
h = sp.symbols('hbar'); f = sp.Function('f')
dd = lambda p, n=1: sp.diff(p, x, n)
# d acts as hbar d/dx and x acts by multiplication.
lhs = lambda g: h**2*dd(x**2*g, 2)
a_, b_, c_ = sp.symbols('a_ b_ c_')
# ∂^2 x^2 = x^2 ∂^2 + 4ħ x ∂ + 2ħ^2
rhs = lambda g: x**2*h**2*dd(g, 2) + 4*h*x*h*dd(g) + 2*h**2*g
g = sp.Function('g')(x)
check('C4 d^2 x^2 = x^2 d^2 + 4 hbar x d + 2 hbar^2, with coefficients polynomial in hbar', hbar_leibniz_square(g, x, h) == 0)
# C5: Casimir
X, Y, Z = sp.symbols('X Y Z', commutative=False)
def comm(a, b): return sp.expand(a*b - b*a)
# With [Y, X] = -Z and [Z, X] = Y, the commutator of the Casimir with X vanishes.
# [Y^2,X] = Y[Y,X]+[Y,X]Y = -(YZ+ZY); [Z^2,X] = Z[Z,X]+[Z,X]Z = ZY+YZ
rels = {'XY': 'YX+Z'}
check('C5 [Casimir, X] = [Y^2,X]+[Z^2,X] = 0', casimir_commutator() == 0)
# A derivation of the free algebra need not preserve the Weyl relation.
d_, x_ = sp.symbols('d_ x_', commutative=False)
# Leibniz gives D(d x - x d - 1) = 2(d x - x d) = 2(relation) + 2.
Dx = x_; Dd = d_
val, rel = derivation_obstruction()
check('C6 D(d x - x d - 1) = 2(d x - x d) = 2*relation + 2, so D does not descend to the Weyl algebra', sp.expand(val - 2*rel - 2) == 0)
nu = central_charge(h)
check('C7 ν=-iħ ⇒ ħ = iν', sp.simplify(sp.solve(sp.Eq(nu, sp.Symbol('n')), h)[0].subs(sp.Symbol('n'), sp.Symbol('nn'))/ sp.Symbol('nn') - I) == 0)
print('ALL PASS' if ok else 'SOME FAIL')

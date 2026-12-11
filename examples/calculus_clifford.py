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
# C4: W(ħ) の ∂^2 x^2 を演算子で。 [∂, x]=ħ （ここでは ν=ħ 版の代数）で正規順序 x^i ∂^j の係数
h = sp.symbols('hbar'); f = sp.Function('f')
dd = lambda p, n=1: sp.diff(p, x, n)
# 作用: ∂ -> ħ d/dx（[∂,x]=ħ）, x -> x
lhs = lambda g: h**2*dd(x**2*g, 2)
a_, b_, c_ = sp.symbols('a_ b_ c_')
# ∂^2 x^2 = x^2 ∂^2 + 4ħ x ∂ + 2ħ^2
rhs = lambda g: x**2*h**2*dd(g, 2) + 4*h*x*h*dd(g) + 2*h**2*g
g = sp.Function('g')(x)
check('C4 ∂^2 x^2 = x^2∂^2 + 4ħ x∂ + 2ħ^2 （係数は ħ の多項式）', hbar_leibniz_square(g, x, h) == 0)
# C5: Casimir
X, Y, Z = sp.symbols('X Y Z', commutative=False)
def comm(a, b): return sp.expand(a*b - b*a)
# 関係 XY-YX=Z, YZ-ZY=X, ZX-XZ=Y を使って [C,X] を 0 に簡約: [X^2+Y^2+Z^2, X]
# [Y^2,X] = Y[Y,X]+[Y,X]Y = -(YZ+ZY); [Z^2,X] = Z[Z,X]+[Z,X]Z = ZY+YZ
rels = {'XY': 'YX+Z'}
check('C5 [Casimir, X] = [Y^2,X]+[Z^2,X] = 0', casimir_commutator() == 0)
# C6: 導分条件
d_, x_ = sp.symbols('d_ x_', commutative=False)
# D は Leibniz。D(d x - x d - 1) = D(d)x + d D(x) - D(x)d - x D(d) = d x + d x - x d - x d = 2(d x - x d)
Dx = x_; Dd = d_
val, rel = derivation_obstruction()
check('C6 D(∂x-x∂-1) = 2(∂x-x∂) = 2·rel + 2 （2 はイデアルに入らないので D は A_1 に降りない）', sp.expand(val - 2*rel - 2) == 0)
nu = central_charge(h)
check('C7 ν=-iħ ⇒ ħ = iν', sp.simplify(sp.solve(sp.Eq(nu, sp.Symbol('n')), h)[0].subs(sp.Symbol('n'), sp.Symbol('nn'))/ sp.Symbol('nn') - I) == 0)
print('ALL PASS' if ok else 'SOME FAIL')

"""Phase of a Moyal translation: exp(i a u) * f * exp(i b v)."""

import sympy as sp
from ncalg.moyal import moyal_fixed_order
u,v=sp.symbols('u v'); hb,a,b=sp.symbols('hbar a b',positive=True); I=sp.I
def star(f, g, order=40):
    return moyal_fixed_order(f, g, order, deformation=hb, left=u, right=v)
vals={hb:sp.Rational(7,10),a:sp.Rational(3,10),b:sp.Rational(1,5),u:sp.Rational(1,3),v:sp.Rational(1,2)}
f=u**2+u*v
lhs=star(sp.exp(I*a*u),star(f,sp.exp(I*b*v),12),12)
rhs=sp.exp(I*hb*a*b/2)*sp.exp(I*a*u)*f.subs({u:u+hb*b/2,v:v+hb*a/2},simultaneous=True)*sp.exp(I*b*v)
print("phase of exp(i a u) * f * exp(i b v):",sp.N((lhs-rhs).subs(vals)))
# wrong variants
rhs2=sp.exp(I*a*u)*f.subs({u:u+hb*b/2,v:v+hb*a/2},simultaneous=True)*sp.exp(I*b*v)
print("without phase diff:",sp.N((lhs-rhs2).subs(vals)))
# The vacuum symbol 2 exp((2 i / hbar) u v) is checked with the operator model in associativity.py.

"""Normal-form table for the Heisenberg enveloping algebra."""
import math
from fractions import Fraction
from ncalg.poly import word as W, add as padd, mul as pmul, comm, format_poly as fmt
from ncalg.rewrite import Rewriter

Wy = Rewriter({"dx": {"xd": 1, "": 1}})
H = Rewriter({"YX": {"XY": 1, "Z": -1}, "ZX": {"XZ": 1}, "ZY": {"YZ": 1}})
T = Rewriter({"xy": {"": 1}})
def sub(p, m):
    out = {}
    for w, c in p.items(): out = padd(out, {"".join(m[ch] for ch in w): c})
    return out
def pw(p, n, R):
    r = {"": Fraction(1)}
    for _ in range(n): r = R.reduce(pmul(r, p))
    return r
lines = []
def P(s): lines.append(s); print(s)

P("\n== Heisenberg: U(h), [X,Y]=Z, normal order X^i Y^j Z^k ==")
for w in ["YX", "YXX", "YYX", "YYXX", "ZYX"]:
    P(f"{w} = " + fmt(H.reduce(W(w))))
P("(X+Y)^2 = " + fmt(pw({'X': Fraction(1), 'Y': Fraction(1)}, 2, H)))
P("(X+Y)^3 = " + fmt(pw({'X': Fraction(1), 'Y': Fraction(1)}, 3, H)))
P("[X^2,Y^2] = " + fmt(H.reduce(comm(W('XX'), W('YY')))))
P("image of Y X in A_1 under X->d,Y->x,Z->1 : " + fmt(Wy.reduce(sub({"YX":Fraction(1)}, {"X":"d","Y":"x","Z":""}))) + "   [normal form XY-Z maps to ∂x-1 = x∂ ✓]")

"""Normal-form table for the Toeplitz algebra, including matrix units and shift matrices."""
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

P("\n== Toeplitz/Jacobson algebra k<x,y|xy=1>, normal order y^i x^j ==")
for w in ["yxy", "xyx", "xxyy", "xyyx", "yxyx", "xxxyyy", "yyxx"]:
    P(f"{w} = " + fmt(T.reduce(W(w))))
e = {"": Fraction(1), "yx": Fraction(-1)}
for i in range(3):
    for j in range(3):
        P(f"E_{i}{j} = y^{i}(1-yx)x^{j} = " + fmt(T.reduce(pmul(pmul(W('y'*i), e), W('x'*j)))))
P("(x+y)^2 = " + fmt(pw({'x': Fraction(1), 'y': Fraction(1)}, 2, T)))
P("(x+y)^3 = " + fmt(pw({'x': Fraction(1), 'y': Fraction(1)}, 3, T)))
P("(y x)^2 = " + fmt(pw(W('yx'), 2, T)) + "   (yx idempotent: " + str(pw(W('yx'), 2, T) == T.reduce(W('yx'))) + ")")
# shift matrices (truncated 4x4 corner) of x and y
def mat(word, N=5):
    rows = [[0]*N for _ in range(N)]
    for k in range(N):
        v = {k: 1}
        for ch in reversed(word):
            nv = {}
            for n, c in v.items():
                if ch == 'y': nv[n+1] = nv.get(n+1, 0) + c
                elif n > 0: nv[n-1] = nv.get(n-1, 0) + c
            v = nv
        for n, c in v.items():
            if n < N: rows[n][k] += c
    return rows
for w in ["y", "x", "yx", "xy"]:
    P(f"matrix of {w} on e_0..e_4 (upper-left 5x5 corner):")
    for row in mat(w): P("   " + " ".join(map(str, row)))

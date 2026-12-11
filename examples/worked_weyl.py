"""Normal-form table for the Weyl algebra, including (x d)^n and an sl(2) triple."""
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

P("== Weyl algebra A_1 (d = ∂), normal order x^i d^j ==")
for m, n in [(1,1),(1,2),(1,3),(2,2),(2,3),(3,2),(2,4),(3,3)]:
    P(f"d^{m} x^{n} = " + fmt(Wy.reduce(W('d'*m + 'x'*n))))
# number operator, (x d)^n = sum S(n,k) x^k d^k
def stirling2(n, k):
    return sum((-1)**(k-j) * math.comb(k, j) * j**n for j in range(k+1)) // math.factorial(k)
ok = True
for n in range(1, 8):
    lhs = pw(W("xd"), n, Wy)
    rhs = {}
    for k in range(1, n+1): rhs = padd(rhs, {"x"*k + "d"*k: Fraction(stirling2(n, k))})
    ok &= (lhs == rhs)
    if n <= 4: P(f"(x d)^{n} = " + fmt(lhs))
P(f"(x∂)^n = Σ_k S(n,k) x^k ∂^k (Stirling 2nd kind), n<=7 : {ok}")
for n in range(1, 4):
    P(f"(d x)^{n} = " + fmt(pw(W('dx'), n, Wy)))
P("[x d, x^k d^l] = (k-l) x^k d^l : " + str(all(Wy.reduce(comm(W('xd'), W('x'*k+'d'*l))) == ({} if k == l else {'x'*k+'d'*l: Fraction(k-l)}) for k in range(5) for l in range(5))))
# sl2 triple  E = x^2/2, F = -d^2/2, H = x d + 1/2  (metaplectic)
E_ = {"xx": Fraction(1, 2)}; F_ = {"dd": Fraction(-1, 2)}; H_ = {"xd": Fraction(1), "": Fraction(1, 2)}
P("sl2: [E,F] = " + fmt(Wy.reduce(comm(E_, F_))) + "   expected H = " + fmt(H_))
P("sl2: [H,E] = " + fmt(Wy.reduce(comm(H_, E_))) + "   expected 2E = " + fmt({k: 2*v for k, v in E_.items()}))
P("sl2: [H,F] = " + fmt(Wy.reduce(comm(H_, F_))) + "   expected -2F = " + fmt({k: -2*v for k, v in F_.items()}))
P("(d + x)^2 = " + fmt(Wy.reduce(pmul({'d':1,'x':1}, {'d':1,'x':1}))) + "   (harmonic-oscillator-type element)")
P("(d + x)^3 = " + fmt(pw({'d': Fraction(1), 'x': Fraction(1)}, 3, Wy)))
P("[d^2, x^3] = " + fmt(Wy.reduce(comm(W('dd'), W('xxx')))))
P("exp-type: d (x^n) as an operator on x^m is the Leibniz rule, checked on a generic function in weyl_operators.py")


"""Vacuum symbol, one-sided inverses, and divergence of the Moyal product of exponentials."""
import sympy as sp
from ncalg.moyal import (
    moyal_sided, truncate_total_degree, equal_upto_degree, series_exp,
    half_inverse_series, vacuum_operator, half_inverse_operator, coeff_monomial,
)
u, v, h, a, b = sp.symbols('u v hbar a b')
I = sp.I
c = -I*h/2
N = 9  # 全次数の切り捨て

def trunc(expr, n=N):
    return truncate_total_degree(expr, n, u, v)

def moyal(f, g):
    return moyal_sided(f, g, c, u, v, side="left")

def moyal_right_poly(f, g):
    return moyal_sided(f, g, c, u, v, side="right")

def ser_exp(z, n=N):
    return series_exp(z, n)

def eq_upto(x, y, n):
    return equal_upto_degree(x, y, n, u, v)

ok = True
def check(name, cond):
    global ok
    print(('PASS ' if cond else 'FAIL ') + name)
    ok = ok and bool(cond)

lam = 2*I/h
E = lambda s: ser_exp(s*u*v)
# A1: 基本関係
check('A1 u*v-v*u = -i hbar', sp.simplify(moyal(u, v) - moyal(v, u) + I*h) == 0)
# A2: 正規順序 e_∘^{(i/hbar)u∘v} の Weyl 記号 = exp(c d_u d_v)(正規記号) は (uv)^j の係数が
#     k^j/j! * sum_n C(j+n,n)(ck)^n = k^j/j! * (1-ck)^{-(j+1)} ; ck=1/2 なので 2 (2k)^j / j!
k = I/h
nn = sp.symbols('n', integer=True, nonnegative=True)
okA2 = True
for j in range(0, 5):
    coefj = sp.simplify(k**j/sp.factorial(j)*sp.summation(sp.binomial(j+nn, nn)*(c*k)**nn, (nn, 0, sp.oo)))
    okA2 = okA2 and sp.simplify(coefj - 2*(2*k)**j/sp.factorial(j)) == 0
# 部分和でも確認（n<=60 を数値で）
numk = sp.Rational(1,1)  # hbar=1 のとき k=i
part = [sum(sp.binomial(j+n_, n_)*sp.Rational(1,2)**n_ for n_ in range(0, 80))*sp.I**j/sp.factorial(j) for j in range(0,4)]
okA2 = okA2 and all(abs(sp.N(part[j] - 2*(2*sp.I)**j/sp.factorial(j))) < 1e-12 for j in range(0,4))
check('A2 Weyl symbol of e_circ^{(i/hbar)u∘v} = 2 e^{(2i/hbar)uv}', okA2)
vac = 2*E(lam)
# A3: v*vac = 0, vac*u = 0, vac*vac = vac （g が多項式の場合の公式を使う）
check('A3a v*vac = 0', eq_upto(moyal(v, vac), 0, N-2))
check('A3b vac*u = 0', eq_upto(moyal_right_poly(vac, u), 0, N-2))
# A3c（vac*vac=vac）は Moyal 級数としては収束しない（下の A8）。ΨDO/演算子模型 B3b で確認する。
# A4: ex.20/22: u^• = (1/u)(1-e^{lam u v}) ; u^•*u=1, u*u^• = 1-vac
def inv_series(s, n=N+1):
    return half_inverse_series(s, n, u, v)

ub = inv_series(lam); uc = inv_series(-lam)
check('A4a u^•*u = 1', eq_upto(moyal_right_poly(ub, u), 1, N-2))
check('A4b u*u^• = 1 - vac', eq_upto(moyal(u, ub), 1 - vac, N-2))
check('A4c u*u^∘ = 1', eq_upto(moyal(u, uc), 1, N-2))
check('A4d u^∘*u = 1 - vacbar', eq_upto(moyal_right_poly(uc, u), 1 - 2*E(-lam), N-2))
d = sp.expand(ub - uc)
check('A4e u^• - u^∘ = -(2i/u) sin((2/hbar)uv)  [級数で比較]', eq_upto(d, sp.expand(-2*I*sum((-1)**m*(2*u*v/h)**(2*m+1)/sp.factorial(2*m+1) for m in range(0, 6))/u), N-2))
Sn = sum((-1)**m*(2/h)**(2*m+1)*u**(2*m)*v**(2*m+1)/sp.factorial(2*m+1) for m in range(0, 6))  # (1/u) sin((2/hbar)uv)
res = moyal(u, Sn)
sinA = sum((-1)**m*(2*u*v/h)**(2*m+1)/sp.factorial(2*m+1) for m in range(0, 6))
cosA = sum((-1)**m*(2*u*v/h)**(2*m)/sp.factorial(2*m) for m in range(0, 6))
plus = eq_upto(res, sinA + I*cosA, N-2); minus = eq_upto(res, sinA - I*cosA, N-2)
print('A5 u*((1/u) sin(2uv/hbar)) = sin + (+i) cos ?', plus, ' ; = sin - i cos ?', minus, ' (with [u,v]=-i hbar the cosine term is -i)')
# A6: 演習21: (e^{(ib/hbar)u} * vac) * e^{(ia/hbar)v} が 2 e^{lam (u-a)(v-b)} の定数倍か（hbar=1,a,b 数値で級数比較）
vals = {h: 1, a: sp.Rational(1,5), b: sp.Rational(1,7)}
def num(e): return sp.expand(e.subs(vals))
ebn = ser_exp(I*vals[b]*u, 12); ean = ser_exp(I*vals[a]*v, 12)
vacn = num(vac) if False else 2*ser_exp(2*I*u*v, 12)
cn = c.subs(h,1)
def moy_num(f, g, poly_left=True):
    f=sp.expand(f); g=sp.expand(g); res=0
    P = f if poly_left else g
    deg = sp.Poly(P,u,v).total_degree()
    for n in range(0,deg+1):
        for kk in range(0,n+1):
            fd = sp.diff(f,u,n-kk,v,kk) if (n-kk or kk) else f
            gd = sp.diff(g,v,n-kk,u,kk) if (n-kk or kk) else g
            res += cn**n/sp.factorial(n)*sp.binomial(n,kk)*(-1)**kk*fd*gd
    return sp.expand(res)
step1 = moy_num(ebn, vacn, True)
step1 = sum(co*u**i*v**j for (i,j),co in sp.Poly(step1,u,v).terms() if i+j<=8)
step2 = moy_num(step1, ean, False)
cand = 2*ser_exp(2*I*(u+vals[a])*(v+vals[b]), 12)
cand = sp.expand(cand)
# 比 (u^0v^0 係数)
def cf(e, i, j): return sp.Poly(sp.expand(e),u,v).coeff_monomial(u**i*v**j)
ratio = sp.nsimplify(sp.N(cf(step2,0,0)/cf(cand,0,0), 12), rational=False)
phase = sp.exp(-I*vals[a]*vals[b])
diffs = [abs(sp.N(cf(step2,i,j) - phase*cf(cand,i,j))) for (i,j) in [(0,0),(1,0),(0,1),(1,1),(2,0),(0,2),(2,1),(1,2)]]
okratio = max(diffs) < 1e-6
print('A6 diffs', [float(d_) for d_ in diffs])
print('A6 e^{(ib/hbar)u}*vac*e^{(ia/hbar)v} = e^{-i a b/hbar} 2e^{lam(u+a)(v+b)}:', okratio, ' 比 =', sp.N(ratio,6))
ebn2 = ser_exp(vals[b]*u, 12); ean2 = ser_exp(vals[a]*v, 12)
s1 = moy_num(ebn2, vacn, True); s1 = sum(co*u**i*v**j for (i,j),co in sp.Poly(s1,u,v).terms() if i+j<=8)
s2 = moy_num(s1, ean2, False)
shift = [sp.N(x_) for x_ in (cf(s2,1,0)/cf(s2,0,0), cf(s2,0,1)/cf(s2,0,0))]
print('A6 参考: 印字どおり(i なし)の u,v 係数比 =', shift, ' （実数シフトにならず，複素シフト (u - i a)(v - i b) 型になる）')
f0 = u**2*v + 3*v
rr = lambda e: sp.expand(e)
L = moyal(ser_exp(I*a*u, 8), moyal_right_poly(f0, ser_exp(I*b*v, 8)))
L = trunc(L, 6)
def R(s1_, s2_): return trunc(sp.expand(sp.exp(I*h*a*b/2)*ser_exp(I*a*u, 8)*f0.subs({u: u + s1_*h*b/2, v: v + s2_*h*a/2}, simultaneous=True)*ser_exp(I*b*v, 8)), 6)
for s1_ in (1, -1):
    for s2_ in (1, -1):
        print('A7 位相 e^{i hbar a b/2} 付き shift (u%+d hbar b/2, v%+d hbar a/2):' % (s1_, s2_), eq_upto(L, sp.expand(R(s1_, s2_).rewrite(sp.exp)), 5) if False else sp.simplify(sp.expand(L - sp.series(R(s1_, s2_), a, 0, 8).removeO()).subs({a:sp.Rational(1,10), b:sp.Rational(1,7), h:1}))==0 or max(abs(sp.N(co)) for _,co in sp.Poly(sp.expand((L - R(s1_, s2_)).subs({a:sp.Rational(1,10), b:sp.Rational(1,7), h:1})), u, v).terms() if _[0]+_[1]<=3) < 1e-6)

# A8: 指数関数どうしの Moyal 積の (0,0) 係数 = sum_k (-c^2 lam mu)^k（切り捨て K 次までの Moyal 積と一致するか）
lam_, mu_ = sp.symbols('lam_ mu_')
K = 4
f_ = sum(lam_**j*u**j*v**j/sp.factorial(j) for j in range(0, K+1)); g_ = sum(mu_**j*u**j*v**j/sp.factorial(j) for j in range(0, K+1))
prod = moyal(f_, g_)
c00 = sp.Poly(sp.expand(prod), u, v).coeff_monomial(1)
check('A8a (0,0) 係数 = sum_{k<=K} (-c^2 lam mu)^k', sp.simplify(c00 - sum((-c**2*lam_*mu_)**k_ for k_ in range(0, K+1))) == 0)
print('A8b vac*vac の (0,0) 係数 = 4 sum (-1)^k （c^2 lam^2 = 1 for lam=2i/hbar）→ 収束せず（Abel 和 2 = vac の定数項）:', sp.simplify((c**2*lam**2)))
print('A8c vac*vacbar（mu=-lam）: -c^2 lam mu = c^2 lam^2 =', sp.simplify(c**2*lam**2), '→ sum 1^k diverges')
print('A8d e^{(2/hbar)uv}*e^{-(2/hbar)uv}: -c^2 lam mu =', sp.simplify(-c**2*(2/h)*(-(2/h))), '→ sum (-1)^k oscillates and diverges')

# ---------------- 部分 B: 独立な第二の実装（表現）----------------
x = sp.symbols('x')
def op_norm(sym_coeffs, psi):
    """sym_coeffs: {(m,n): coef} 正規順序 u^m v^n -> x^m (i hbar d/dx)^n"""
    out = 0
    for (m, n), co in sym_coeffs.items():
        out += co*x**m*(I*h)**n*sp.diff(psi, x, n)
    return sp.expand(out)
tests = [sp.Integer(1), x, x**2, x**3 + 2*x, x**5 - x**2 + 7]
# B1: [u,v] = -i hbar
check('B1 [x, i hbar d] = -i hbar', all(sp.simplify(x*I*h*sp.diff(p, x) - I*h*sp.diff(x*p, x) + I*h*p) == 0 for p in tests))
# B2: 正規順序 e_∘^{(i/hbar)u∘v} は多項式上で ψ -> ψ(0)（評価）
def vac_op(psi, K=8):
    return vacuum_operator(psi, x, h, order=K)

check('B2 vac = 評価 psi(0)', all(sp.simplify(vac_op(p) - p.subs(x, 0)) == 0 for p in tests))
check('B3a v∘vac = 0, vac∘u = 0', all(sp.simplify(I*h*sp.diff(vac_op(p), x)) == 0 and sp.simplify(vac_op(x*p)) == 0 for p in tests))
check('B3b vac∘vac = vac （冪等）', all(sp.simplify(vac_op(vac_op(p)) - vac_op(p)) == 0 for p in tests))
# B4: u^• の表現: psi -> (psi - psi(0))/x が u の左逆元; u*u^• = 1 - vac
ub_op = lambda p: half_inverse_operator(p, x)
check('B4a u^•*u = 1 （(x psi - 0)/x = psi）', all(sp.simplify(ub_op(x*p) - p) == 0 for p in tests))
check('B4b u*u^• = 1 - vac', all(sp.simplify(x*ub_op(p) - (p - vac_op(p))) == 0 for p in tests))
# B5: 右逆元 u^∘: 例えば psi -> int_0^x psi' ではなく，u 右逆元は多項式上では存在しない
#     （x が単射だが全射でない。u^•は左逆元 [u^•*u=1]）— Toeplitz 型。ここでは「u*u^•≠1」を確認
check('B5 u*u^• ≠ 1 on polynomials （x は全射でない）', sp.simplify(x*ub_op(sp.Integer(1)) - 1) != 0)
print('ALL PASS' if ok else 'SOME FAIL')

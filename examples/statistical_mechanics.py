"""Shift moments, entropy, birth-death generators, KMS states, and amplitude damping."""
import sympy as sp
from ncalg.statmech import catalan as _catalan, vacuum_moment, semicircle_moment

ok = True

def check(name, cond):
    global ok
    cond = bool(cond)
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and cond

def catalan(n):
    return _catalan(n)

# --- 片側シフトの真空モーメント ------------------------------------------
def shift_moment(steps):
    return vacuum_moment(steps)

for n in range(0, 9):
    check(f"SM1 vacuum moment (S+S*)^{2*n} = C_{n}",
          sp.simplify(shift_moment(2 * n) - catalan(n)) == 0)
    if n:
        check(f"SM1b odd moment (S+S*)^{2*n-1} = 0",
              shift_moment(2 * n - 1) == 0)

# 実部 Re = (S+S*)/2 のモーメントは C_n / 4^n
for n in range(0, 7):
    check(f"SM2 Re^{2*n} moment = C_{n}/4^{n}",
          sp.simplify(shift_moment(2 * n) / sp.Integer(4) ** n - catalan(n) / sp.Integer(4) ** n) == 0)

# 半円密度 (1/(2π))√(4-x^2) の偶数モーメント
for n in range(0, 5):
    check(f"SM3 semicircle radius 2 moment {2*n} = C_{n}",
          sp.simplify(semicircle_moment(n) - catalan(n)) == 0)

# --- 出生死滅 --------------------------------------------------------------
lam, mu = sp.symbols("lam mu", positive=True)
N = 8
a = sp.zeros(N)
ad = sp.zeros(N)
for n in range(N):
    if n >= 1:
        a[n - 1, n] = n
    if n + 1 < N:
        ad[n + 1, n] = 1
I = sp.eye(N)
L = lam * (ad - I) * ad * a + mu * (I - ad) * a
# マスター方程式の行列（上端の打ち切りを除き、n<=N-3 の列を比べる）
M = sp.zeros(N)
for n in range(N):
    M[n, n] += -(lam + mu) * n
    if n >= 1:
        M[n, n - 1] += lam * (n - 1)
    if n + 1 < N:
        M[n, n + 1] += mu * (n + 1)
# 列 0..N-3 は打ち切りの影響を受けない（ad が N-1 を殺すのは最上段だけ）
sub = list(range(N - 2))
check("SM4 birth-death generator matches master equation off the cutoff",
      sp.simplify(L[sub, sub] - M[sub, sub]) == sp.zeros(len(sub)))

# 多項式表現: a†↦x, a↦∂。L=(λ x(x-1)+μ(1-x)) ∂
xx = sp.symbols("xx")
def apply_L_poly(n):
    # ∂ x^n = n x^{n-1}, then multiply by the coefficient polynomial
    if n == 0:
        return 0
    coef = lam * xx * (xx - 1) + mu * (1 - xx)
    return sp.expand(coef * n * xx ** (n - 1))

def apply_L_basis(n):
    # coefficient of x^m in L|n>
    # L|n> = λ n (|n+1>-|n>) + μ n (|n-1>-|n>) for n>=1
    terms = {}
    if n == 0:
        return {}
    terms[n + 1] = lam * n
    terms[n] = terms.get(n, 0) - lam * n - mu * n
    if n >= 1:
        terms[n - 1] = terms.get(n - 1, 0) + mu * n
    return terms

good = True
for n in range(0, 6):
    poly = apply_L_poly(n)
    series = sum(c * xx ** m for m, c in apply_L_basis(n).items())
    if sp.expand(poly - series) != 0:
        good = False
check("SM5 Weyl expression (lam*x*(x-1)+mu*(1-x))*d matches basis action", good)

# 具体値 λ=2, μ=3, n=2
val = sp.expand(apply_L_poly(2).subs({lam: 2, mu: 3}))
# 2*(2*|3> - 2*|2>) + 3*(2*|1> - 2*|2>) = 4 |3> + 6 |1> - 10 |2>
# poly: (2 x(x-1)+3(1-x)) * 2 x = (2x^2-2x+3-3x)*2x = (2x^2-5x+3)*2x = 4x^3 -10x^2 +6x
expect = sp.expand(4 * xx ** 3 - 10 * xx ** 2 + 6 * xx)
check("SM6 numeric lam=2, mu=3, n=2", sp.expand(val - expect) == 0)

# --- エントロピー ----------------------------------------------------------
def vn_diag(ps):
    s = 0
    for p in ps:
        if p != 0:
            s -= p * sp.log(p)
    return sp.simplify(s)

p = sp.symbols("p", positive=True)
check("SM7 pure state entropy 0", vn_diag([1, 0]) == 0)
check("SM8 maximally mixed qubit log 2",
      sp.simplify(vn_diag([sp.Rational(1, 2), sp.Rational(1, 2)]) - sp.log(2)) == 0)

def umegaki_diag(ps, qs):
    s = 0
    for a, b in zip(ps, qs):
        if a != 0:
            s += a * sp.log(a / b)
    return sp.simplify(s)

# 古典 KL と一致
a1, a2 = sp.Rational(1, 4), sp.Rational(3, 4)
b1, b2 = sp.Rational(1, 3), sp.Rational(2, 3)
kl = a1 * sp.log(a1 / b1) + a2 * sp.log(a2 / b2)
check("SM9 Umegaki on diagonal states equals classical KL",
      sp.simplify(umegaki_diag([a1, a2], [b1, b2]) - kl) == 0)
check("SM10 Umegaki(ρ|ρ)=0", umegaki_diag([a1, a2], [a1, a2]) == 0)
check("SM11 Umegaki nonnegative on this pair",
      umegaki_diag([a1, a2], [b1, b2]) > 0)

# --- 大矢の相互エントロピー（恒等チャネル、対角状態） ----------------------
# σ_E = p |00><00| + (1-p)|11><11|, σ_0 = ρ⊗ρ
# 2 量子ビットを計算基底の対角で見る。
def ohya_identity(prob):
    # eigenvalues of σ_E: p, 1-p on |00>,|11>, and 0,0
    # σ_0 = ρ⊗ρ has eigenvalues p^2, p(1-p), p(1-p), (1-p)^2
    # on |00>,|01>,|10>,|11|
    # support of σ_E is inside support of σ_0 when 0<p<1
    # S = p log p - p log(p^2) + (1-p) log(1-p) - (1-p) log((1-p)^2)
    #   = p log p - 2p log p + (1-p)log(1-p) - 2(1-p)log(1-p)
    #   = -p log p - (1-p) log(1-p) = S(ρ)
    return sp.simplify(-prob * sp.log(prob) - (1 - prob) * sp.log(1 - prob))

check("SM12 Ohya identity channel equals von Neumann",
      sp.simplify(ohya_identity(sp.Rational(1, 3)) - vn_diag([sp.Rational(1, 3), sp.Rational(2, 3)])) == 0)

# 古典二元対称通信路を対角に埋め込んだチャネル。
# 入力 p, 反転確率 q。出力 r = (1-q)p + q(1-p)
# 大矢（Schatten 分解が一意なとき）I = p S(Λe0|Λρ) + (1-p) S(Λe1|Λρ)
# Λe0 = ((1-q), q), Λe1 = (q, (1-q)), Λρ = (r, 1-r)
def binary_ohya(prob, q):
    r = (1 - q) * prob + q * (1 - prob)
    def rel(out, ref):
        return out[0] * sp.log(out[0] / ref[0]) + out[1] * sp.log(out[1] / ref[1])
    return sp.simplify(prob * rel([(1 - q), q], [r, 1 - r]) + (1 - prob) * rel([q, (1 - q)], [r, 1 - r]))

def classical_mi(prob, q):
    # H(Y) - H(Y|X)
    r = (1 - q) * prob + q * (1 - prob)
    def h2(t):
        if t == 0 or t == 1:
            return 0
        return -t * sp.log(t) - (1 - t) * sp.log(1 - t)
    return sp.simplify(h2(r) - h2(q))

for prob, q in [(sp.Rational(1, 2), sp.Rational(1, 4)),
                (sp.Rational(1, 3), sp.Rational(1, 5)),
                (sp.Rational(3, 5), sp.Rational(1, 2))]:
    check(f"SM13 Ohya equals classical mutual p={prob}, q={q}",
          sp.simplify(binary_ohya(prob, q) - classical_mi(prob, q)) == 0)

# 数値: p=1/2, q=1/4。相互情報は log2 - h2(1/4)（自然対数）
mi_num = binary_ohya(sp.Rational(1, 2), sp.Rational(1, 4))
expect_mi = sp.log(2) - (-sp.Rational(1, 4) * sp.log(sp.Rational(1, 4)) - sp.Rational(3, 4) * sp.log(sp.Rational(3, 4)))
check("SM14 numeric mutual p=1/2 q=1/4", sp.simplify(mi_num - expect_mi) == 0)
print("SM14 value", mi_num, "float", float(mi_num))

# --- KMS（有限次元） -------------------------------------------------------
beta = sp.symbols("beta", positive=True)
H = sp.Matrix([[1, sp.Rational(1, 2)], [sp.Rational(1, 2), 2]])
rho = sp.simplify(sp.exp(-beta * H) / sp.trace(sp.exp(-beta * H)))
A = sp.Matrix([[0, 1], [1, 0]])
B = sp.Matrix([[0, -sp.I], [sp.I, 1]])
# α_{iβ}(B) = e^{-βH} B e^{βH}
alpha = sp.simplify(sp.exp(-beta * H) * B * sp.exp(beta * H))
lhs = sp.simplify(sp.trace(rho * A * alpha))
rhs = sp.simplify(sp.trace(rho * B * A))
check("SM15 finite-dimensional KMS for a nondiagonal Hamiltonian",
      sp.simplify(lhs - rhs) == 0)
# 具体 β=1 でも数値一致
check("SM16 KMS at beta=1",
      sp.simplify((lhs - rhs).subs(beta, 1)) == 0)

# --- 振幅減衰 GKSL ---------------------------------------------------------
gamma = sp.symbols("gamma", positive=True)
sm = sp.Matrix([[0, 0], [1, 0]])  # |g><e|
sp_ = sm.H
Nop = sp_ * sm  # |e><e|
def lindblad(rho):
    return sp.simplify(gamma * (sm * rho * sp_ - sp.Rational(1, 2) * (Nop * rho + rho * Nop)))

pe = sp.symbols("pe")
rho_d = sp.Matrix([[pe, 0], [0, 1 - pe]])
Ld = lindblad(rho_d)
check("SM17 amplitude damping preserves trace",
      sp.simplify(sp.trace(Ld)) == 0)
check("SM18 excited population decays as -gamma pe",
      sp.simplify(Ld[0, 0] + gamma * pe) == 0)
check("SM19 ground population gains gamma pe",
      sp.simplify(Ld[1, 1] - gamma * pe) == 0)

# Kraus 族の t=0 での微分が L に一致。p(t)=1-e^{-γt}
t = sp.symbols("t", real=True)
# E0 は e^{-γt/2}、E1 E1† は p=1-e^{-γt} で書いてから微分する。
E0 = sp.Matrix([[sp.exp(-gamma * t / 2), 0], [0, 1]])
rho0 = sp.Matrix([[sp.Rational(2, 5), sp.Rational(1, 7)], [sp.Rational(1, 7), sp.Rational(3, 5)]])
pt = 1 - sp.exp(-gamma * t)
jump = pt * rho0[0, 0] * sp.Matrix([[0, 0], [0, 1]])
damped = E0 * rho0 * E0
chan = sp.simplify(damped + jump)
deriv = sp.simplify(sp.diff(chan, t).subs(t, 0))
check("SM20 Kraus derivative at 0 equals Lindblad generator",
      sp.simplify(deriv - lindblad(rho0)) == sp.zeros(2))

# --- Moyal の古典極限 ------------------------------------------------------
u, v, hbar = sp.symbols("u v hbar")
def moyal(f, g, N=6):
    f = sp.expand(f)
    g = sp.expand(g)
    res = 0
    # α = -I hbar/2 on ∂u_f ∂v_g, β = +I hbar/2 on ∂v_f ∂u_g
    alpha = -sp.I * hbar / 2
    beta = sp.I * hbar / 2
    deg = sp.degree(sp.Poly(sp.expand(f + u + v), u, v)) + sp.degree(sp.Poly(sp.expand(g + u + v), u, v))
    nmax = min(N, deg)
    for n in range(nmax + 1):
        for k in range(n + 1):
            fd = sp.diff(f, u, n - k, v, k)
            gd = sp.diff(g, v, n - k, u, k)
            res += alpha ** (n - k) * beta ** k * sp.binomial(n, k) / sp.factorial(n) * fd * gd
    return sp.expand(res)

check("SM21 [u,v]_* = -I hbar",
      sp.simplify(moyal(u, v) - moyal(v, u) + sp.I * hbar) == 0)
# (f*g-g*f)/(I hbar) + {f,g} → 0 as hbar→0, Poisson {f,g}=f_u g_v - f_v g_u
f = u ** 2
g = v ** 2
comm = sp.series(sp.simplify((moyal(f, g) - moyal(g, f)) / (sp.I * hbar)), hbar, 0, 2).removeO()
poisson = sp.diff(f, u) * sp.diff(g, v) - sp.diff(f, v) * sp.diff(g, u)
check("SM22 Moyal commutator / (I hbar) -> -Poisson for u^2, v^2",
      sp.simplify(comm.subs(hbar, 0) + poisson) == 0)
print("SM22 leading term", sp.factor(comm))

# 行列の指数関数（準備の章）
A = sp.Matrix([[0, -1], [1, 0]])
tt = sp.symbols("tt")
rot = sp.Matrix([[sp.cos(tt), -sp.sin(tt)], [sp.sin(tt), sp.cos(tt)]])
check("SM23 exp(t [[0,-1],[1,0]]) is rotation",
      sp.simplify(sp.exp(tt * A).rewrite(sp.cos) - rot) == sp.zeros(2))

print("ALL PASS" if ok else "SOME FAILED")
raise SystemExit(0 if ok else 1)

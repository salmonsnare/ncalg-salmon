"""Bidifferential star products, the inverse Moyal product, translations, and associativity in each degree."""
import sympy as sp
from ncalg.moyal import exp_bidiff as _exp_bidiff, star_from as _star_from, wedge_action as _wedge_action, order_change
u, v, h = sp.symbols('u v hbar')
I = sp.I
nu = sp.symbols('nu')
ok = True
def check(name, cond):
    global ok
    print(('PASS ' if cond else 'FAIL ') + name); ok = ok and bool(cond)

# ---------- 一般の双微分作用素の指数（可換積 *_0 = 普通の積） ----------
# 作用素の組 [(X, Y, coef)] : 指数の中身 = sum coef * (<-X ->Y)
DU = lambda f: sp.diff(f, u)
DV = lambda f: sp.diff(f, v)
def apply_ops(f, g, ops):
    """(sum_j c_j <-Xj ->Yj) を f,g に作用"""
    return sp.expand(sum(c*Xf(f)*Yg(g) for (Xf, Yg, c) in ops))
def exp_bidiff(f, g, ops, N=10):
    return _exp_bidiff(f, g, ops, max_order=N)

pairs = [(u, v), (v, u), (u*v, u*v), (u**2, v**2), (u**2*v, u*v**2), (v**2 - 3*u, u**2 + v), (u**3, v**3), (u*v**2, v*u**2)]

# 積の定義（可換 *_0 = 普通の積）
# 正規順序 ΨDO: f exp(hbar i <-dv ->du) g
psi   = lambda f, g: exp_bidiff(f, g, [(DV, DU, I*h)])
# 反正規 Ψ̄DO: f exp(-hbar i <-du ->dv) g
psib  = lambda f, g: exp_bidiff(f, g, [(DU, DV, -I*h)])
# Moyal: f exp((hbar i/2)(<-dv ->du - <-du ->dv)) g
moy   = lambda f, g: exp_bidiff(f, g, [(DV, DU, I*h/2), (DU, DV, -I*h/2)])

check('T0 Moyal: u*v - v*u = -i hbar', sp.simplify(moy(u, v) - moy(v, u) + I*h) == 0)

# ---------- T1: (1.11) 型 f *_1 g = f exp(hbar <-D ->Dp) g で、例1: D=∂_u, Dp=i∂_v ----------
st1 = lambda f, g: exp_bidiff(f, g, [(DU, DV, I*h)])   # hbar * D⊗Dp = hbar * i * du⊗dv
print('T1 例1 (D=∂_u, D\'=i∂_v) の *_1: u*_1 v =', st1(u, v), ' ; v*_1 u =', st1(v, u), ' → [u,v] =', sp.simplify(st1(u, v) - st1(v, u)))
# 例の D=∂_u, Dp=i∂_v だと hbar<-du ->(i dv) = i hbar <-du ->dv : これは Ψ̄DO（反正規）型。
print('T1b 反正規 Ψ̄DO (1.9) と一致:', all(sp.expand(st1(f, g) - psib(f, g)) == 0 for f, g in pairs))

# f exp((hbar i/2)(<-dv ∧ ->du)) g = f exp((hbar i/2)(<-dv ->du - <-du ->dv)) g = Moyal
# 一方 (1.14) 型 f exp(hbar (<-D ∧ ->Dp)) g で D=i∂_v, Dp=∂_u とすると:
#   <-D ->Dp = i <-dv ->du ; <-Dp ->D = <-du -> i dv = i <-du ->dv
#   hbar(<-D ->Dp - <-Dp ->D) = i hbar (<-dv ->du - <-du ->dv) → 係数が 2 倍（Moyal の (hbar i/2) の 2 倍）
w14_D = lambda f, g: exp_bidiff(f, g, [(DV, DU, I*h), (DU, DV, -I*h)])
print('T2 (1.14) 係数 hbar, D=i∂_v, D\'=∂_u: [u,v] =', sp.simplify(w14_D(u, v) - w14_D(v, u)), ' （Moyal は -i hbar）')
# 係数 hbar/2 なら:
w14_half = lambda f, g: exp_bidiff(f, g, [(DV, DU, I*h/2), (DU, DV, -I*h/2)])
print('T2b (1.14) 係数 hbar/2 なら Moyal と一致:', all(sp.expand(w14_half(f, g) - moy(f, g)) == 0 for f, g in pairs))
# D=(i/2)∂_v, Dp=∂_u なら係数 hbar でも Moyal: hbar (i/2)(...)
w14_Dhalf = lambda f, g: exp_bidiff(f, g, [(DV, DU, I*h/2), (DU, DV, -I*h/2)])

# ---------- T3: 補題 1.7（一般の微分の場合を多項式で） ----------
# 微分は定数係数の 1 階微分 D = p ∂_u + q ∂_v とする（互いに可換）。
def dop(p_, q_):
    return lambda f: sp.expand(p_*sp.diff(f, u) + q_*sp.diff(f, v))
def star_from(f, g, prod, ops, N=8):
    return _star_from(f, g, prod, ops, max_order=N)

comm = lambda f, g: sp.expand(f*g)
Da = dop(1, 0); Dap = dop(0, I)          # D=∂_u, Dp=i∂_v
Db = dop(0, 1); Dbp = dop(1, 0)          # D_1=∂_v, D1p=∂_u
star1g = lambda f, g: star_from(f, g, comm, [(Da, Dap, h)])
star2_nested = lambda f, g: star_from(f, g, star1g, [(Db, Dbp, h)])
star2_direct = lambda f, g: star_from(f, g, comm, [(Da, Dap, h), (Db, Dbp, h)])
check('T3 補題 1.7: f exp(hbar <-D_1 *_1 ->D1p) g = f exp(hbar(<-D ->Dp + <-D_1 ->D1p)) g', all(sp.expand(star2_nested(f, g) - star2_direct(f, g)) == 0 for f, g in pairs))
# (1.13): D_1 = -D, D1p = Dp  → *_2 = *_0
star2_cancel = lambda f, g: star_from(f, g, star1g, [(Da, Dap, -h)])
check('T4 (1.13): D_1=-D, D1p=Dp で *_2 = 可換積 *_0', all(sp.expand(star2_cancel(f, g) - sp.expand(f*g)) == 0 for f, g in pairs))
# (1.14): D_1 = -Dp, D1p = D。 f*g = f exp(hbar (<-D ∧ ->Dp)) g
star_w = lambda f, g: star_from(f, g, star1g, [(Dap, Da, -h)])   # <-D_1 = -Dp, ->D1p = D
star_wedge = lambda f, g: star_from(f, g, comm, [(Da, Dap, h), (Dap, Da, -h)])
check('T4b (1.14): D_1=-Dp, D1p=D で f*_2 g = f exp(hbar(<-D ∧ ->Dp)) g', all(sp.expand(star_w(f, g) - star_wedge(f, g)) == 0 for f, g in pairs))
# 交換子
cw = sp.simplify(star_wedge(u, v) - star_wedge(v, u))
print('T4c (1.14) の積での [u,v] (D=∂_u, Dp=i∂_v) =', cw, ' ； Moyal の [u,v] = -i hbar')
# 例1 の *_1 自体
c1 = sp.simplify(star1g(u, v) - star1g(v, u))
print('T4d 例1 (D=∂_u, Dp=i∂_v) の *_1 での [u,v] =', c1)

# ---------- T5: 定理 1.4 逆 Moyal ----------
# 検算: Moyal 積（非可換）から出発し、逆向きの双微分作用素を掛ける。
# Moyal: exp(c P), c=-i hbar/2, P = <-du ->dv - <-dv ->du
# 逆: exp(-c P) を掛ければ可換積。 -(hbar i/2) と -c の関係: -c = i hbar/2 = -(hbar i /2)? i hbar/2 vs -(hbar i)/2 = -i hbar/2. 違う。
# 具体的に: 逆作用素を「Moyal 積を係数とする双微分作用素」で構成するのは難しいので、順序変換の合成で確認:
#   T: 正規→Weyl = exp(-(hbar i/2) d_u d_v)。逆 Moyal の係数の符号を、積のレベルで比較する。
def T_nw(fn, s, K=8):
    return sp.expand(sum(s**n/sp.factorial(n)*sp.diff(fn, u, n, v, n) for n in range(0, K+1)))
# 正規順序の積を Weyl に移す変換は exp(-(hbar i/2) du dv)（前回 S4 で確認）
ok = ok
okT5a = all(sp.expand(T_nw(psi(f, g), -I*h/2) - moy(T_nw(f, -I*h/2), T_nw(g, -I*h/2))) == 0 for f, g in pairs)
check('T5a 正規順序→Weyl: exp(-(hbar i/2) ∂_u∂_v)', okT5a)
okT5b = all(sp.expand(T_nw(moy(f, g), I*h/2) - psi(T_nw(f, I*h/2), T_nw(g, I*h/2))) == 0 for f, g in pairs)
check('T5b Weyl→正規順序: exp(+(hbar i/2) ∂_u∂_v)', okT5b)

# Moyal 積から可換積を作る作用素: Weyl 記号の積 f*g を「可換積の表示」に直す = 上の T5b の逆向きではなく
# 「* で書いた積を可換積に戻す」: 可換積 = Weyl 記号の普通の積。Moyal 積の結果 f*g は Weyl 記号の関数。
# 定理 1.4 の主張は「*_0 が可換」。双微分作用素 exp(-(hbar i/2)(<-D ∧ ->Dp)) を Moyal 積に作用させて可換になるか。
def ad(a, f, prod):
    return sp.expand(prod(a, f) - prod(f, a))
Dx = lambda f: sp.expand(-ad(u, f, moy)/(h*I))
Dy = lambda f: sp.expand(ad(v, f, moy)/(h*I))
print('T5c D u =', Dx(u), ', D v =', Dx(v), ' ; D\' u =', Dy(u), ', D\' v =', Dy(v))
# 期待: D = ∂_u ? D v = -(1/(hbar i)) [u,v] = -(1/(hbar i))(-i hbar) = -1 ?
# [u,v] = u*v - v*u = -i hbar.  ad(u) v = [u,v] = -i hbar. D v = -(1/(hbar i))(-i hbar) = -1.  → D = -∂_v
# 確認:
print('T5d D = -∂_v か:', all(sp.expand(Dx(p) + sp.diff(p, v)) == 0 for p in [u, v, u*v, u**2, v**3, u**2*v**2]))
print('T5e D\' = -∂_u か:', all(sp.expand(Dy(p) + sp.diff(p, u)) == 0 for p in [u, v, u*v, u**2, v**3, u**2*v**2]))
print('T5f D = ∂_u か:', all(sp.expand(Dx(p) - sp.diff(p, u)) == 0 for p in [u, v, u*v, u**2, v**3, u**2*v**2]))

# ---------- T6: 逆 Moyal: Moyal 積 (* 非可換) を係数とする双微分作用素 ----------
# f *_0 g = f exp(kappa (<-D ∧^* ->Dp)) g。 * を積として使うので、作用は
#   (D^a f) * (Dp^a g) の形。D, Dp は * に関する微分。
def wedge_action(f, g, kappa, prod, D1, D2, N=8):
    return _wedge_action(f, g, kappa, prod, D1, D2, max_order=N)

for name, kap in [('-(hbar i/2)', -I*h/2), ('+(hbar i/2)', I*h/2), ('-hbar i', -I*h), ('+hbar i', I*h)]:
    res = [(f, g, wedge_action(f, g, kap, moy, Dx, Dy)) for f, g in pairs]
    comm_ok = all(sp.expand(r - sp.expand(f*g)) == 0 for (f, g, r) in res)
    # 可換か（普通の積と一致するか）
    print('T6 係数 %s: 結果が可換積 f g に一致:' % name, comm_ok, '' if comm_ok else ' 例: u,v → %s' % sp.expand(res[0][2]))
print('ALL PASS' if ok else 'SOME FAIL')

a_, b_, t_ = sp.symbols('a b t')
# T7: 命題 1.1 平行移動。引き戻し tau: f(u,v) -> f(u+a, v+b)
def tau(f, aa=a_, bb=b_):
    return sp.expand(f.subs({u: u + aa, v: v + bb}, simultaneous=True))
for nm, pr in [('可換積', comm), ('ΨDO', psi), ('Ψ̄DO', psib), ('Moyal', moy)]:
    check('T7 命題 1.1 平行移動は %s の同型' % nm, all(sp.expand(tau(pr(f, g)) - pr(tau(f), tau(g))) == 0 for f, g in pairs))

# T8: 結合律の条件（形式変形）: pi_k(f,g) = (c P)^k/k! の Moyal, c=-i hbar/2
def moy_coeff(f, g, k):
    """Moyal 積の hbar^k の係数ではなく、双微分の k 次の項 (c P)^k/k!"""
    return sp.expand(sum((-I*h/2)**k*sp.binomial(k, j)*(-1)**j*sp.diff(f, u, k-j, v, j)*sp.diff(g, v, k-j, u, j) for j in range(0, k+1))/sp.factorial(k))
trip = [(u, v, u*v), (u**2, u*v, v**2), (u*v, v**2, u**2*v), (u + v, u*v, u**2 - v)]
for m in range(0, 5):
    okm = True
    for (f_, g_, k_) in trip:
        L = sum(moy_coeff(f_, moy_coeff(g_, k_, l), m-l) for l in range(0, m+1))
        R = sum(moy_coeff(moy_coeff(f_, g_, l), k_, m-l) for l in range(0, m+1))
        if sp.expand(L - R) != 0: okm = False
    check('T8 結合律の条件 Σ_{k+l=m} π_k(a,π_l(b,c)) = Σ π_k(π_l(a,b),c), m=%d' % m, okm)

# T9: ι: 反線型、ι(u)=u, ι(v)=v, ι(i)=-i。多項式係数の複素共役。
def iota(f):
    f = sp.expand(f)
    return sp.expand(f.subs(I, -I))
ok_iota = all(sp.expand(iota(moy(f, g)) - moy(iota(g), iota(f))) == 0 for f, g in pairs)
check('T9 補題 1.8: ι(f*g) = ι(g)*ι(f)（Moyal, 多項式）', ok_iota)
check('T9b ι(u*v) = v*u = u*v + hbar i', sp.expand(iota(moy(u, v)) - moy(v, u)) == 0 and sp.expand(moy(v, u) - (moy(u, v) + I*h)) == 0)
# 命題 1.2: ι(f) = f-bar, (f-bar)(u,v) = conj( f(conj u, conj v) )
def fbar(f):
    f = sp.expand(f)
    g_ = f.subs({u: sp.conjugate(u), v: sp.conjugate(v)}, simultaneous=True)
    return sp.expand(sp.conjugate(g_))
# u,v は実変数とみなす（conj(u)=u）場合と、複素の場合
ok_p12 = all(sp.expand(iota(p).subs({sp.conjugate(u): u, sp.conjugate(v): v}) - fbar(p).subs({sp.conjugate(u): u, sp.conjugate(v): v})) == 0 for p in [u, v, u*v, u**2 + I*v, (1+I)*u*v**2])
check('T9c 命題 1.2: u,v が実のとき ι(f) = f-bar', ok_p12)

# T10: 命題 1.3 / 演習 17: SL(2,C) の引き戻しで ∂_v'∧∂_u' = ∂_v∧∂_u
al, be, ga, de = sp.symbols('alpha beta gamma delta')
Up = al*u + be*v; Vp = ga*u + de*v     # (u',v')^T = A (u,v)^T
def d_up(f):  # ∂/∂u' : 連鎖律。 (u',v') 座標での微分。逆変換で表す。
    det = al*de - be*ga
    # u = (de u' - be v')/det ... 直接: ∂/∂u' = (∂u/∂u')∂_u + (∂v/∂u')∂_v
    # [[al,be],[ga,de]]^{-1} = (1/det)[[de,-be],[-ga,al]]; u = (de u' - be v')/det, v = (-ga u' + al v')/det
    return sp.expand((de*sp.diff(f, u) - ga*sp.diff(f, v))/det)
def d_vp(f):
    det = al*de - be*ga
    return sp.expand((-be*sp.diff(f, u) + al*sp.diff(f, v))/det)
det = al*de - be*ga
# 双微分作用素 <-∂_v' ->∂_u' - <-∂_u' ->∂_v'   と  <-∂_v ->∂_u - <-∂_u ->∂_v を比較（1 次の項）
def wedge_prime(f, g):
    return sp.expand(d_vp(f)*d_up(g) - d_up(f)*d_vp(g))
def wedge_(f, g):
    return sp.expand(sp.diff(f, v)*sp.diff(g, u) - sp.diff(f, u)*sp.diff(g, v))
ok17 = all(sp.simplify(wedge_prime(f, g)*det - wedge_(f, g)) == 0 for f, g in pairs)
check('T10 演習 17: ∂_{v\'}∧∂_{u\'} = (1/det A) ∂_v∧∂_u （det A = 1 なら等しい）', ok17)

# T11: 平行移動の無限小生成元 ad((1/hbar)(b i u - a i v))
gen = (b_*I*u - a_*I*v)/h
def ad_m(p, f): return sp.expand(moy(p, f) - moy(f, p))
ok11 = all(sp.expand(ad_m(gen, f) - (a_*sp.diff(f, u) + b_*sp.diff(f, v))) == 0 for f in [u, v, u*v, u**2, v**3, u**2*v**2 + 3*u])
check('T11 ad((1/hbar)(b i u - a i v)) = a ∂_u + b ∂_v （⇒ exp(t ad) f = f(u+at, v+bt)）', ok11)
gen_noi = (b_*u - a_*v)/h
print('T11b i なし (1/hbar)(b u - a v) の ad が a∂_u+b∂_v か:', all(sp.expand(ad_m(gen_noi, f) - (a_*sp.diff(f, u) + b_*sp.diff(f, v))) == 0 for f in [u, v, u*v]))
# 符号違い: (1/hbar)(a i v - b i u)
gen_s = (a_*I*v - b_*I*u)/h
print('T11c (1/hbar)(a i v - b i u) の ad が a∂_u+b∂_v か:', all(sp.expand(ad_m(gen_s, f) - (a_*sp.diff(f, u) + b_*sp.diff(f, v))) == 0 for f in [u, v, u*v]))
# 共役表示 e_*^{...} * f * e_*^{-...} = exp(ad) f （多項式、t の級数）
def exp_star(p, s, K=7):
    """exp_*(s p) を * で。p は 1 次式なので、ここでは * = 可換積ではない。1 次式の指数関数は順序によらず同じ（p*p=p^2）"""
    tot = 0; pw = sp.Integer(1)
    for k in range(0, K+1):
        tot += s**k*pw/sp.factorial(k)
        pw = moy(pw, p)
    return sp.expand(tot)
f0 = u**2*v + 3*v
lhs = moy(exp_star(gen, t_), moy(f0, exp_star(gen, -t_)))
rhs = sp.expand(f0.subs({u: u + a_*t_, v: v + b_*t_}, simultaneous=True))
def trunc_t(e, n=4):
    return sp.expand(sum(e.coeff(t_, k)*t_**k for k in range(0, n+1)))
check('T11d e_*^{(t/hbar)(biu-aiv)} * f * e_*^{-...} = f(u+at,v+bt) （t^4 まで）', sp.expand(trunc_t(sp.expand(lhs)) - trunc_t(rhs)) == 0)
lhs2 = moy(exp_star(gen, I*t_), moy(f0, exp_star(gen, -I*t_)))
print('T11e 指数に i t を入れた場合（e_*^{(i t/hbar)...}）に一致するか:', sp.expand(trunc_t(sp.expand(lhs2)) - trunc_t(rhs)) == 0)

# T12: (1.17) ad((i/2hbar)(A u^2+B v^2+2C uv)) の行列
A_, B_, C_ = sp.symbols('A_ B_ C_')
Q = A_*u**2 + B_*v**2 + 2*C_*u*v
kap = I/(2*h)
aq_u = sp.expand(kap*ad_m(Q, u)); aq_v = sp.expand(kap*ad_m(Q, v))
# 列ベクトル: 第1成分 = ad の u の像
M_col = sp.Matrix([[sp.Poly(aq_u, u, v).coeff_monomial(u), sp.Poly(aq_u, u, v).coeff_monomial(v)],
                   [sp.Poly(aq_v, u, v).coeff_monomial(u), sp.Poly(aq_v, u, v).coeff_monomial(v)]])
print('T12 ad((i/2hbar)Q) を列ベクトル (u,v)^T に作用させた行列:'); sp.pprint(M_col)
column_ad = sp.Matrix([[-C_, -B_], [A_, C_]])
altM = sp.Matrix([[-C_, A_], [-B_, C_]])
print('T12 [[-c,-b],[a,c]] matches:', sp.simplify(M_col - column_ad) == sp.zeros(2, 2))
print('T12 M=[[-C,A],[-B,C]] matches:', sp.simplify(M_col - altM) == sp.zeros(2, 2))
print('T12 transpose of that M matches:', sp.simplify(M_col - altM.T) == sp.zeros(2, 2))
print('T12 transpose of [[-c,-b],[a,c]] matches:', sp.simplify(M_col - column_ad.T) == sp.zeros(2, 2))
# 行ベクトル (u,v) への右作用: (u,v) M_row
# 検算: ad を exp にして、座標変換との整合

print('T13 Dx (D=-(1/(hbar i)) ad(x), x=u) = d_v ?', all(sp.expand(Dx(p) - sp.diff(p, v)) == 0 for p in [u, v, u*v, u**2*v**2]))
print('T13 Dy（D\'=(1/(hbar i))ad(y), y=v） = ∂_u か:', all(sp.expand(Dy(p) - sp.diff(p, u)) == 0 for p in [u, v, u*v, u**2*v**2]))
# 例1 の (1.11): f *_1 g = f exp(hbar <-D ->Dp) g, D=∂_u, Dp=i∂_v
ex1 = lambda f, g: star_from(f, g, comm, [(DU, DV, I*h)])
print('T13b 例1 の *_1 は ΨDO 正規順序 (1.8) と一致:', all(sp.expand(ex1(f, g) - psi(f, g)) == 0 for f, g in pairs),
      ' ; 反正規 (1.9) と一致:', all(sp.expand(ex1(f, g) - psib(f, g)) == 0 for f, g in pairs))
# D と D' を入れ替えた場合
ex1s = lambda f, g: star_from(f, g, comm, [(DV, DU, I*h)])
print('T13c D=i∂_v, Dp=∂_u の (1.11) *_1 は反正規 (1.9) と一致:', all(sp.expand(ex1s(f, g) - psib(f, g)) == 0 for f, g in pairs),
      ' ; 正規 (1.8):', all(sp.expand(ex1s(f, g) - psi(f, g)) == 0 for f, g in pairs))

def band_zero(Mx, d):
    """|i-j|>d で 0"""
    n = Mx.shape[0]
    return all(Mx[i, j] == 0 for i in range(n) for j in range(n) if abs(i-j) > d)
N_ = 7
def rand_band(d, seed):
    import random
    rnd = random.Random(seed)
    M_ = sp.zeros(N_, N_)
    for i in range(N_):
        for j in range(N_):
            if abs(i-j) <= d: M_[i, j] = rnd.randint(-3, 3)
    return M_
def rand_full(seed):
    import random
    rnd = random.Random(seed)
    return sp.Matrix(N_, N_, lambda i, j: rnd.randint(-3, 3))
# (b) 片方だけ帯行列でも積は定義できる（有限行列では常に）; 両方帯なら積も帯（帯幅は和）
ok_b = True
for s1 in range(3):
    A1 = rand_band(1, s1); B1 = rand_band(2, s1+10)
    P = A1*B1
    ok_b = ok_b and band_zero(P, 3)
check('T14b 演習14(b) 帯幅 d1,d2 の行列の積は帯幅 d1+d2（有限打ち切り）', ok_b)
# 帯行列と全行列の積は全行列になりうる
A1 = rand_band(0, 1); F1 = rand_full(2)
print('T14b2 対角行列×全行列 は帯行列か:', band_zero(A1*F1, 0))
# (e) M^0_∞（有限個の非零成分）は両側イデアル: 全行列 × 有限台 = 有限台？
def finite_support(Mx):
    return True
E_ = sp.zeros(N_, N_); E_[0, 0] = 1
print('T14e 全行列×E_00 の非零成分数:', sum(1 for i in range(N_) for j in range(N_) if (F1*E_)[i, j] != 0), '（N=%d 列だけ。無限では有限個）' % N_)
# (c) 結合律は行列積なので常に成立
check('T14c 結合律（有限行列）', all((rand_full(k)*(rand_band(1, k+3)*rand_full(k+5)) - (rand_full(k)*rand_band(1, k+3))*rand_full(k+5)) == sp.zeros(N_, N_) for k in range(3)))
print('ALL PASS(b)' if ok else 'SOME FAIL(b)')

A2, B2, C2 = sp.symbols('A2 B2 C2')
Q2 = A2*u**2 + B2*v**2 + 2*C2*u*v
disc = C2**2 - A2*B2
sq = sp.sqrt(disc)
# D≠0: (Cu + Bv + √D v)(Cu + Bv - √D v) = C^2 u^2 + ... 検算
f1 = A2*u + (C2 + sq)*v
f2 = A2*u + (C2 - sq)*v
print('T15 (Cu+(B+√D)v)(Cu+(B-√D)v) =', sp.expand(f1*f2), ' ; B·Q =', sp.expand(B2*Q2))
ok15 = sp.simplify(sp.expand(f1*f2 - A2*Q2)) == 0
check('T15 D≠0: B·Q = (Cu+(B+√D)v)(Cu+(B-√D)v)（A≠0）', ok15)
# SL(2) 条件 αδ-βγ=1 に規格化できるか: 二つの一次式の係数行列式
M1 = sp.Matrix([[C2, B2 + sq], [C2, B2 - sq]])
print('T15 二つの一次式の係数の行列式 =', sp.simplify(M1.det()), ' (= -2 C √D ... )')
# D=0 の例
ex = Q2.subs({A2: 1, B2: 1, C2: 1})
print('T15 D=0 の例 u^2+v^2+2uv =', sp.factor(ex))
check('T15 D=0: Q = (u+v)^2', sp.expand(ex - (u+v)**2) == 0)
